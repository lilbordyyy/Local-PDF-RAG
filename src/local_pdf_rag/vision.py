"""Page image rendering and auto-trigger heuristics for local Vision LLMs."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf

from local_pdf_rag.store import SearchResult, VectorStore

VisionMode = Literal["auto", "always", "off"]

_VISUAL_KEYWORDS_PATTERN = re.compile(
    r"\b(?:graph|diagram|figure|fig\.?|curve|chart|plot|table|timetable|schedule|"
    r"image|picture|sketch|axis|axes|circuit|certificate)\b",
    re.IGNORECASE,
)
_MD_TABLE_PATTERN = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*\|", re.MULTILINE)
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
_MERGED_OCR_PATTERN = re.compile(r"[A-Za-z]{24,}")


@dataclass(frozen=True)
class PageImage:
    """Rendered PNG snapshot of a single PDF page for multimodal Ollama calls."""

    source: str
    page: int
    png_bytes: bytes

    def to_base64(self) -> str:
        return base64.b64encode(self.png_bytes).decode("ascii")


def should_use_vision(
    question: str,
    results: list[SearchResult],
    mode: VisionMode = "auto",
    model_supports_vision: bool = True,
) -> bool:
    """Return True when page images should be sent to a multimodal Ollama model."""
    if not model_supports_vision or mode == "off" or not results:
        return False
    if mode == "always":
        return True

    if _VISUAL_KEYWORDS_PATTERN.search(question):
        return True

    # Inspect only the top 2 chunks (matching max_pages=2) so low-ranked tables
    # do not trigger expensive Vision calls on plain-text questions.
    for item in results[:2]:
        text = item.chunk.text
        if _MD_TABLE_PATTERN.search(text):
            return True
        if _MERGED_OCR_PATTERN.search(_URL_PATTERN.sub(" ", text)):
            return True
    return False


def _render_doc_page_png_bytes(
    doc: pymupdf.Document,
    page_num: int,
    dpi: int = 130,
    max_dim: int = 1280,
) -> bytes:
    """Render a 1-indexed page from an open PyMuPDF document to bounded PNG bytes."""
    if page_num < 1:
        raise ValueError(f"Page number must be >= 1, got {page_num}")
    if dpi <= 0 or max_dim <= 0:
        raise ValueError("dpi and max_dim must be positive")
    if page_num > len(doc):
        raise IndexError(f"Page {page_num} out of range ({len(doc)} pages)")
    page = doc[page_num - 1]
    base_scale = dpi / 72.0
    longest = max(page.rect.width, page.rect.height, 1.0)
    scale = min(base_scale, max_dim / longest)
    matrix = pymupdf.Matrix(scale, scale)
    pixmap = page.get_pixmap(matrix=matrix, alpha=False)
    return pixmap.tobytes("png")


def render_page_png_bytes(
    pdf_path: Path,
    page_num: int,
    dpi: int = 130,
    max_dim: int = 1280,
) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes capped at max_dim on the longest side."""
    if page_num < 1:
        raise ValueError(f"Page number must be >= 1, got {page_num}")
    if dpi <= 0 or max_dim <= 0:
        raise ValueError("dpi and max_dim must be positive")

    doc = pymupdf.open(str(pdf_path))
    if doc.is_encrypted and not doc.authenticate(""):
        doc.close()
        raise ValueError(f"PDF is password-protected: {pdf_path.name}")
    try:
        return _render_doc_page_png_bytes(doc, page_num, dpi=dpi, max_dim=max_dim)
    finally:
        doc.close()


def collect_page_images(
    store: VectorStore,
    results: list[SearchResult],
    max_pages: int = 2,
    dpi: int = 130,
    max_dim: int = 1280,
) -> list[PageImage]:
    """Render up to max_pages unique (source, page) images in retrieval rank order."""
    if max_pages <= 0:
        return []
    store.reload()
    seen: set[tuple[str, int]] = set()
    images: list[PageImage] = []
    open_docs: dict[Path, pymupdf.Document] = {}
    pdf_paths: dict[str, Path | None] = {}
    try:
        for item in results:
            source = item.chunk.source
            page_num = item.chunk.page
            key = (source, page_num)
            if key in seen:
                continue
            seen.add(key)

            if source not in pdf_paths:
                safe_id = store._manifest.get(source)
                candidate = store._safe_files_path(safe_id, ".pdf") if safe_id else None
                pdf_paths[source] = (
                    candidate if (candidate is not None and candidate.exists()) else None
                )
            pdf_path = pdf_paths[source]
            if pdf_path is None:
                continue

            try:
                doc = open_docs.get(pdf_path)
                if doc is None:
                    doc = pymupdf.open(str(pdf_path))
                    if doc.is_encrypted and not doc.authenticate(""):
                        doc.close()
                        raise ValueError(f"PDF is password-protected: {pdf_path.name}")
                    open_docs[pdf_path] = doc
                png_bytes = _render_doc_page_png_bytes(doc, page_num, dpi=dpi, max_dim=max_dim)
            except (OSError, ValueError, IndexError, RuntimeError):
                continue

            images.append(PageImage(source=source, page=page_num, png_bytes=png_bytes))
            if len(images) >= max_pages:
                break
    finally:
        for doc in open_docs.values():
            doc.close()
    return images
