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
_MD_TABLE_SEP_LINE = re.compile(
    r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*(?::?-{3,}:?\s*\|?)?\s*$"
)
_MD_HEADING_PREFIX = re.compile(r"^\s{0,3}#{1,6}\s+")
_MD_BLOCKQUOTE_PREFIX = re.compile(r"^\s*>\s?")
_MD_BULLET_PREFIX = re.compile(r"^\s*[-*+]\s+")
_MD_LINK_PATTERN = re.compile(r"!?\[([^\]]+)\]\([^)]+\)")
_MD_BOLD_PATTERN = re.compile(r"\*\*([^*\n]+)\*\*|__([^_\n]+)__")
_MD_CODE_PATTERN = re.compile(r"`([^`\n]+)`")
_MD_ITALIC_PATTERN = re.compile(r"(?<!\w)\*([^*\n]+)\*(?!\w)")
_MD_STRIKE_PATTERN = re.compile(r"~~([^~\n]+)~~")
_MD_BR_PATTERN = re.compile(r"<br\s*/?>", re.IGNORECASE)
_MD_ESCAPE_PATTERN = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|])")
_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")
_ALNUM_PATTERN = re.compile(r"[A-Za-z0-9]")
_WS_PATTERN = re.compile(r"\s+")
_URL_PATTERN = re.compile(r"https?://\S+", re.IGNORECASE)
_MERGED_OCR_PATTERN = re.compile(r"[A-Za-z]{24,}")

_HIGHLIGHT_COLOR = (1.0, 0.92, 0.25)
_HIGHLIGHT_OPACITY = 0.45
_MAX_HIGHLIGHT_QUADS = 32


@dataclass(frozen=True)
class PageImage:
    """Rendered PNG snapshot of a single PDF page for multimodal Ollama calls."""

    source: str
    page: int
    png_bytes: bytes

    def to_base64(self) -> str:
        return base64.b64encode(self.png_bytes).decode("ascii")


@dataclass(frozen=True)
class HighlightedPage:
    """In-memory rendered PDF page preview with citation highlight metadata."""

    source: str
    page: int
    total_pages: int
    png_bytes: bytes
    match_count: int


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


def _strip_inline_markdown(text: str) -> str:
    """Strip common Markdown inline formatting while keeping formulas intact."""
    cleaned = _MD_BR_PATTERN.sub(" ", text)
    cleaned = _MD_LINK_PATTERN.sub(r"\1", cleaned)
    cleaned = _MD_BOLD_PATTERN.sub(lambda m: m.group(1) or m.group(2) or "", cleaned)
    cleaned = _MD_CODE_PATTERN.sub(r"\1", cleaned)
    cleaned = _MD_ITALIC_PATTERN.sub(r"\1", cleaned)
    cleaned = _MD_STRIKE_PATTERN.sub(r"\1", cleaned)
    cleaned = _MD_ESCAPE_PATTERN.sub(r"\1", cleaned)
    return _WS_PATTERN.sub(" ", cleaned).strip()


def _is_meaningful_anchor(phrase: str) -> bool:
    """Reject tiny or punctuation-only fragments that create noisy highlights."""
    if len(phrase) < 4:
        return False
    alnum_count = len(_ALNUM_PATTERN.findall(phrase))
    return alnum_count >= 3


def extract_highlight_anchors(text: str, max_anchors: int = 10) -> list[str]:
    """Extract concise, Markdown-free anchor phrases for PyMuPDF text search."""
    if not text or max_anchors <= 0:
        return []

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    segments: list[str] = []
    prose_lines: list[str] = []

    def _flush_prose() -> None:
        if prose_lines:
            joined = _WS_PATTERN.sub(" ", " ".join(prose_lines)).strip()
            if joined:
                segments.append(joined)
            prose_lines.clear()

    for raw_line in normalized.split("\n"):
        stripped = raw_line.strip()
        if not stripped:
            _flush_prose()
            continue
        if _MD_TABLE_SEP_LINE.match(stripped):
            _flush_prose()
            continue
        if "|" in stripped and (
            stripped.startswith("|") or stripped.endswith("|") or " | " in stripped
        ):
            _flush_prose()
            for raw_cell in stripped.strip("|").split("|"):
                cell = _strip_inline_markdown(raw_cell)
                if cell:
                    segments.append(cell)
            continue
        if _MD_HEADING_PREFIX.match(stripped):
            _flush_prose()
            heading = _strip_inline_markdown(_MD_HEADING_PREFIX.sub("", stripped))
            if heading:
                segments.append(heading)
            continue
        if _MD_BULLET_PREFIX.match(stripped) or _MD_BLOCKQUOTE_PREFIX.match(stripped):
            _flush_prose()
            line = _MD_BLOCKQUOTE_PREFIX.sub("", stripped)
            line = _MD_BULLET_PREFIX.sub("", line)
            cleaned_line = _strip_inline_markdown(line)
            if cleaned_line:
                prose_lines.append(cleaned_line)
            continue
        cleaned_line = _strip_inline_markdown(stripped)
        if cleaned_line:
            prose_lines.append(cleaned_line)
    _flush_prose()

    anchors: list[str] = []
    seen: set[str] = set()

    def _add_anchor(candidate: str) -> None:
        cleaned = candidate.strip(" |#*`")
        cleaned = _WS_PATTERN.sub(" ", cleaned).strip()
        if not _is_meaningful_anchor(cleaned):
            return
        key = cleaned.casefold()
        if key in seen:
            return
        seen.add(key)
        anchors.append(cleaned)

    for segment in segments:
        clauses = _SENTENCE_SPLIT_PATTERN.split(segment)
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            if len(clause) <= 75:
                _add_anchor(clause)
            else:
                words = clause.split()
                window: list[str] = []
                window_len = 0
                for word in words:
                    added_len = len(word) + (1 if window else 0)
                    if window and (len(window) >= 8 or window_len + added_len > 68):
                        _add_anchor(" ".join(window))
                        window = [word]
                        window_len = len(word)
                    else:
                        window.append(word)
                        window_len += added_len
                if window:
                    _add_anchor(" ".join(window))
            if len(anchors) >= max_anchors:
                return anchors[:max_anchors]
    return anchors[:max_anchors]


def _search_anchor_quads(page: pymupdf.Page, anchor: str) -> list[pymupdf.Quad]:
    """Search for anchor quads, falling back to shorter sub-phrases on long misses."""
    quads = page.search_for(anchor, quads=True)
    if quads:
        return list(quads)

    words = anchor.split()
    if len(words) < 5:
        return []

    found: list[pymupdf.Quad] = []
    window_size = 4
    starts = list(range(0, len(words) - window_size + 1, window_size))
    last_start = len(words) - window_size
    if starts[-1] != last_start:
        starts.append(last_start)
    for start in starts:
        sub = " ".join(words[start : start + window_size])
        if not _is_meaningful_anchor(sub):
            continue
        sub_quads = page.search_for(sub, quads=True)
        if sub_quads:
            found.extend(sub_quads)
    return found


def render_highlighted_page(
    pdf_path: Path,
    page_num: int,
    highlight_text: str | None = None,
    *,
    dpi: int = 130,
    max_dim: int = 1280,
    source: str | None = None,
) -> HighlightedPage:
    """Render a 1-indexed PDF page to PNG in memory with optional citation highlights.

    Highlights are added strictly to the in-memory PyMuPDF document and never saved back
    to disk. Scanned or non-matching pages fall back cleanly to an unhighlighted image.
    """
    if page_num < 1:
        raise ValueError(f"Page number must be >= 1, got {page_num}")
    if dpi <= 0 or max_dim <= 0:
        raise ValueError("dpi and max_dim must be positive")

    doc = pymupdf.open(str(pdf_path))
    if doc.is_encrypted and not doc.authenticate(""):
        doc.close()
        raise ValueError(f"PDF is password-protected: {pdf_path.name}")

    try:
        total_pages = len(doc)
        if page_num > total_pages:
            raise IndexError(f"Page {page_num} out of range ({total_pages} pages)")

        page = doc[page_num - 1]
        match_count = 0
        if highlight_text and highlight_text.strip():
            anchors = extract_highlight_anchors(highlight_text)
            seen_rects: set[tuple[float, float, float, float]] = set()
            total_quads = 0
            for anchor in anchors:
                if total_quads >= _MAX_HIGHLIGHT_QUADS:
                    break
                raw_quads = _search_anchor_quads(page, anchor)
                unique_quads: list[pymupdf.Quad] = []
                for quad in raw_quads:
                    rect = quad.rect
                    rect_key = (
                        round(rect.x0, 1),
                        round(rect.y0, 1),
                        round(rect.x1, 1),
                        round(rect.y1, 1),
                    )
                    if rect_key in seen_rects:
                        continue
                    seen_rects.add(rect_key)
                    unique_quads.append(quad)
                    if total_quads + len(unique_quads) >= _MAX_HIGHLIGHT_QUADS:
                        break
                if not unique_quads:
                    continue
                annot = page.add_highlight_annot(unique_quads)
                annot.set_colors(stroke=_HIGHLIGHT_COLOR)
                annot.set_opacity(_HIGHLIGHT_OPACITY)
                annot.update()
                total_quads += len(unique_quads)
                match_count += 1

        png_bytes = _render_doc_page_png_bytes(doc, page_num, dpi=dpi, max_dim=max_dim)
        return HighlightedPage(
            source=source or pdf_path.name,
            page=page_num,
            total_pages=total_pages,
            png_bytes=png_bytes,
            match_count=match_count,
        )
    finally:
        doc.close()


def render_store_page(
    store: VectorStore,
    source: str,
    page_num: int,
    highlight_text: str | None = None,
    *,
    dpi: int = 130,
    max_dim: int = 1280,
) -> HighlightedPage | None:
    """Render an indexed PDF page from VectorStore with optional citation highlights."""
    pdf_path = store.get_pdf_path(source)
    if pdf_path is None:
        return None
    return render_highlighted_page(
        pdf_path,
        page_num,
        highlight_text=highlight_text,
        dpi=dpi,
        max_dim=max_dim,
        source=source,
    )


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
