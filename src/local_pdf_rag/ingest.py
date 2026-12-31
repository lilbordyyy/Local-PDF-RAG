"""PDF text extraction (structure-preserving Markdown) and overlapping chunking."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pymupdf


def _get_pymupdf() -> Any:
    mod = globals().get("pymupdf")
    if mod is None:
        import pymupdf as _pymupdf

        globals()["pymupdf"] = _pymupdf
        return _pymupdf
    return mod


def _get_pymupdf4llm() -> Any:
    mod = globals().get("pymupdf4llm")
    if mod is None:
        import pymupdf4llm as _pymupdf4llm

        globals()["pymupdf4llm"] = _pymupdf4llm
        return _pymupdf4llm
    return mod


def __getattr__(name: str) -> Any:
    """Lazy-load PyMuPDF and pymupdf4llm only when PDF extraction runs."""
    if name == "pymupdf":
        return _get_pymupdf()
    if name == "pymupdf4llm":
        return _get_pymupdf4llm()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

OcrCallback = Callable[[Path, list[int]], dict[int, str]]
ProgressCallback = Callable[[int, int, int], None]

DEFAULT_CHUNK_SIZE = 900
DEFAULT_CHUNK_OVERLAP = 120

_HORIZONTAL_WS = re.compile(r"[ \t]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")


def _normalize_page_text(text: str) -> str:
    """Normalize horizontal whitespace while preserving line and paragraph breaks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_WS.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    return _EXCESS_NEWLINES.sub("\n\n", joined).strip()


def parse_page_range(spec: str) -> tuple[int, int] | None:
    """Parse an optional 1-indexed page range like '1-15' or '7'."""
    cleaned = spec.strip()
    if not cleaned:
        return None
    if "-" in cleaned:
        parts = cleaned.split("-", 1)
        if not parts[0].strip().isdigit() or not parts[1].strip().isdigit():
            raise ValueError(f"Invalid page range: {spec!r}. Use e.g. '1-15' or '7'.")
        start, end = int(parts[0].strip()), int(parts[1].strip())
        if start < 1 or end < start:
            raise ValueError(f"Invalid page range: {spec!r}. Start must be >= 1 and <= end.")
        return (start, end)
    if cleaned.isdigit():
        page = int(cleaned)
        if page < 1:
            raise ValueError("Page number must be >= 1.")
        return (page, page)
    raise ValueError(f"Invalid page range: {spec!r}. Use e.g. '1-15' or '7'.")


@dataclass(frozen=True)
class Chunk:
    """A text chunk extracted from a single PDF page."""

    chunk_id: str
    source: str
    page: int
    text: str


def _page_needs_layout_markdown(page: pymupdf.Page) -> bool:
    """Return True when a page has drawings, tables, or side-by-side text columns."""
    drawings = page.get_drawings()
    if len(drawings) >= 4 or sum(len(d.get("items", ())) for d in drawings) >= 4:
        return True

    text_blocks = [
        b
        for b in page.get_text("blocks")
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]
    text_blocks.sort(key=lambda b: (b[1], b[0]))
    for i, bi in enumerate(text_blocks):
        x0_i, y0_i, x1_i, y1_i = bi[0], bi[1], bi[2], bi[3]
        for bj in text_blocks[i + 1 :]:
            x0_j, y0_j, x1_j, y1_j = bj[0], bj[1], bj[2], bj[3]
            if y0_j >= y1_i - 2.0:
                break
            if min(y1_i, y1_j) - max(y0_i, y0_j) > 2.0 and (
                x0_j >= x1_i + 8.0 or x0_i >= x1_j + 8.0
            ):
                return True
    return False


def extract_pages(
    pdf_path: Path,
    enable_ocr: bool = True,
    ocr_fn: OcrCallback | None = None,
    page_range: tuple[int, int] | None = None,
    ocr_scale: float = 1.5,
    ocr_progress_cb: ProgressCallback | None = None,
    min_text_chars: int = 20,
) -> list[tuple[int, str]]:
    """Extract non-empty pages as (1-indexed page, Markdown text), with OCR fallback."""
    pymupdf_mod = _get_pymupdf()
    try:
        doc = pymupdf_mod.open(str(pdf_path))
    except (pymupdf_mod.FileDataError, RuntimeError, OSError) as exc:
        raise ValueError(f"PDF could not be read ({pdf_path.name}): {exc}") from exc

    page_map: dict[int, str] = {}
    ocr_candidates: list[int] = []
    try:
        if doc.is_encrypted:
            if not doc.authenticate(""):
                raise ValueError(f"PDF is password-protected: {pdf_path.name}")

        total_pages = len(doc)
        if total_pages == 0:
            return []

        if page_range is not None:
            start_idx = max(0, page_range[0] - 1)
            end_idx = min(total_pages - 1, page_range[1] - 1)
            if start_idx > end_idx:
                return []
            zero_based_pages = list(range(start_idx, end_idx + 1))
        else:
            zero_based_pages = list(range(total_pages))

        # Fast pre-scan: route sparse/scanned pages to OCR, plain single-column
        # prose directly to quick_text, and layout-heavy pages to pymupdf4llm.
        layout_pages: list[int] = []
        fallback_text: dict[int, str] = {}
        for z_idx in zero_based_pages:
            page_num = z_idx + 1
            page = doc[z_idx]
            quick_text = _normalize_page_text(page.get_text("text"))
            if len(quick_text) >= min_text_chars:
                if _page_needs_layout_markdown(page):
                    layout_pages.append(z_idx)
                    fallback_text[page_num] = quick_text
                else:
                    page_map[page_num] = quick_text
            else:
                if quick_text:
                    page_map[page_num] = quick_text
                ocr_candidates.append(page_num)

        if layout_pages:
            pymupdf4llm_mod = _get_pymupdf4llm()
            try:
                raw_pages = pymupdf4llm_mod.to_markdown(
                    doc,
                    pages=layout_pages,
                    page_chunks=True,
                    show_progress=False,
                    use_ocr=False,
                )
            except Exception as exc:
                raise ValueError(
                    f"Failed to extract text from {pdf_path.name}: {exc}"
                ) from exc

            for idx, entry in enumerate(raw_pages):
                if idx < len(layout_pages) and len(raw_pages) == len(layout_pages):
                    page_num = layout_pages[idx] + 1
                else:
                    meta = entry.get("metadata", {}) if isinstance(entry, dict) else {}
                    raw_pnum = meta.get("page_number")
                    if raw_pnum is not None:
                        page_num = int(raw_pnum)
                    elif isinstance(meta.get("page"), int):
                        page_num = meta["page"] + 1
                    elif idx < len(layout_pages):
                        page_num = layout_pages[idx] + 1
                    else:
                        continue

                raw_text = entry.get("text", "") if isinstance(entry, dict) else str(entry)
                normalized = _normalize_page_text(raw_text)
                if normalized:
                    page_map[page_num] = normalized
                if len(normalized) < min_text_chars:
                    ocr_candidates.append(page_num)

            for z_idx in layout_pages:
                page_num = z_idx + 1
                if page_num not in page_map and fallback_text.get(page_num):
                    page_map[page_num] = fallback_text[page_num]

        # Ensure any selected page missing from both maps still gets OCR'd.
        seen_pages = set(page_map) | set(ocr_candidates)
        for z_idx in zero_based_pages:
            p_num = z_idx + 1
            if p_num not in seen_pages:
                ocr_candidates.append(p_num)
        ocr_candidates = sorted(set(ocr_candidates))
    finally:
        doc.close()

    if enable_ocr and ocr_candidates:
        if ocr_fn is None:
            from local_pdf_rag.ocr import ocr_pdf_pages

            ocr_map = ocr_pdf_pages(
                pdf_path,
                ocr_candidates,
                scale=ocr_scale,
                progress_cb=ocr_progress_cb,
            )
        else:
            ocr_map = ocr_fn(pdf_path, ocr_candidates)
        for page_num, raw_ocr_text in ocr_map.items():
            normalized = _normalize_page_text(raw_ocr_text)
            pnum = int(page_num)
            if normalized and len(normalized) > len(page_map.get(pnum, "")):
                page_map[pnum] = normalized

    return [(page_num, page_map[page_num]) for page_num in sorted(page_map)]


_MD_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*\|")


def _extract_table_header(text: str) -> str | None:
    """Return the last active Markdown table header+separator block in text, if any."""
    lines = text.splitlines()
    for idx in range(len(lines) - 2, -1, -1):
        if _MD_TABLE_SEP.match(lines[idx + 1]) and lines[idx].strip().startswith("|"):
            return f"{lines[idx].strip()}\n{lines[idx + 1].strip()}"
    return None


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks, keeping paragraphs and table headers intact."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    cleaned = _normalize_page_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    length = len(cleaned)
    min_step = max(1, chunk_size - overlap)
    active_header: str | None = None
    start = 0
    while start < length:
        prefix = ""
        if active_header and cleaned[start:].lstrip().startswith("|"):
            preview_lines = cleaned[start : start + 240].splitlines()[:2]
            has_sep = any(_MD_TABLE_SEP.match(line) for line in preview_lines)
            if not has_sep and len(active_header) + 2 < chunk_size:
                prefix = active_header + "\n"

        budget = max(1, chunk_size - len(prefix))
        end = min(start + budget, length)
        if end < length:
            midpoint = start + (budget // 2)
            split_at = cleaned.rfind("\n\n", midpoint, end)
            if split_at == -1:
                split_at = cleaned.rfind("\n", midpoint, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", midpoint, end)
            if split_at > start:
                end = split_at

        body = cleaned[start:end].strip()
        last_line_is_table = False
        if body:
            piece = (prefix + body) if prefix else body
            chunks.append(piece)
            last_line = next(
                (line for line in reversed(body.splitlines()) if line.strip()),
                "",
            )
            last_line_is_table = last_line.startswith("|")
            found_header = _extract_table_header(piece)
            if found_header:
                active_header = found_header
            elif not last_line_is_table:
                active_header = None

        if end >= length:
            break

        if overlap >= chunk_size // 2:
            next_start = min(end, max(end - overlap, start + min_step))
        else:
            next_start = max(start + 1, end - overlap)
        if active_header and last_line_is_table and next_start < length:
            # Keep table-continuation overlaps aligned to full row boundaries.
            if cleaned[next_start - 1] != "\n":
                nl_break = cleaned.find("\n", next_start, min(end + 1, length))
                if nl_break != -1 and nl_break + 1 < length:
                    next_start = nl_break + 1
                elif (
                    cleaned[next_start] not in " \n"
                    and cleaned[next_start - 1] not in " \n"
                ):
                    sp_break = cleaned.find(" ", next_start, end)
                    if sp_break != -1 and sp_break + 1 < length:
                        next_start = sp_break + 1
        elif (
            next_start < length
            and cleaned[next_start] not in " \n"
            and cleaned[next_start - 1] not in " \n"
        ):
            nl_break = cleaned.find("\n", next_start, end)
            sp_break = cleaned.find(" ", next_start, end)
            candidates = [pos for pos in (nl_break, sp_break) if pos != -1]
            word_break = min(candidates) if candidates else -1
            if word_break != -1 and word_break + 1 < length:
                next_start = word_break + 1
        while next_start < length and cleaned[next_start] in " \n":
            next_start += 1
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def ingest_pdf(
    pdf_path: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    enable_ocr: bool = True,
    ocr_fn: OcrCallback | None = None,
    page_range: tuple[int, int] | None = None,
    ocr_scale: float = 1.5,
    ocr_progress_cb: ProgressCallback | None = None,
    min_text_chars: int = 20,
) -> list[Chunk]:
    """Extract and chunk a single PDF file."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    source = path.name
    chunks: list[Chunk] = []
    for page_num, page_text in extract_pages(
        path,
        enable_ocr=enable_ocr,
        ocr_fn=ocr_fn,
        page_range=page_range,
        ocr_scale=ocr_scale,
        ocr_progress_cb=ocr_progress_cb,
        min_text_chars=min_text_chars,
    ):
        for idx, piece in enumerate(chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::p{page_num}::c{idx}",
                    source=source,
                    page=page_num,
                    text=piece,
                )
            )
    return chunks


def list_pdf_files(folder_path: Path | str) -> list[Path]:
    """Return sorted top-level PDF files matched case-insensitively (.pdf / .PDF)."""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )


def ingest_folder(
    folder_path: Path | str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    enable_ocr: bool = True,
    ocr_fn: OcrCallback | None = None,
) -> list[Chunk]:
    """Extract and chunk all top-level PDF files in a folder."""
    chunks: list[Chunk] = []
    for pdf_path in list_pdf_files(folder_path):
        chunks.extend(
            ingest_pdf(
                pdf_path,
                chunk_size=chunk_size,
                overlap=overlap,
                enable_ocr=enable_ocr,
                ocr_fn=ocr_fn,
            )
        )
    return chunks
