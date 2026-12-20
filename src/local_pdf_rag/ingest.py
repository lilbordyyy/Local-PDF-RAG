"""PDF text extraction and overlapping character chunking."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError, PdfReadError

OcrCallback = Callable[[Path, list[int]], dict[int, str]]
ProgressCallback = Callable[[int, int, int], None]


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


def extract_pages(
    pdf_path: Path,
    enable_ocr: bool = True,
    ocr_fn: OcrCallback | None = None,
    page_range: tuple[int, int] | None = None,
    ocr_scale: float = 1.5,
    ocr_progress_cb: ProgressCallback | None = None,
    min_text_chars: int = 20,
) -> list[tuple[int, str]]:
    """Extract non-empty pages as (1-indexed page, text), with OCR fallback for sparse pages."""
    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise ValueError(f"PDF is password-protected: {pdf_path.name}")
    except FileNotDecryptedError as exc:
        raise ValueError(f"PDF is password-protected: {pdf_path.name}") from exc
    except PdfReadError as exc:
        raise ValueError(f"PDF could not be read ({pdf_path.name}): {exc}") from exc

    page_map: dict[int, str] = {}
    ocr_candidates: list[int] = []
    for page_num, page in enumerate(reader.pages, start=1):
        if page_range is not None and not (page_range[0] <= page_num <= page_range[1]):
            continue
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            raise ValueError(
                f"Failed to extract page {page_num} from {pdf_path.name}: {exc}"
            ) from exc
        normalized = " ".join(raw_text.split())
        if normalized:
            page_map[page_num] = normalized
        if len(normalized) < min_text_chars:
            ocr_candidates.append(page_num)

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
            normalized = " ".join(raw_ocr_text.split())
            pnum = int(page_num)
            if normalized and len(normalized) > len(page_map.get(pnum, "")):
                page_map[pnum] = normalized

    return [(page_num, page_map[page_num]) for page_num in sorted(page_map)]


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 60) -> list[str]:
    """Split text into overlapping chunks, preferring whitespace boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and less than chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    length = len(cleaned)
    min_step = max(1, chunk_size - overlap)
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            midpoint = start + (chunk_size // 2)
            split_at = cleaned.rfind(" ", midpoint, end)
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= length:
            break

        next_start = max(end - overlap, start + min_step)
        if next_start < length and cleaned[next_start] != " " and cleaned[next_start - 1] != " ":
            word_break = cleaned.find(" ", next_start, end)
            if word_break != -1 and word_break + 1 < length:
                next_start = word_break + 1
        while next_start < length and cleaned[next_start] == " ":
            next_start += 1
        if next_start <= start:
            next_start = start + 1
        start = next_start

    return chunks


def ingest_pdf(
    pdf_path: Path | str,
    chunk_size: int = 450,
    overlap: int = 60,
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
    chunk_size: int = 450,
    overlap: int = 60,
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
