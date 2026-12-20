"""PDF text extraction and overlapping character chunking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    """A text chunk extracted from a single PDF page."""

    chunk_id: str
    source: str
    page: int
    text: str


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract normalized non-empty text pages as (1-indexed page, text) pairs."""
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        normalized = " ".join(raw_text.split())
        if normalized:
            pages.append((page_num, normalized))
    return pages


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

        next_start = max(start + 1, end - overlap)
        while next_start < length and cleaned[next_start] == " ":
            next_start += 1
        start = next_start

    return chunks


def ingest_pdf(pdf_path: Path | str, chunk_size: int = 450, overlap: int = 60) -> list[Chunk]:
    """Extract and chunk a single PDF file."""
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    source = path.name
    chunks: list[Chunk] = []
    for page_num, page_text in extract_pages(path):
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


def ingest_folder(
    folder_path: Path | str,
    chunk_size: int = 450,
    overlap: int = 60,
) -> list[Chunk]:
    """Extract and chunk all top-level PDF files in a folder."""
    folder = Path(folder_path)
    if not folder.exists() or not folder.is_dir():
        raise NotADirectoryError(f"Folder not found: {folder}")

    chunks: list[Chunk] = []
    for pdf_path in sorted(folder.glob("*.pdf")):
        if pdf_path.is_file():
            chunks.extend(ingest_pdf(pdf_path, chunk_size=chunk_size, overlap=overlap))
    return chunks
