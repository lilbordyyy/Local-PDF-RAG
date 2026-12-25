"""Unit tests for PDF extraction and chunking."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import make_pdf

from local_pdf_rag.ingest import chunk_text, extract_pages, ingest_folder, ingest_pdf


def test_extract_pages_skips_empty_and_normalizes_whitespace(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "notes.pdf",
        [
            "Newton   first   law\n\nstates inertia.",
            "   ",
            "Kinetic energy equals half mass times velocity squared.",
        ],
    )
    pages = extract_pages(pdf_path, enable_ocr=False)
    assert [p for p, _ in pages] == [1, 3]
    assert "Newton first law" in pages[0][1]
    assert "states inertia." in pages[0][1]
    assert "\n" in pages[0][1]
    assert "Kinetic energy equals half mass times velocity squared." in pages[1][1]


def test_chunk_text_respects_size_and_overlap() -> None:
    words = [f"word{i}" for i in range(60)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=120, overlap=25)
    assert len(chunks) > 2
    assert all(len(chunk) <= 120 for chunk in chunks)
    # Consecutive chunks should share at least one word from the overlap region.
    for left, right in zip(chunks, chunks[1:], strict=False):
        assert set(left.split()) & set(right.split())


def test_chunk_text_edge_cases_and_validation() -> None:
    assert chunk_text("   ") == []
    assert chunk_text("short text", chunk_size=450, overlap=60) == ["short text"]
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=50, overlap=50)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=50, overlap=-1)


def test_ingest_pdf_assigns_deterministic_chunk_ids(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "physics.pdf",
        ["Force equals mass times acceleration.", "Momentum is mass times velocity."],
    )
    chunks = ingest_pdf(pdf_path, chunk_size=450, overlap=60)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "physics.pdf::p1::c0"
    assert chunks[0].source == "physics.pdf"
    assert chunks[0].page == 1
    assert chunks[1].chunk_id == "physics.pdf::p2::c0"
    assert chunks[1].page == 2


def test_ingest_folder_reads_all_pdfs_sorted(tmp_path: Path) -> None:
    make_pdf(tmp_path / "b_stats.pdf", ["Mean is the arithmetic average."])
    make_pdf(tmp_path / "a_chem.PDF", ["Atomic number equals proton count."])
    chunks = ingest_folder(tmp_path)
    assert [chunk.source for chunk in chunks] == ["a_chem.PDF", "b_stats.pdf"]


def test_chunk_text_large_overlap_makes_steady_progress() -> None:
    words = [f"term{i}" for i in range(40)]
    text = " ".join(words)
    chunks = chunk_text(text, chunk_size=60, overlap=40)
    assert 2 <= len(chunks) <= 20


def test_corrupt_pdf_raises_value_error(tmp_path: Path) -> None:
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf file at all")
    with pytest.raises(ValueError):
        extract_pages(bad_pdf, enable_ocr=False)


def test_normalize_page_text_preserves_markdown_tables_and_paragraphs() -> None:
    from local_pdf_rag.ingest import _normalize_page_text

    raw = (
        "Heading   One\r\n\r\n\r\n"
        "| Subject | Date |\r\n"
        "| --- | --- |\r\n"
        "| Physics   WPH1301 | 17/10/2025 |\r\n"
    )
    cleaned = _normalize_page_text(raw)
    assert cleaned == (
        "Heading One\n\n"
        "| Subject | Date |\n"
        "| --- | --- |\n"
        "| Physics WPH1301 | 17/10/2025 |"
    )


def test_chunk_text_prefers_paragraph_and_line_breaks() -> None:
    text = (
        "Paragraph one has several words explaining the first law.\n\n"
        "| ColA | ColB |\n"
        "| --- | --- |\n"
        "| Row1 | Val1 |\n"
        "| Row2 | Val2 |\n"
        "| Row3 | Val3 |"
    )
    chunks = chunk_text(text, chunk_size=85, overlap=10)
    assert len(chunks) >= 2
    assert chunks[0] == "Paragraph one has several words explaining the first law."
    assert "| ColA | ColB |" in chunks[1]


def test_chunk_text_repeats_markdown_table_header_on_split() -> None:
    table = (
        "| Subject | Date |\n"
        "| --- | --- |\n"
        "| Chemistry WCH1101 | 09/10/2025 |\n"
        "| Mathematics WME0101 | 13/10/2025 |\n"
        "| Physics WPH1301 | 17/10/2025 |\n"
        "| Biology WBI1101 | 20/10/2025 |"
    )
    chunks = chunk_text(table, chunk_size=110, overlap=15)
    assert len(chunks) >= 2
    assert all("| Subject | Date |" in chunk for chunk in chunks)


def test_extract_pages_skips_pymupdf4llm_for_scanned_pages(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_path = make_pdf(tmp_path / "scanned.pdf", ["   ", ""])

    def fake_ocr(_path: Path, page_numbers: list[int]) -> dict[int, str]:
        return {p: f"OCR text from page {p} with enough characters." for p in page_numbers}

    with patch("local_pdf_rag.ingest.pymupdf4llm.to_markdown") as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=True, ocr_fn=fake_ocr)

    mock_md.assert_not_called()
    assert pages == [
        (1, "OCR text from page 1 with enough characters."),
        (2, "OCR text from page 2 with enough characters."),
    ]
