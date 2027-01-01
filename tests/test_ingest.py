"""Unit tests for PDF extraction and chunking."""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf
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


@pytest.mark.parametrize(
    ("filename", "contents"),
    [
        ("empty.pdf", b""),
        ("corrupt.pdf", b"not a real pdf file at all"),
    ],
)
def test_unreadable_pdf_raises_value_error(
    tmp_path: Path, filename: str, contents: bytes
) -> None:
    bad_pdf = tmp_path / filename
    bad_pdf.write_bytes(contents)
    for read_pdf in (extract_pages, ingest_pdf):
        with pytest.raises(ValueError, match=re.escape(f"PDF could not be read ({filename})")):
            read_pdf(bad_pdf, enable_ocr=False)


def test_ingest_blank_pdf_returns_no_chunks(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "blank.pdf", ["", "   "])
    assert extract_pages(pdf_path, enable_ocr=False) == []
    assert ingest_pdf(pdf_path, enable_ocr=False) == []


def test_ingest_blank_pdf_with_empty_offline_ocr_returns_no_chunks(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "blank-scanned.pdf", ["", " "])
    calls = []

    def empty_ocr(path: Path, page_numbers: list[int]) -> dict[int, str]:
        calls.append((path, page_numbers))
        return {page: " " for page in page_numbers}

    assert ingest_pdf(pdf_path, enable_ocr=True, ocr_fn=empty_ocr) == []
    assert calls == [(pdf_path, [1, 2])]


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


def test_chunk_text_keeps_table_headers_and_rows_intact_on_wide_table() -> None:
    header = "| Subject | Details | Date |\n| --- | --- | --- |"
    rows = [
        f"| Physics Unit {i:02d} | Extended calculation notes and syllabus review | 09/10/2025 |"
        for i in range(1, 31)
    ]
    table = "\n".join([header, *rows])

    chunks = chunk_text(table, chunk_size=900, overlap=120)

    assert len(chunks) >= 3
    for chunk in chunks:
        assert len(chunk) <= 900
        assert chunk.startswith(header + "\n")
        assert all(line.startswith("|") for line in chunk.splitlines())
    joined = "\n".join(chunks)
    for row in rows:
        assert row in joined


def test_chunk_text_keeps_table_header_when_row_exceeds_overlap() -> None:
    header = "| Subject | Details | Date |\n| --- | --- | --- |"
    detail = "Extended syllabus notes covering waves, optics, electricity, and mechanics"
    rows = [
        f"| Course Unit {i:02d} | {detail} with worked example {i:02d} for exam prep | 15/10/2025 |"
        for i in range(1, 15)
    ]
    table = "\n".join([header, *rows])

    chunks = chunk_text(table, chunk_size=900, overlap=120)

    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) <= 900
        assert chunk.startswith(header + "\n")
        assert all(line.startswith("|") for line in chunk.splitlines())
    joined = "\n".join(chunks)
    for row in rows:
        assert row in joined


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


def test_extract_pages_fast_paths_plain_prose_pages(tmp_path: Path) -> None:
    from unittest.mock import patch

    pdf_path = make_pdf(
        tmp_path / "plain.pdf",
        [
            "Newton first law states that an object remains at rest unless acted on.\n\n"
            "The second law relates net force to mass and acceleration.",
        ],
    )

    with patch("local_pdf_rag.ingest.pymupdf4llm.to_markdown") as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=False)

    mock_md.assert_not_called()
    assert len(pages) == 1
    assert pages[0][0] == 1
    assert "Newton first law" in pages[0][1]
    assert "second law relates net force" in pages[0][1]


def test_extract_pages_routes_drawn_table_pages_to_pymupdf4llm(tmp_path: Path) -> None:
    from unittest.mock import patch

    import pymupdf

    pdf_path = tmp_path / "table.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for y in (100, 130, 160, 190):
        page.draw_line((72, y), (400, y))
    page.insert_text((80, 120), "Header A Header B Header C")
    page.insert_text((80, 150), "Value 1 Value 2 Value 3")
    doc.save(str(pdf_path))
    doc.close()

    with patch(
        "local_pdf_rag.ingest.pymupdf4llm.to_markdown",
        return_value=[{"text": "| A | B |\n| --- | --- |\n| 1 | 2 |", "metadata": {"page": 0}}],
    ) as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=False)

    mock_md.assert_called_once()
    assert mock_md.call_args.kwargs["pages"] == [0]
    assert pages == [(1, "| A | B |\n| --- | --- |\n| 1 | 2 |")]


def test_extract_pages_routes_compound_drawing_path_to_pymupdf4llm(tmp_path: Path) -> None:
    from unittest.mock import patch

    import pymupdf

    pdf_path = tmp_path / "compound.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    shape = page.new_shape()
    for y in (100, 130, 160, 190):
        shape.draw_line((72, y), (400, y))
    shape.finish()
    shape.commit()
    page.insert_text((80, 120), "Compound drawing table with enough selectable text.")
    doc.save(str(pdf_path))
    doc.close()

    check = pymupdf.open(str(pdf_path))
    assert len(check[0].get_drawings()) == 1
    check.close()

    with patch(
        "local_pdf_rag.ingest.pymupdf4llm.to_markdown",
        return_value=[{"text": "Compound path Markdown text.", "metadata": {"page": 0}}],
    ) as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=False)

    mock_md.assert_called_once()
    assert pages == [(1, "Compound path Markdown text.")]


def test_extract_pages_uses_quick_text_when_layout_markdown_is_empty(tmp_path: Path) -> None:
    from unittest.mock import patch

    import pymupdf

    pdf_path = tmp_path / "empty_layout.md.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    for y in (100, 130, 160, 190):
        page.draw_line((72, y), (400, y))
    page.insert_text((80, 120), "Readable text retained when layout extraction is empty.")
    doc.save(str(pdf_path))
    doc.close()

    with patch(
        "local_pdf_rag.ingest.pymupdf4llm.to_markdown",
        return_value=[{"text": "", "metadata": {"page": 0}}],
    ) as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=False)

    mock_md.assert_called_once()
    assert pages == [(1, "Readable text retained when layout extraction is empty.")]


def test_chunk_text_does_not_repeat_table_header_for_later_prose(tmp_path: Path) -> None:
    table = "| X | Y |\n| --- | --- |\n| 1 | 2 |\n\n"
    prose = "A sufficiently long prose sentence follows the table and ends this chunk. "
    text = table + prose * 2 + "\n|x - y| <= 1 is the condition used later in this derivation."

    chunks = chunk_text(text, chunk_size=100, overlap=0)

    formula_chunks = [chunk for chunk in chunks if "|x - y| <= 1" in chunk]
    assert formula_chunks
    assert all("| X | Y |" not in chunk for chunk in formula_chunks)


def test_extract_pages_routes_two_column_pages_to_pymupdf4llm(tmp_path: Path) -> None:
    from unittest.mock import patch

    import pymupdf

    pdf_path = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 72, 250, 300),
        "Left column text discussing kinematics and velocity over time.",
        fontsize=11,
    )
    page.insert_textbox(
        pymupdf.Rect(300, 72, 520, 300),
        "Right column text discussing momentum and conservation laws.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    with patch(
        "local_pdf_rag.ingest.pymupdf4llm.to_markdown",
        return_value=[{"text": "Ordered two-column markdown text.", "metadata": {"page": 0}}],
    ) as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=False)

    mock_md.assert_called_once()
    assert mock_md.call_args.kwargs["pages"] == [0]
    assert pages == [(1, "Ordered two-column markdown text.")]


def test_extract_pages_mixed_pdf_routes_only_layout_pages(tmp_path: Path) -> None:
    from unittest.mock import patch

    import pymupdf

    pdf_path = tmp_path / "mixed.pdf"
    doc = pymupdf.open()

    # Page 1 (index 0): plain single-column prose
    p1 = doc.new_page()
    p1.insert_textbox(
        pymupdf.Rect(72, 72, 520, 400),
        "Plain single-column prose with enough selectable text for fast path.",
        fontsize=11,
    )

    # Page 2 (index 1): drawn table grid (>= 4 drawings)
    p2 = doc.new_page()
    for y in (100, 130, 160, 190):
        p2.draw_line((72, y), (400, y))
    p2.insert_text((80, 120), "ColA ColB ColC table row text")

    # Page 3 (index 2): empty/scanned
    doc.new_page()

    doc.save(str(pdf_path))
    doc.close()

    def fake_ocr(_path: Path, page_numbers: list[int]) -> dict[int, str]:
        return {p: f"Scanned OCR content for page {p}." for p in page_numbers}

    with patch(
        "local_pdf_rag.ingest.pymupdf4llm.to_markdown",
        return_value=[{"text": "Layout markdown for page 2.", "metadata": {"page": 1}}],
    ) as mock_md:
        pages = extract_pages(pdf_path, enable_ocr=True, ocr_fn=fake_ocr)

    mock_md.assert_called_once()
    assert mock_md.call_args.kwargs["pages"] == [1]
    assert pages == [
        (1, "Plain single-column prose with enough selectable text for fast path."),
        (2, "Layout markdown for page 2."),
        (3, "Scanned OCR content for page 3."),
    ]


def test_ingest_lazy_loads_pymupdf_and_skips_pymupdf4llm_for_plain_prose(tmp_path: Path) -> None:
    import subprocess
    import sys

    pdf_path = make_pdf(
        tmp_path / "plain_lazy.pdf",
        ["Conservation of momentum holds in closed inertial systems without external force."],
    )
    code = (
        "import sys; "
        "from pathlib import Path; "
        "import local_pdf_rag.ingest as ing; "
        "assert 'pymupdf' not in sys.modules; "
        "assert 'pymupdf4llm' not in sys.modules; "
        f"pages = ing.extract_pages(Path({str(pdf_path)!r}), enable_ocr=False); "
        "assert len(pages) == 1 and 'momentum' in pages[0][1].lower(); "
        "assert 'pymupdf' in sys.modules; "
        "assert 'pymupdf4llm' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _save_encrypted_pdf(path: Path, text: str, *, user_pw: str) -> None:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), text)
    doc.save(
        str(path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw=user_pw,
    )
    doc.close()


def test_extract_pages_rejects_password_protected_pdf(tmp_path: Path) -> None:
    locked = tmp_path / "locked.pdf"
    _save_encrypted_pdf(locked, "Secret content that needs a password", user_pw="user-secret")

    with pytest.raises(ValueError, match="password-protected.*locked.pdf"):
        extract_pages(locked)


def test_extract_pages_reads_pdf_with_only_an_owner_password(tmp_path: Path) -> None:
    owner_only = tmp_path / "owner_only.pdf"
    _save_encrypted_pdf(
        owner_only, "This page opens with an empty user password.", user_pw=""
    )

    pages = extract_pages(owner_only)

    assert [page for page, _ in pages] == [1]
    assert "empty user password" in pages[0][1]
