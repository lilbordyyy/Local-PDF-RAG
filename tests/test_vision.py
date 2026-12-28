"""Offline unit tests for local PDF page rendering and Vision heuristics."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag.ingest import Chunk
from local_pdf_rag.store import SearchResult, VectorStore
from local_pdf_rag.vision import (
    collect_page_images,
    extract_highlight_anchors,
    render_highlighted_page,
    render_page_png_bytes,
    render_store_page,
    should_use_vision,
)


def _result(text: str, source: str = "notes.pdf", page: int = 1) -> SearchResult:
    return SearchResult(
        chunk=Chunk(chunk_id=f"{source}::p{page}::c0", source=source, page=page, text=text),
        score=0.9,
    )


def test_should_use_vision_auto_always_off_and_unsupported() -> None:
    plain = [_result("Newton first law states inertia.")]
    table = [_result("| Subject | Date |\n| --- | --- |\n| Physics | 17/10/2025 |")]
    merged_ocr = [_result("THISDOCUMENTISNOTACERTIFICATE End")]

    assert should_use_vision("Explain inertia", plain, mode="auto") is False
    assert should_use_vision("Describe the graph", plain, mode="auto") is True
    assert should_use_vision("What is the exam date?", table, mode="auto") is True
    assert should_use_vision("Check certificate", merged_ocr, mode="auto") is True
    assert should_use_vision("Explain inertia", plain, mode="always") is True
    assert should_use_vision("Describe the graph", plain, mode="off") is False
    assert (
        should_use_vision("Describe the graph", plain, mode="always", model_supports_vision=False)
        is False
    )
    assert should_use_vision("Describe the graph", [], mode="always") is False


def test_render_page_png_bytes_and_collect_from_store(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "exam_notes.pdf",
        [
            "Physics WPH1301 timetable page one.",
            "Energy versus displacement graph page two.",
        ],
    )
    png_bytes = render_page_png_bytes(pdf_path, page_num=1, dpi=96, max_dim=800)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path)

    stored_path = store.get_pdf_path("exam_notes.pdf")
    assert stored_path is not None and stored_path.exists()

    results = [
        _result("page one", source="exam_notes.pdf", page=1),
        _result("page one duplicate", source="exam_notes.pdf", page=1),
        _result("page two", source="exam_notes.pdf", page=2),
    ]
    images = collect_page_images(store, results, max_pages=2)
    assert [(img.source, img.page) for img in images] == [
        ("exam_notes.pdf", 1),
        ("exam_notes.pdf", 2),
    ]
    assert images[0].to_base64()

    assert store.delete_pdf("exam_notes.pdf") is True
    assert store.get_pdf_path("exam_notes.pdf") is None
    assert not stored_path.exists()


def test_owner_password_pdf_renders_with_empty_user_password(tmp_path: Path) -> None:
    pdf_path = tmp_path / "owner_password.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "This encrypted page remains accessible to the empty user password.")
    doc.save(
        str(pdf_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="secret",
        user_pw="",
    )
    doc.close()

    png_bytes = render_page_png_bytes(pdf_path, page_num=1)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    images = collect_page_images(
        store, [_result("encrypted page", source="owner_password.pdf")]
    )
    assert len(images) == 1
    assert images[0].png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_should_use_vision_word_boundaries_urls_and_compact_tables() -> None:
    plain = [_result("See https://example.com/abcdefghijklmnopqrstuvwxyz for details.")]
    compact_table = [_result("|A|B|\n|---|---|\n|1|2|")]

    assert should_use_vision("Summarize this paragraph", plain, mode="auto") is False
    assert (
        should_use_vision("Is the equilibrium unstable or suitable?", plain, mode="auto")
        is False
    )
    assert should_use_vision("Explain config settings", plain, mode="auto") is False
    assert should_use_vision("Read the value", compact_table, mode="auto") is True


def test_should_use_vision_ignores_table_outside_top_two_chunks() -> None:
    results = [
        _result("First plain text chunk.", page=1),
        _result("Second plain text chunk.", page=2),
        _result("| Subject | Date |\n| --- | --- |\n| Physics | 17/10/2025 |", page=3),
    ]
    assert should_use_vision("What is inertia?", results, mode="auto") is False


def test_extract_highlight_anchors_strips_markdown_headings_tables_and_emphasis() -> None:
    chunk_text = (
        "## Linear Momentum\n\n"
        "- **Linear momentum** equals `mass times velocity` with W\\_net in closed systems.\n"
        "| Subject | Exam Date |\n"
        "| --- | --- |\n"
        "| Physics<br>Unit 3 | 17/10/2025 |\n"
    )
    anchors = extract_highlight_anchors(chunk_text)
    assert "Linear Momentum" in anchors
    assert any("Linear momentum equals mass times velocity with W_net" in a for a in anchors)
    assert "Physics Unit 3" in anchors
    assert "17/10/2025" in anchors
    assert all(
        "---" not in a and "|" not in a and "**" not in a and "<br>" not in a
        for a in anchors
    )


def test_render_highlighted_page_highlights_multiline_and_markdown_without_mutating_pdf(
    tmp_path: Path,
) -> None:
    pdf_path = make_pdf(
        tmp_path / "mechanics.pdf",
        [
            "Page one introduction to classical mechanics.",
            (
                "Linear Momentum\n"
                "Linear momentum is defined as the product of\n"
                "an object mass and velocity in closed systems."
            ),
            "Physics 17/10/2025 exam timetable page three.",
        ],
    )
    original_bytes = pdf_path.read_bytes()

    plain = render_highlighted_page(pdf_path, page_num=2, highlight_text=None)
    highlighted = render_highlighted_page(
        pdf_path,
        page_num=2,
        highlight_text=(
            "## Linear Momentum\n"
            "**Linear momentum** is defined as the product of\n"
            "an object mass and velocity in closed systems."
        ),
    )

    assert highlighted.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert highlighted.page == 2
    assert highlighted.total_pages == 3
    assert highlighted.match_count >= 1
    assert highlighted.png_bytes != plain.png_bytes
    assert pdf_path.read_bytes() == original_bytes

    # Table-formatted Markdown chunk highlights matching cells cleanly.
    plain_p3 = render_highlighted_page(pdf_path, page_num=3, highlight_text=None)
    table_hi = render_highlighted_page(
        pdf_path,
        page_num=3,
        highlight_text="| Subject | Date |\n| --- | --- |\n| Physics | 17/10/2025 |",
    )
    assert table_hi.match_count >= 1
    assert table_hi.png_bytes != plain_p3.png_bytes

    # VectorStore integration reuses stored PDF copy without mutating data/files.
    store = VectorStore(data_dir=tmp_path / "store", embedder=FakeEmbedder())
    store.add_pdf(pdf_path, enable_ocr=False)
    stored_pdf = store.get_pdf_path("mechanics.pdf")
    assert stored_pdf is not None
    stored_before = stored_pdf.read_bytes()

    from_store = render_store_page(
        store,
        "mechanics.pdf",
        2,
        highlight_text="Linear momentum is defined as the product of an object mass and velocity.",
    )
    assert from_store is not None
    assert from_store.source == "mechanics.pdf"
    assert from_store.total_pages == 3
    assert from_store.match_count >= 1
    assert stored_pdf.read_bytes() == stored_before
    assert render_store_page(store, "missing.pdf", 1, highlight_text="anything") is None


def test_render_highlighted_page_falls_back_on_scanned_and_no_match_pages(
    tmp_path: Path,
) -> None:
    # Scanned/image-only PDF with a drawn shape and zero selectable text.
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_rect(pymupdf.Rect(72, 72, 240, 180), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    doc.save(str(scanned_pdf))
    doc.close()

    plain_scanned = render_highlighted_page(scanned_pdf, page_num=1, highlight_text=None)
    ocr_attempt = render_highlighted_page(
        scanned_pdf,
        page_num=1,
        highlight_text="Text extracted only via OCR on a scanned image page.",
    )
    assert ocr_attempt.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert ocr_attempt.match_count == 0
    assert ocr_attempt.total_pages == 1
    assert ocr_attempt.png_bytes == plain_scanned.png_bytes

    # Text PDF with non-matching highlight text also falls back cleanly.
    text_pdf = make_pdf(tmp_path / "plain.pdf", ["Only thermodynamics appears on this page."])
    plain_text = render_highlighted_page(text_pdf, page_num=1, highlight_text=None)
    no_match = render_highlighted_page(
        text_pdf,
        page_num=1,
        highlight_text="Completely unrelated quantum chromodynamics paragraph.",
    )
    assert no_match.match_count == 0
    assert no_match.png_bytes == plain_text.png_bytes


def test_render_highlighted_page_validates_bounds_and_encryption(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "two_pages.pdf", ["First page text.", "Second page text."])

    with pytest.raises(ValueError, match="Page number"):
        render_highlighted_page(pdf_path, page_num=0, highlight_text="First")
    with pytest.raises(ValueError, match="Page number"):
        render_highlighted_page(pdf_path, page_num=-2, highlight_text="First")
    with pytest.raises(IndexError, match="out of range"):
        render_highlighted_page(pdf_path, page_num=3, highlight_text="First")
    with pytest.raises(ValueError, match="positive"):
        render_highlighted_page(pdf_path, page_num=1, dpi=0)
    with pytest.raises(ValueError, match="positive"):
        render_highlighted_page(pdf_path, page_num=1, max_dim=0)

    locked_pdf = tmp_path / "locked.pdf"
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 72), "Secret content")
    doc.save(
        str(locked_pdf),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user-pass",
    )
    doc.close()

    with pytest.raises(ValueError, match="password-protected"):
        render_highlighted_page(locked_pdf, page_num=1, highlight_text="Secret")
