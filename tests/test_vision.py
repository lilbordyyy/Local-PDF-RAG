"""Offline unit tests for local PDF page rendering and Vision heuristics."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from conftest import FakeEmbedder, make_pdf

from local_pdf_rag.ingest import Chunk
from local_pdf_rag.store import SearchResult, VectorStore
from local_pdf_rag.vision import (
    collect_page_images,
    render_page_png_bytes,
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
