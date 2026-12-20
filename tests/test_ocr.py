"""Offline unit tests for per-page OCR auto-fallback."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from conftest import make_pdf

from local_pdf_rag.ingest import extract_pages, parse_page_range
from local_pdf_rag.ocr import extract_text_from_result, ocr_pdf_pages


def test_extract_text_from_result_handles_empty_and_lines() -> None:
    assert extract_text_from_result(None) == ""
    assert extract_text_from_result([]) == ""
    sample = [
        ([[0, 0], [10, 0], [10, 10], [0, 10]], "Simple   harmonic", 0.99),
        ([[0, 12], [10, 12], [10, 22], [0, 22]], "motion curve", 0.98),
    ]
    assert extract_text_from_result(sample) == "Simple harmonic motion curve"


def test_extract_pages_runs_ocr_only_for_empty_pages(tmp_path: Path) -> None:
    pdf_path = make_pdf(
        tmp_path / "mixed.pdf",
        [
            "Embedded text on page one.",
            "   ",
            "Embedded text on page three.",
        ],
    )
    called_pages: list[int] = []

    def fake_ocr(path: Path, page_numbers: list[int]) -> dict[int, str]:
        assert path == pdf_path
        called_pages.extend(page_numbers)
        return {2: "OCR recovered text on page two."}

    pages = extract_pages(pdf_path, enable_ocr=True, ocr_fn=fake_ocr)
    assert called_pages == [2]
    assert pages == [
        (1, "Embedded text on page one."),
        (2, "OCR recovered text on page two."),
        (3, "Embedded text on page three."),
    ]


def test_extract_pages_skips_ocr_when_disabled(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "blank.pdf", ["   "])
    called = False

    def fake_ocr(path: Path, page_numbers: list[int]) -> dict[int, str]:
        nonlocal called
        called = True
        return {1: "Should not run"}

    pages = extract_pages(pdf_path, enable_ocr=False, ocr_fn=fake_ocr)
    assert called is False
    assert pages == []


def test_ocr_pdf_pages_renders_and_calls_engine_mocked(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "scan.pdf", ["Page one", "Page two"])
    progress: list[tuple[int, int, int]] = []

    def fake_engine(image_array):
        assert image_array.ndim == 3
        return ([[None, "Detected textbook formula"]], 0.5)

    with patch("local_pdf_rag.ocr._get_ocr_engine", return_value=fake_engine):
        result = ocr_pdf_pages(
            pdf_path,
            [1, 2],
            scale=1.0,
            progress_cb=lambda done, total, page: progress.append((done, total, page)),
        )

    assert result == {
        1: "Detected textbook formula",
        2: "Detected textbook formula",
    }
    assert progress == [(1, 2, 1), (2, 2, 2)]


def test_parse_page_range_validation() -> None:
    assert parse_page_range("") is None
    assert parse_page_range("7") == (7, 7)
    assert parse_page_range("5-20") == (5, 20)
    with pytest.raises(ValueError):
        parse_page_range("0-5")
    with pytest.raises(ValueError):
        parse_page_range("10-3")
    with pytest.raises(ValueError):
        parse_page_range("abc")
