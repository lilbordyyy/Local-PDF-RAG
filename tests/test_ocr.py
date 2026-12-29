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
    assert extract_text_from_result(sample) == "Simple harmonic\nmotion curve"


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


def _rect_box(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def test_extract_text_two_column_with_header_and_spacing() -> None:
    sample = [
        # Interleaved right-column boxes before left-column boxes, plus a full-width header.
        (_rect_box(55, 100, 95, 118), "Left", 0.99),
        (_rect_box(100, 100, 180, 118), "one.", 0.99),
        (_rect_box(560, 100, 680, 118), "Right one.", 0.99),
        (_rect_box(50, 20, 900, 50), "Chapter 10 Header", 0.99),
        (_rect_box(560, 140, 680, 158), "Right two.", 0.99),
        (_rect_box(55, 140, 180, 158), "Left two.", 0.99),
    ]
    result = extract_text_from_result(sample, page_width=1000.0)
    assert result == "Chapter 10 Header\nLeft one.\nLeft two.\nRight one.\nRight two."


def test_extract_text_single_column_reads_top_to_bottom() -> None:
    sample = [
        (_rect_box(100, 200, 700, 220), "Third line.", 0.99),
        (_rect_box(100, 80, 300, 100), "First", 0.99),
        (_rect_box(310, 80, 500, 100), "line.", 0.99),
        (_rect_box(100, 140, 700, 160), "Second line.", 0.99),
    ]
    result = extract_text_from_result(sample, page_width=800.0)
    assert result == "First line.\nSecond line.\nThird line."


def test_extract_text_handles_ndarray_boxes_centered_number_and_mid_header() -> None:
    import numpy as np

    sample = [
        (np.array(_rect_box(480, 20, 520, 38)), "14", 0.99),
        (np.array(_rect_box(55, 80, 350, 100)), "Top left.", 0.99),
        (np.array(_rect_box(55, 115, 350, 135)), "Top left 2.", 0.99),
        (np.array(_rect_box(560, 80, 850, 100)), "Top right.", 0.99),
        (np.array(_rect_box(560, 115, 850, 135)), "Top right 2.", 0.99),
        (np.array(_rect_box(80, 180, 920, 205)), "Section Two", 0.99),
        (np.array(_rect_box(55, 240, 350, 260)), "Bot left.", 0.99),
        (np.array(_rect_box(560, 240, 850, 260)), "Bot right.", 0.99),
    ]
    result = extract_text_from_result(sample, page_width=1000.0)
    assert result == (
        "14\nTop left.\nTop left 2.\nTop right.\nTop right 2.\n"
        "Section Two\nBot left.\nBot right."
    )


def test_extract_pages_runs_ocr_on_near_empty_page(tmp_path: Path) -> None:
    pdf_path = make_pdf(tmp_path / "watermark.pdf", ["14"])
    pages = extract_pages(
        pdf_path,
        enable_ocr=True,
        min_text_chars=20,
        ocr_fn=lambda path, nums: {1: "14 Full scanned textbook paragraph recovered."},
    )
    assert pages == [(1, "14 Full scanned textbook paragraph recovered.")]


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


def test_extract_text_table_keeps_rows_together_without_column_split() -> None:
    rows = [
        ("Subject", "Code", "Date", "Time"),
        ("Chemistry", "WCH1101", "09/10/2025", "14:00"),
        ("Mathematics", "WME0101", "13/10/2025", "14:00"),
        ("Physics", "WPH1301", "17/10/2025", "14:00"),
    ]
    sample = []
    col_xs = [(40, 200), (260, 420), (480, 660), (740, 900)]
    for row_idx, cols in enumerate(rows):
        y1 = 80 + row_idx * 40
        y2 = y1 + 20
        for (x1, x2), text in zip(col_xs, cols, strict=False):
            sample.append((_rect_box(x1, y1, x2, y2), text, 0.99))

    result = extract_text_from_result(sample, page_width=1000.0)
    assert result.splitlines() == [
        "Subject Code Date Time",
        "Chemistry WCH1101 09/10/2025 14:00",
        "Mathematics WME0101 13/10/2025 14:00",
        "Physics WPH1301 17/10/2025 14:00",
    ]


def test_two_column_prose_with_split_equation_is_not_mistaken_for_table() -> None:
    sample = [
        (_rect_box(50, 80, 140, 100), "Use", 0.99),
        (_rect_box(165, 80, 320, 100), "F = ma", 0.99),
        (_rect_box(580, 80, 860, 100), "Right para 1.", 0.99),
        (_rect_box(50, 120, 180, 140), "where", 0.99),
        (_rect_box(220, 120, 340, 140), "m = mass", 0.99),
        (_rect_box(580, 120, 860, 140), "Right para 2.", 0.99),
        (_rect_box(50, 160, 110, 180), "and", 0.99),
        (_rect_box(195, 160, 340, 180), "a = accel", 0.99),
        (_rect_box(580, 160, 860, 180), "Right para 3.", 0.99),
    ]
    result = extract_text_from_result(sample, page_width=1000.0)
    assert result.index("Right para 1.") > result.index("a = accel")


def test_tall_margin_box_does_not_collapse_normal_lines() -> None:
    sample = [
        (_rect_box(10, 50, 30, 220), "MARGIN", 0.99),
        (_rect_box(60, 60, 300, 80), "Line one.", 0.99),
        (_rect_box(60, 120, 300, 140), "Line two.", 0.99),
        (_rect_box(60, 180, 300, 200), "Line three.", 0.99),
    ]
    result = extract_text_from_result(sample, page_width=400.0)
    assert len(result.splitlines()) >= 3


def test_non_monotonic_span_line_medians_do_not_duplicate_or_drop_boxes() -> None:
    # Wide span line whose median y_center orders before the lower band without dropping columns.
    sample = [
        (_rect_box(50, 20, 950, 40), "TOP HEADER", 0.99),
        (_rect_box(50, 80, 420, 100), "Left one", 0.99),
        (_rect_box(560, 80, 920, 100), "Right one", 0.99),
        (_rect_box(50, 150, 420, 170), "Mid left", 0.99),
        (_rect_box(40, 190, 950, 210), "MID BANNER", 0.99),
        (_rect_box(560, 145, 920, 165), "Mid right", 0.99),
        (_rect_box(50, 260, 420, 280), "Bottom left", 0.99),
        (_rect_box(560, 260, 920, 280), "Bottom right", 0.99),
    ]
    result = extract_text_from_result(sample, page_width=1000.0)
    for label in (
        "TOP HEADER",
        "Left one",
        "Right one",
        "Mid left",
        "Mid right",
        "MID BANNER",
        "Bottom left",
        "Bottom right",
    ):
        assert result.count(label) == 1
