"""Lazy local OCR fallback for scanned/image-only PDF pages."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

ProgressCallback = Callable[[int, int, int], None]

_OCR_ENGINE: Any = None
_OCR_LOCK = threading.Lock()


@dataclass(frozen=True)
class _OcrBox:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    text: str

    @property
    def x_center(self) -> float:
        return (self.x_min + self.x_max) / 2.0

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(1.0, self.y_max - self.y_min)


def _get_ocr_engine() -> Any:
    """Lazily initialize RapidOCR in a thread-safe way only when needed."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        with _OCR_LOCK:
            if _OCR_ENGINE is None:
                from rapidocr_onnxruntime import RapidOCR

                _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _parse_box(raw_box: Any, text: str) -> _OcrBox | None:
    """Parse a 4-point RapidOCR bounding box (list, tuple, or ndarray)."""
    if raw_box is None:
        return None
    try:
        arr = np.asarray(raw_box, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4, 2) or not np.all(np.isfinite(arr)):
        return None
    xs = arr[:, 0]
    ys = arr[:, 1]
    return _OcrBox(
        x_min=float(xs.min()),
        x_max=float(xs.max()),
        y_min=float(ys.min()),
        y_max=float(ys.max()),
        text=text,
    )


def _vertical_overlap_ratio(a: _OcrBox, b: _OcrBox) -> float:
    max_h = max(a.height, b.height)
    min_h = min(a.height, b.height)
    if max_h > 2.0 * min_h:
        return 0.0
    overlap = min(a.y_max, b.y_max) - max(a.y_min, b.y_min)
    if overlap <= 0.0:
        return 0.0
    return overlap / max_h


def _group_boxes_into_lines(boxes: list[_OcrBox]) -> list[list[_OcrBox]]:
    """Group boxes into horizontal reading lines using fixed line anchors."""
    if not boxes:
        return []
    line_tol = max(4.0, 0.6 * float(median(b.height for b in boxes)))
    ordered = sorted(boxes, key=lambda b: (b.y_center, b.x_min))

    lines: list[list[_OcrBox]] = []
    anchors: list[_OcrBox] = []
    for box in ordered:
        if lines and (
            abs(box.y_center - anchors[-1].y_center) <= line_tol
            or _vertical_overlap_ratio(box, anchors[-1]) > 0.3
        ):
            lines[-1].append(box)
        else:
            lines.append([box])
            anchors.append(box)

    for line in lines:
        line.sort(key=lambda b: b.x_min)
    return lines


def _looks_like_table(boxes: list[_OcrBox], width: float) -> bool:
    """Return True when OCR boxes align into >= 3 repeated column x-clusters."""
    if len(boxes) < 9 or width <= 0.0:
        return False
    lines = _group_boxes_into_lines(boxes)
    multi_box_lines = [line for line in lines if len(line) >= 2]
    if not multi_box_lines:
        return False

    min_gap = 0.015 * width
    table_lines: list[list[_OcrBox]] = []
    for line in multi_box_lines:
        if len(line) < 3:
            continue
        gaps = sum(
            1
            for prev_box, next_box in zip(line, line[1:], strict=False)
            if next_box.x_min - prev_box.x_max >= min_gap
        )
        if gaps >= 2:
            table_lines.append(line)

    if len(table_lines) < 3 or (len(table_lines) / len(multi_box_lines)) < 0.3:
        return False

    # Cluster box x_min positions across table-like rows to reject 2-column prose
    # pages that occasionally have a split formula box.
    cluster_tol = 0.03 * width
    clusters: list[tuple[float, int]] = []
    x_starts = sorted(box.x_min for line in table_lines for box in line)
    for x_val in x_starts:
        if clusters and abs(x_val - clusters[-1][0]) <= cluster_tol:
            mean, count = clusters[-1]
            clusters[-1] = ((mean * count + x_val) / (count + 1), count + 1)
        else:
            clusters.append((x_val, 1))

    aligned_columns = [c for c in clusters if c[1] >= 3]
    return len(aligned_columns) >= 3


def _order_region_text(boxes: list[_OcrBox]) -> str:
    """Group boxes into reading lines using fixed line anchors, preserving newlines."""
    lines = _group_boxes_into_lines(boxes)
    line_strings: list[str] = []
    for line in lines:
        joined = " ".join(" ".join(b.text.split()) for b in line if b.text.strip())
        if joined:
            line_strings.append(joined)
    return "\n".join(line_strings)


def _find_vertical_gutter(
    narrow_boxes: list[_OcrBox],
    origin: float,
    width: float,
) -> float | None:
    """Return the x-coordinate of a vertical gutter separating two columns, if any.

    Allows a small number of centered boxes (e.g., page numbers or short titles)
    to cross the gutter without disabling 2-column detection.
    """
    if len(narrow_boxes) < 4 or width <= 0.0:
        return None

    band_low = origin + 0.35 * width
    band_high = origin + 0.65 * width
    center = origin + 0.50 * width
    max_crossings = max(1, len(narrow_boxes) // 10)

    # Sample candidate gutter positions across the middle band plus exact midpoint gaps.
    candidates: set[float] = {
        band_low + (band_high - band_low) * (i / 40.0) for i in range(41)
    }
    intervals = sorted((b.x_min, b.x_max) for b in narrow_boxes)
    for (_, prev_end), (next_start, _) in zip(intervals, intervals[1:], strict=False):
        if next_start - prev_end >= 0.03 * width:
            mid = (prev_end + next_start) / 2.0
            if band_low <= mid <= band_high:
                candidates.add(mid)

    best: tuple[int, float, float, float] | None = None
    for gutter_x in sorted(candidates):
        crossings = [b for b in narrow_boxes if b.x_min < gutter_x < b.x_max]
        if len(crossings) > max_crossings:
            continue
        non_crossing = [b for b in narrow_boxes if not (b.x_min < gutter_x < b.x_max)]
        left_boxes = [b for b in non_crossing if b.x_center < gutter_x]
        right_boxes = [b for b in non_crossing if b.x_center >= gutter_x]
        if len(left_boxes) < 2 or len(right_boxes) < 2:
            continue

        left_edge = max(b.x_max for b in left_boxes)
        right_edge = min(b.x_min for b in right_boxes)
        gap_width = right_edge - left_edge
        if gap_width < 0.03 * width:
            continue

        # Prefer fewer crossings, then wider gap, then closer to page center.
        score = (-len(crossings), gap_width, -abs(gutter_x - center), gutter_x)
        if best is None or score > best:
            best = score

    return best[3] if best is not None else None


def extract_text_from_result(
    ocr_result: Any,
    page_width: float | None = None,
) -> str:
    """Extract normalized reading-order text from RapidOCR output.

    When valid 4-point bounding boxes are present and a vertical gutter separates
    two columns, full-width/centered boxes split the page into vertical bands so
    headers, mid-page section titles, and footers stay in reading order around
    their left/right column paragraphs.
    """
    if not ocr_result:
        return ""

    raw_texts: list[str] = []
    boxes: list[_OcrBox] = []
    has_invalid_box = False

    for item in ocr_result:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        text = str(item[1]).strip()
        if not text:
            continue
        raw_texts.append(text)
        parsed = _parse_box(item[0], text)
        if parsed is None:
            has_invalid_box = True
        else:
            boxes.append(parsed)

    if not raw_texts:
        return ""
    if has_invalid_box or len(boxes) != len(raw_texts):
        return " ".join(" ".join(raw_texts).split())

    page_x_min = min(b.x_min for b in boxes)
    if page_width is not None and page_width > 0 and math.isfinite(page_width):
        origin = 0.0
        width = float(page_width)
    else:
        origin = page_x_min
        width = max(b.x_max for b in boxes) - page_x_min

    if width <= 0.0:
        return _order_region_text(boxes)

    # Multi-column timetables/certificates should keep aligned rows together instead
    # of splitting left and right halves across a vertical gutter.
    if _looks_like_table(boxes, width=width):
        return _order_region_text(boxes)

    narrow_boxes = [b for b in boxes if b.width <= 0.52 * width]
    wide_boxes = [b for b in boxes if b.width > 0.52 * width]
    gutter_x = _find_vertical_gutter(narrow_boxes, origin=origin, width=width)

    if gutter_x is None:
        return _order_region_text(boxes)

    # Prefer centered page elements (e.g., page numbers like "14") only in top/bottom margins.
    page_y_min = min(b.y_min for b in boxes)
    page_y_max = max(b.y_max for b in boxes)
    page_height = max(1.0, page_y_max - page_y_min)
    top_margin_y = page_y_min + 0.12 * page_height
    bottom_margin_y = page_y_max - 0.12 * page_height

    mid_page = origin + 0.50 * width
    spanning: list[_OcrBox] = []
    col_boxes: list[_OcrBox] = []
    for box in narrow_boxes:
        crosses_gutter = box.x_min < gutter_x < box.x_max
        in_margin = box.y_center <= top_margin_y or box.y_center >= bottom_margin_y
        is_centered_header_or_footer = (
            in_margin
            and box.x_min < mid_page < box.x_max
            and box.width <= 0.25 * width
        )
        if crosses_gutter or is_centered_header_or_footer:
            spanning.append(box)
        else:
            col_boxes.append(box)

    span_lines = _group_boxes_into_lines(wide_boxes + spanning)
    span_lines.sort(key=lambda line: median(b.y_center for b in line))
    sections: list[str] = []
    prev_y = -math.inf
    for span_line in span_lines:
        span_y = median(b.y_center for b in span_line)
        band = [b for b in col_boxes if prev_y <= b.y_center < span_y]
        if band:
            left = [b for b in band if b.x_center < gutter_x]
            right = [b for b in band if b.x_center >= gutter_x]
            sections.append(_order_region_text(left))
            sections.append(_order_region_text(right))
        sections.append(_order_region_text(span_line))
        prev_y = span_y

    tail = [b for b in col_boxes if b.y_center >= prev_y]
    if tail:
        left = [b for b in tail if b.x_center < gutter_x]
        right = [b for b in tail if b.x_center >= gutter_x]
        sections.append(_order_region_text(left))
        sections.append(_order_region_text(right))

    return "\n".join(part for part in sections if part)


def ocr_pdf_pages(
    pdf_path: Path,
    page_numbers: list[int],
    scale: float = 1.5,
    progress_cb: ProgressCallback | None = None,
    max_dim: int = 2200,
) -> dict[int, str]:
    """Render and OCR only the requested 1-indexed PDF pages using PyMuPDF."""
    targets = sorted(set(page_numbers))
    if not targets:
        return {}

    import pymupdf

    engine = _get_ocr_engine()
    extracted: dict[int, str] = {}
    doc = pymupdf.open(str(pdf_path))
    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ValueError(f"PDF is password-protected: {pdf_path.name}")
        total_pages = len(doc)
        valid_targets = [p for p in targets if 1 <= p <= total_pages]
        total = len(valid_targets)
        for idx, page_num in enumerate(valid_targets, start=1):
            page = doc[page_num - 1]
            longest = max(page.rect.width, page.rect.height, 1.0)
            eff_scale = min(scale, max_dim / longest)
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(eff_scale, eff_scale), alpha=False)
            image_array = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                pixmap.height,
                pixmap.width,
                3,
            )
            result, _ = engine(image_array)
            page_width = float(pixmap.width) if pixmap.width > 0 else None
            text = extract_text_from_result(result, page_width=page_width)
            if text:
                extracted[page_num] = text
            if progress_cb is not None:
                progress_cb(idx, total, page_num)
    finally:
        doc.close()

    return extracted
