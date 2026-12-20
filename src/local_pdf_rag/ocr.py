"""Lazy local OCR fallback for scanned/image-only PDF pages."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

ProgressCallback = Callable[[int, int, int], None]

_OCR_ENGINE: Any = None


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
    """Lazily initialize RapidOCR only when a scanned page actually needs OCR."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _parse_box(raw_box: Any, text: str) -> _OcrBox | None:
    """Parse a 4-point RapidOCR bounding box into axis-aligned coordinates."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for pt in raw_box:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return None
        try:
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
        except (TypeError, ValueError):
            return None
    return _OcrBox(
        x_min=min(xs),
        x_max=max(xs),
        y_min=min(ys),
        y_max=max(ys),
        text=text,
    )


def _order_region_text(boxes: list[_OcrBox]) -> str:
    """Group boxes into reading lines, sort left-to-right, and join with spaces."""
    if not boxes:
        return ""
    line_tol = max(4.0, 0.6 * float(median(b.height for b in boxes)))
    ordered = sorted(boxes, key=lambda b: (b.y_center, b.x_min))

    lines: list[list[_OcrBox]] = []
    line_means: list[float] = []
    for box in ordered:
        if lines and abs(box.y_center - line_means[-1]) <= line_tol:
            lines[-1].append(box)
            line_means[-1] = sum(b.y_center for b in lines[-1]) / len(lines[-1])
        else:
            lines.append([box])
            line_means.append(box.y_center)

    line_strings: list[str] = []
    for line in lines:
        line.sort(key=lambda b: b.x_min)
        joined = " ".join(b.text for b in line if b.text)
        if joined:
            line_strings.append(joined)
    return " ".join(" ".join(line_strings).split())


def _find_vertical_gutter(
    narrow_boxes: list[_OcrBox],
    origin: float,
    width: float,
) -> float | None:
    """Return the x-coordinate of a clear vertical gutter between two columns, if any."""
    if len(narrow_boxes) < 4 or width <= 0.0:
        return None

    band_low = origin + 0.35 * width
    band_high = origin + 0.65 * width
    center = origin + 0.50 * width
    min_gap = 0.03 * width

    intervals = sorted((b.x_min, b.x_max) for b in narrow_boxes)
    merged: list[tuple[float, float]] = []
    for start, end in intervals:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))

    best: tuple[float, float, float] | None = None
    for (_, prev_end), (next_start, _) in zip(merged, merged[1:], strict=False):
        gap_width = next_start - prev_end
        if gap_width < min_gap:
            continue
        gutter_x = (prev_end + next_start) / 2.0
        if not (band_low <= gutter_x <= band_high):
            continue
        if any(b.x_min < gutter_x < b.x_max for b in narrow_boxes):
            continue
        left_count = sum(1 for b in narrow_boxes if b.x_center < gutter_x)
        right_count = sum(1 for b in narrow_boxes if b.x_center >= gutter_x)
        if left_count < 2 or right_count < 2:
            continue
        candidate = (gap_width, -abs(gutter_x - center), gutter_x)
        if best is None or candidate > best:
            best = candidate

    return best[2] if best is not None else None


def extract_text_from_result(
    ocr_result: Any,
    page_width: float | None = None,
) -> str:
    """Extract normalized reading-order text from RapidOCR output.

    When valid 4-point bounding boxes are present and a clear vertical gutter
    separates two columns, text is ordered as top full-width headers, left
    column top-to-bottom, right column top-to-bottom, then remaining wide boxes.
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
    if page_width is not None and page_width > 0:
        origin = 0.0
        width = float(page_width)
    else:
        origin = page_x_min
        width = max(b.x_max for b in boxes) - page_x_min

    if width <= 0.0:
        return _order_region_text(boxes)

    narrow_boxes = [b for b in boxes if b.width <= 0.52 * width]
    wide_boxes = [b for b in boxes if b.width > 0.52 * width]
    gutter_x = _find_vertical_gutter(narrow_boxes, origin=origin, width=width)

    if gutter_x is None:
        return _order_region_text(boxes)

    left_col = [b for b in narrow_boxes if b.x_center < gutter_x]
    right_col = [b for b in narrow_boxes if b.x_center >= gutter_x]
    min_col_y = min(b.y_center for b in narrow_boxes)

    top_headers = [b for b in wide_boxes if b.y_center < min_col_y]
    bottom_or_mid_wide = [b for b in wide_boxes if b.y_center >= min_col_y]

    sections = [
        _order_region_text(top_headers),
        _order_region_text(left_col),
        _order_region_text(right_col),
        _order_region_text(bottom_or_mid_wide),
    ]
    return " ".join(part for part in sections if part)


def ocr_pdf_pages(
    pdf_path: Path,
    page_numbers: list[int],
    scale: float = 1.5,
    progress_cb: ProgressCallback | None = None,
) -> dict[int, str]:
    """Render and OCR only the requested 1-indexed PDF pages."""
    targets = sorted(set(page_numbers))
    if not targets:
        return {}

    import pypdfium2 as pdfium

    engine = _get_ocr_engine()
    extracted: dict[int, str] = {}
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total_pages = len(doc)
        valid_targets = [p for p in targets if 1 <= p <= total_pages]
        total = len(valid_targets)
        for idx, page_num in enumerate(valid_targets, start=1):
            page = doc[page_num - 1]
            bitmap = page.render(scale=scale)
            try:
                pil_image = bitmap.to_pil()
                image_array = np.asarray(pil_image)
                result, _ = engine(image_array)
                page_width = float(image_array.shape[1]) if image_array.ndim >= 2 else None
                text = extract_text_from_result(result, page_width=page_width)
                if text:
                    extracted[page_num] = text
            finally:
                bitmap.close()
                page.close()
            if progress_cb is not None:
                progress_cb(idx, total, page_num)
    finally:
        doc.close()

    return extracted
