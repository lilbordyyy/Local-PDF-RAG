"""Lazy local OCR fallback for scanned/image-only PDF pages."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

ProgressCallback = Callable[[int, int, int], None]

_OCR_ENGINE: Any = None


def _get_ocr_engine() -> Any:
    """Lazily initialize RapidOCR only when a scanned page actually needs OCR."""
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def extract_text_from_result(ocr_result: Any) -> str:
    """Extract normalized text lines from RapidOCR output."""
    if not ocr_result:
        return ""
    lines: list[str] = []
    for item in ocr_result:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text = str(item[1]).strip()
            if text:
                lines.append(text)
    return " ".join(" ".join(lines).split())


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
                text = extract_text_from_result(result)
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
