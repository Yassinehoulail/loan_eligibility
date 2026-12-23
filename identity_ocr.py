"""Local OCR and conservative field extraction for Moroccan CIN scans.

OCR output is only a draft. Every extracted value must be confirmed or edited
by the applicant before it is used by the reviewer workflow.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np


_OCR_ENGINE = None


class OcrError(Exception):
    """A user-facing OCR processing error."""


def _load_cv2():
    try:
        import cv2
    except ImportError as error:  # pragma: no cover
        raise OcrError("Image processing is unavailable.") from error
    return cv2


def _load_engine():
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as error:  # pragma: no cover
        raise OcrError("The OCR engine is not installed. Please confirm the fields manually.") from error
    _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def _render_pages(path: Path) -> list[np.ndarray]:
    cv2 = _load_cv2()
    if path.suffix.lower() != ".pdf":
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OcrError("The identity image could not be read.")
        return [image]

    try:
        import fitz
    except ImportError as error:  # pragma: no cover
        raise OcrError("PDF rendering is unavailable. Please confirm the fields manually.") from error

    pages = []
    try:
        with fitz.open(str(path)) as document:
            for page in document[:8]:
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), alpha=False)
                array = np.frombuffer(pixmap.samples, dtype=np.uint8)
                image = array.reshape(pixmap.height, pixmap.width, pixmap.n)
                pages.append(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    except Exception as error:
        raise OcrError("The identity PDF could not be rendered for OCR.") from error
    return pages


def _ocr_path(path: Path) -> tuple[list[str], list[float]]:
    engine = _load_engine()
    texts: list[str] = []
    confidences: list[float] = []
    for image in _render_pages(path):
        result, _elapsed = engine(image)
        for item in result or []:
            if len(item) < 3:
                continue
            text = str(item[1]).strip()
            if text:
                texts.append(text)
                confidences.append(float(item[2]))
    return texts, confidences


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("|", " ")).strip()


def _find_date(text: str) -> str:
    match = re.search(r"\b(\d{1,2}[./-]\d{1,2}[./-]\d{4})\b", text)
    return match.group(1).replace("/", ".").replace("-", ".") if match else ""


def _find_id_number(text: str) -> str:
    match = re.search(r"\b([A-Z]{1,3}\s?\d{5,10})\b", text.upper())
    return re.sub(r"\s+", "", match.group(1)) if match else ""


def _find_sex(text: str) -> str:
    match = re.search(r"\b(?:SEXE|SEX)\s*[:.]?\s*([MF])\b", text.upper())
    if match:
        return match.group(1)
    if re.search(r"\bMH\b", text.upper()):
        return "M"
    return ""


def _extract_name_lines(lines: list[str]) -> tuple[str, str]:
    excluded = {
        "ROYAUME DU MAROC",
        "ROYAUME DUMAROC",
        "CARTE NATIONALE D IDENTITE",
        "CARTE NATIONALE DIDENTITE",
        "ADRESSE",
        "VALABLE JUSQU AU",
        "FILS DE",
        "ET DE",
    }
    candidates = []
    for line in lines:
        if re.search(r"\bNE\s*LE\b", line.upper()):
            break
        if line.strip() != line.strip().upper():
            continue
        normalized = re.sub(r"[^A-ZÀ-Ÿ' -]", "", line.upper()).strip()
        if "CARTE NATIONALE" in normalized or "ROYAUME" in normalized:
            continue
        if normalized and normalized == line.upper().strip() and len(normalized) >= 3 and normalized not in excluded:
            if not any(char.isdigit() for char in line):
                candidates.append(normalized)
    return (candidates[0], candidates[1]) if len(candidates) >= 2 else (candidates[0] if candidates else "", "")


def extract_identity_fields(recto_path: Path, verso_path: Path) -> dict[str, Any]:
    """Extract editable draft fields from recto and verso scans."""
    try:
        recto_lines, recto_scores = _ocr_path(recto_path)
        verso_lines, verso_scores = _ocr_path(verso_path)
    except OcrError as error:
        return {
            "ocr_status": "OCR_UNAVAILABLE",
            "ocr_confidence": 0.0,
            "fields": {},
            "warnings": [str(error)],
        }

    lines = [_clean(line) for line in recto_lines + verso_lines if _clean(line)]
    text = "\n".join(lines)
    first_name, last_name = _extract_name_lines(recto_lines)
    address = ""
    for index, line in enumerate(verso_lines):
        address_match = re.search(r"ADRESSE\s*(.*)", line, re.IGNORECASE)
        if address_match:
            address = _clean(address_match.group(1))
            if not address and index + 1 < len(verso_lines):
                address = _clean(verso_lines[index + 1])
            break

    fields = {
        "first_name": first_name,
        "last_name": last_name,
        "birth_date": _find_date(" ".join(recto_lines)),
        "national_id_number": _find_id_number(text),
        "address": address,
        "sex": _find_sex(text),
    }
    scores = recto_scores + verso_scores
    confidence = round(sum(scores) / len(scores), 4) if scores else 0.0
    warnings = []
    if not fields["birth_date"]:
        warnings.append("birth_date_not_found")
    if not fields["national_id_number"]:
        warnings.append("national_id_number_not_found")
    if not fields["address"]:
        warnings.append("address_not_found")
    return {
        "ocr_status": "OCR_COMPLETE" if lines else "OCR_EMPTY",
        "ocr_confidence": confidence,
        "fields": fields,
        "warnings": warnings,
    }
