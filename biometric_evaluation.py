"""Offline evaluation of face matching across age-separated image pairs.

The manifest must contain authorized test images and labels. This evaluator
does not run liveness because a static image cannot prove presence; liveness
remains mandatory in the live application path.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from biometrics import (
    ARCFACE_COSINE_THRESHOLD,
    AUTO_MATCH_THRESHOLD,
    MANUAL_REVIEW_REQUIRED,
    NON_MATCH_THRESHOLD,
    NOT_VERIFIED,
    VERIFIED,
    BiometricError,
    classify_distance,
    cosine_distance,
    embedding_for_evaluation,
)


def _truthy_label(value: Any) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"same", "genuine", "match", "positive", "1", "true"}:
        return True
    if normalized in {"different", "impostor", "nonmatch", "non-match", "negative", "0", "false"}:
        return False
    raise ValueError(f"Unsupported pair label: {value!r}")


def _age_gap_value(row: dict[str, Any]) -> float | None:
    value = row.get("age_gap")
    if value not in (None, ""):
        return float(value)
    reference_age = row.get("reference_age")
    live_age = row.get("live_age")
    if reference_age in (None, "") or live_age in (None, ""):
        return None
    return abs(float(reference_age) - float(live_age))


def age_gap_group(age_gap: float | None) -> str:
    if age_gap is None:
        return "unknown"
    if age_gap < 5:
        return "0-4"
    if age_gap < 10:
        return "5-9"
    if age_gap < 15:
        return "10-14"
    return "15+"


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load CSV, JSON, or JSONL pair records relative to the manifest."""
    suffix = manifest_path.suffix.lower()
    if suffix == ".csv":
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    elif suffix in {".json", ".jsonl"}:
        text = manifest_path.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            raw_rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            loaded = json.loads(text)
            raw_rows = loaded["pairs"] if isinstance(loaded, dict) else loaded
    else:
        raise ValueError("The manifest must be CSV, JSON, or JSONL.")

    rows = []
    for index, raw in enumerate(raw_rows, start=2):
        if not raw.get("reference") or not raw.get("live") or raw.get("label") in (None, ""):
            raise ValueError(f"Manifest row {index} needs reference, live, and label.")
        rows.append(
            {
                "reference": (manifest_path.parent / str(raw["reference"])).resolve(),
                "live": (manifest_path.parent / str(raw["live"])).resolve(),
                "same_person": _truthy_label(raw["label"]),
                "age_gap": _age_gap_value(raw),
                "subject_id": raw.get("subject_id", ""),
            }
        )
    if not rows:
        raise ValueError("The manifest contains no image pairs.")
    return rows


def _metrics(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    genuine = [row for row in rows if row["same_person"]]
    impostor = [row for row in rows if not row["same_person"]]
    verified_impostors = sum(row["status"] == VERIFIED for row in impostor)
    rejected_genuine = sum(row["status"] == NOT_VERIFIED for row in genuine)
    non_auto_genuine = sum(row["status"] != VERIFIED for row in genuine)
    manual = sum(row["status"] == MANUAL_REVIEW_REQUIRED for row in rows)

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 6) if denominator else None

    return {
        "pairs": len(rows),
        "genuine_pairs": len(genuine),
        "impostor_pairs": len(impostor),
        "false_match_rate": rate(verified_impostors, len(impostor)),
        "false_non_match_rate": rate(rejected_genuine, len(genuine)),
        "genuine_not_automatically_verified_rate": rate(non_auto_genuine, len(genuine)),
        "manual_review_rate": rate(manual, len(rows)),
        "verified": sum(row["status"] == VERIFIED for row in rows),
        "manual_review_required": manual,
        "not_verified": sum(row["status"] == NOT_VERIFIED for row in rows),
    }


def evaluate_manifest(
    manifest_path: Path,
    embedding_loader: Callable[[Path], tuple[np.ndarray, dict[str, Any]]] = embedding_for_evaluation,
) -> dict[str, Any]:
    """Evaluate one fixed-threshold model and group results by age gap."""
    manifest = load_manifest(manifest_path)
    embedding_cache: dict[Path, tuple[np.ndarray, dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for pair in manifest:
        try:
            for path in (pair["reference"], pair["live"]):
                if path not in embedding_cache:
                    if not path.exists():
                        raise BiometricError(f"Image not found: {path}")
                    embedding_cache[path] = embedding_loader(path)
            distance = cosine_distance(
                embedding_cache[pair["reference"]][0],
                embedding_cache[pair["live"]][0],
            )
            status = classify_distance(distance)
            quality = {
                "reference": embedding_cache[pair["reference"]][1],
                "live": embedding_cache[pair["live"]][1],
            }
            error = None
        except Exception as exception:
            distance = None
            status = MANUAL_REVIEW_REQUIRED
            quality = None
            error = str(exception)

        rows.append(
            {
                "reference": str(pair["reference"]),
                "live": str(pair["live"]),
                "subject_id": pair["subject_id"],
                "same_person": pair["same_person"],
                "age_gap": pair["age_gap"],
                "age_gap_group": age_gap_group(pair["age_gap"]),
                "distance": round(distance, 6) if distance is not None else None,
                "status": status,
                "quality": quality,
                "error": error,
            }
        )

    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["age_gap_group"], []).append(row)

    return {
        "configuration": {
            "model": "ArcFace",
            "distance_metric": "cosine",
            "calibrated_threshold": ARCFACE_COSINE_THRESHOLD,
            "auto_match_threshold": AUTO_MATCH_THRESHOLD,
            "non_match_threshold": NON_MATCH_THRESHOLD,
            "age_aware_threshold": False,
            "liveness_evaluated": False,
        },
        "overall": _metrics(rows),
        "by_age_gap": {group: _metrics(group_rows) for group, group_rows in sorted(groups.items())},
        "pairs": rows,
    }
