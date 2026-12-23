import numpy as np

from biometric_evaluation import evaluate_manifest
from biometrics import (
    MANUAL_REVIEW_REQUIRED,
    NOT_VERIFIED,
    VERIFIED,
    classify_distance,
    _landmark_liveness_metrics,
)


def test_distance_classification_has_fixed_review_band():
    assert classify_distance(0.67) == VERIFIED
    assert classify_distance(0.70) == MANUAL_REVIEW_REQUIRED
    assert classify_distance(0.74) == NOT_VERIFIED
    assert classify_distance(float("nan")) == MANUAL_REVIEW_REQUIRED


def test_landmark_liveness_requires_temporal_head_movement():
    result = _landmark_liveness_metrics([-0.08, -0.04, 0.01, 0.06, 0.02, -0.02])

    assert result["passed"] is True
    assert result["frames"] == 6
    assert result["head_movement"] >= 0.08


def test_age_gap_evaluation_reports_rates_without_age_specific_thresholds(tmp_path):
    for name in ("a_old.jpg", "a_live.jpg", "b_ref.jpg", "b_live.jpg"):
        (tmp_path / name).write_bytes(b"test")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(
        "reference,live,label,age_gap,subject_id\n"
        "a_old.jpg,a_live.jpg,same,12,A\n"
        "a_old.jpg,b_live.jpg,different,12,B\n",
        encoding="utf-8",
    )

    def fake_loader(path):
        vector = np.array([1.0, 0.0]) if path.name.startswith("a_") else np.array([-1.0, 0.0])
        return vector, {"ok": True}

    result = evaluate_manifest(manifest, embedding_loader=fake_loader)

    assert result["configuration"]["age_aware_threshold"] is False
    assert result["overall"]["false_match_rate"] == 0.0
    assert result["overall"]["false_non_match_rate"] == 0.0
    assert result["by_age_gap"]["10-14"]["pairs"] == 2
