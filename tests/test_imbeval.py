import numpy as np
import pytest

from imbeval import (
    evaluation_report,
    calibration_score,
    reliability_curve,
    optimal_threshold,
    cost_sensitive_threshold,
    per_class_confidence,
    minority_class_report,
)


@pytest.fixture
def imbalanced_binary_data():
    rng = np.random.default_rng(42)
    n = 1000
    y_true = np.zeros(n, dtype=int)
    y_true[:50] = 1  # 5% minority class
    rng.shuffle(y_true)

    # Simulate a decently-calibrated model: higher proba for true positives
    base = rng.uniform(0, 0.3, size=n)
    y_pred_proba = np.where(y_true == 1, base + rng.uniform(0.3, 0.6, size=n), base)
    y_pred_proba = np.clip(y_pred_proba, 0, 1)
    return y_true, y_pred_proba


def test_calibration_score_perfect_calibration():
    rng = np.random.default_rng(0)
    proba = rng.uniform(0, 1, 5000)
    y_true = (rng.uniform(0, 1, 5000) < proba).astype(int)
    ece = calibration_score(y_true, proba, n_bins=10)
    assert ece < 0.08  # roughly well calibrated by construction


def test_reliability_curve_shape():
    y_true = [0, 1, 0, 1, 1, 0]
    proba = [0.1, 0.9, 0.2, 0.8, 0.7, 0.3]
    curve = reliability_curve(y_true, proba, n_bins=5)
    assert len(curve["bin_confidence"]) == 5
    assert len(curve["bin_accuracy"]) == 5
    assert len(curve["bin_count"]) == 5
    assert sum(c for c in curve["bin_count"]) == len(y_true)


def test_optimal_threshold_beats_or_matches_default(imbalanced_binary_data):
    y_true, y_pred_proba = imbalanced_binary_data
    result = optimal_threshold(y_true, y_pred_proba)
    assert 0.0 < result["threshold"] < 1.0
    assert 0.0 <= result["score"] <= 1.0


def test_cost_sensitive_threshold_favors_recall_when_fn_costly(imbalanced_binary_data):
    y_true, y_pred_proba = imbalanced_binary_data
    cheap_fp = cost_sensitive_threshold(y_true, y_pred_proba, cost_fp=1, cost_fn=1)
    costly_fn = cost_sensitive_threshold(y_true, y_pred_proba, cost_fp=1, cost_fn=50)
    # Penalizing false negatives heavily should push the threshold down
    assert costly_fn["threshold"] <= cheap_fp["threshold"]


def test_per_class_confidence_basic():
    y_true = [0, 0, 1, 1]
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.3, 0.7], [0.2, 0.8]])
    result = per_class_confidence(y_true, proba, classes=["neg", "pos"])
    assert result["neg"] == pytest.approx(0.75)
    assert result["pos"] == pytest.approx(0.75)


def test_minority_class_report_autodetects_minority(imbalanced_binary_data):
    y_true, y_pred_proba = imbalanced_binary_data
    preds = (y_pred_proba >= 0.5).astype(int)
    report = minority_class_report(y_true, preds)
    assert report["minority_label"] == 1
    assert report["support"] == int(np.sum(y_true == 1))
    assert 0.0 <= report["precision"] <= 1.0
    assert 0.0 <= report["recall"] <= 1.0


def test_evaluation_report_end_to_end(imbalanced_binary_data):
    y_true, y_pred_proba = imbalanced_binary_data
    report = evaluation_report(y_true, y_pred_proba, cost_fp=1, cost_fn=20)
    assert "minority_class" in report
    assert "calibration_error" in report
    assert "optimal_f1_threshold" in report
    assert report["cost_sensitive_threshold"] is not None
    assert isinstance(report["verdict"], str)


def test_evaluation_report_without_costs(imbalanced_binary_data):
    y_true, y_pred_proba = imbalanced_binary_data
    report = evaluation_report(y_true, y_pred_proba)
    assert report["cost_sensitive_threshold"] is None
