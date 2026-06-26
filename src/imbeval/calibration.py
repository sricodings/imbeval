"""Calibration quality checks — is the model's confidence trustworthy?"""

from __future__ import annotations

import numpy as np


def reliability_curve(y_true, y_pred_proba, n_bins: int = 10):
    """
    Bin predictions by confidence and compare to observed accuracy in
    each bin. Returns arrays suitable for plotting a reliability diagram.

    Parameters
    ----------
    y_true : array-like, binary (0/1) ground truth.
    y_pred_proba : array-like, predicted probability of the positive class.
    n_bins : int

    Returns
    -------
    dict with keys: bin_confidence, bin_accuracy, bin_count
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confidence, bin_accuracy, bin_count = [], [], []

    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_pred_proba >= lo) & (y_pred_proba < hi if i < n_bins - 1 else y_pred_proba <= hi)
        count = int(mask.sum())
        bin_count.append(count)
        if count == 0:
            bin_confidence.append(None)
            bin_accuracy.append(None)
        else:
            bin_confidence.append(float(np.mean(y_pred_proba[mask])))
            bin_accuracy.append(float(np.mean(y_true[mask])))

    return {
        "bin_confidence": bin_confidence,
        "bin_accuracy": bin_accuracy,
        "bin_count": bin_count,
    }


def calibration_score(y_true, y_pred_proba, n_bins: int = 10) -> float:
    """
    Expected Calibration Error (ECE): the weighted average gap between
    predicted confidence and observed accuracy across bins. Lower is
    better; 0 is perfect calibration.
    """
    curve = reliability_curve(y_true, y_pred_proba, n_bins=n_bins)
    total = sum(c for c in curve["bin_count"] if c)
    if total == 0:
        return 0.0

    ece = 0.0
    for conf, acc, count in zip(
        curve["bin_confidence"], curve["bin_accuracy"], curve["bin_count"]
    ):
        if count == 0:
            continue
        ece += (count / total) * abs(conf - acc)
    return float(ece)
