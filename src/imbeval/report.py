"""The single entry point: one honest report on production-readiness."""

from __future__ import annotations

import numpy as np

from .calibration import calibration_score
from .threshold import optimal_threshold, cost_sensitive_threshold
from .metrics import minority_class_report


def evaluation_report(
    y_true,
    y_pred_proba,
    cost_fp: float = None,
    cost_fn: float = None,
    n_bins: int = 10,
):
    """
    Produce one combined evaluation report for a binary classifier on
    imbalanced data: minority-class performance, calibration quality,
    a tuned decision threshold, and (optionally) a cost-aware threshold.

    Parameters
    ----------
    y_true : array-like, binary ground truth labels (0/1).
    y_pred_proba : array-like, predicted probability of the positive (1) class.
    cost_fp : float, optional. Business cost of one false positive.
    cost_fn : float, optional. Business cost of one false negative.
        If both cost_fp and cost_fn are given, a cost-sensitive threshold
        is included in the report.
    n_bins : int, bins used for calibration scoring.

    Returns
    -------
    dict
        {
          "minority_class": {...},
          "calibration_error": float,
          "default_threshold_0.5": {...},
          "optimal_f1_threshold": {...},
          "cost_sensitive_threshold": {...} or None,
          "verdict": str
        }
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    preds_at_half = (y_pred_proba >= 0.5).astype(int)

    minority = minority_class_report(y_true, preds_at_half)
    ece = calibration_score(y_true, y_pred_proba, n_bins=n_bins)
    f1_opt = optimal_threshold(y_true, y_pred_proba)

    cost_result = None
    if cost_fp is not None and cost_fn is not None:
        cost_result = cost_sensitive_threshold(y_true, y_pred_proba, cost_fp, cost_fn)

    verdict = _build_verdict(minority, ece, f1_opt)

    return {
        "minority_class": minority,
        "calibration_error": ece,
        "optimal_f1_threshold": f1_opt,
        "cost_sensitive_threshold": cost_result,
        "verdict": verdict,
    }


def _build_verdict(minority: dict, ece: float, f1_opt: dict) -> str:
    flags = []
    if minority["recall"] < 0.5:
        flags.append("minority-class recall is below 50% at the default 0.5 threshold")
    if ece > 0.1:
        flags.append(f"calibration error is high (ECE={ece:.3f}); confidence scores are not trustworthy")
    if f1_opt["score"] - minority["f1"] > 0.15:
        flags.append("default 0.5 threshold is far from optimal; consider using optimal_f1_threshold")

    if not flags:
        return "Looks production-ready on the dimensions checked. Validate further on a held-out set."
    return "Not yet production-ready: " + "; ".join(flags) + "."
