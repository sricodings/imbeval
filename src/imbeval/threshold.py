"""Decision threshold tuning for imbalanced problems."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def optimal_threshold(y_true, y_pred_proba, metric: str = "f1", n_steps: int = 200):
    """
    Sweep decision thresholds and return the one that maximizes the
    chosen metric. Default metric is 0.5-agnostic F1, which is usually
    a far better default than 0.5 on imbalanced data.

    Parameters
    ----------
    y_true : array-like, binary ground truth.
    y_pred_proba : array-like, predicted probability of positive class.
    metric : {"f1"} currently supported.
    n_steps : int, number of thresholds to test between 0 and 1.

    Returns
    -------
    dict with keys: threshold, score
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    thresholds = np.linspace(0.01, 0.99, n_steps)
    best_threshold, best_score = 0.5, -1.0

    for t in thresholds:
        preds = (y_pred_proba >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true, preds, zero_division=0)
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        if score > best_score:
            best_score, best_threshold = score, t

    return {"threshold": float(best_threshold), "score": float(best_score)}


def cost_sensitive_threshold(y_true, y_pred_proba, cost_fp: float, cost_fn: float, n_steps: int = 200):
    """
    Find the decision threshold that minimizes total business cost,
    given the real-world cost of a false positive vs a false negative.

    This is usually what people actually want on imbalanced data
    (e.g. fraud: missing fraud is far costlier than a false alarm).

    Parameters
    ----------
    y_true : array-like, binary ground truth.
    y_pred_proba : array-like, predicted probability of positive class.
    cost_fp : float, cost incurred per false positive.
    cost_fn : float, cost incurred per false negative.
    n_steps : int

    Returns
    -------
    dict with keys: threshold, total_cost, false_positives, false_negatives
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    thresholds = np.linspace(0.01, 0.99, n_steps)
    best = {"threshold": 0.5, "total_cost": float("inf"), "false_positives": 0, "false_negatives": 0}

    for t in thresholds:
        preds = (y_pred_proba >= t).astype(int)
        fp = int(np.sum((preds == 1) & (y_true == 0)))
        fn = int(np.sum((preds == 0) & (y_true == 1)))
        total_cost = fp * cost_fp + fn * cost_fn
        if total_cost < best["total_cost"]:
            best = {
                "threshold": float(t),
                "total_cost": float(total_cost),
                "false_positives": fp,
                "false_negatives": fn,
            }

    return best
