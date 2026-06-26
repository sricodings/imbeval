"""Per-class confidence and minority-class focused metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def per_class_confidence(y_true, y_pred_proba, classes=None):
    """
    Compute the mean predicted-probability "confidence" the model assigns
    to the correct class, broken down per class.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True integer class labels (0..n_classes-1).
    y_pred_proba : array-like of shape (n_samples, n_classes)
        Predicted probabilities from `model.predict_proba`.
    classes : list, optional
        Labels for each class index, for display purposes.

    Returns
    -------
    dict
        Mapping of class label -> mean confidence on correctly-attributed
        probability mass for samples truly belonging to that class.
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    n_classes = y_pred_proba.shape[1]
    if classes is None:
        classes = list(range(n_classes))

    result = {}
    for idx, label in enumerate(classes):
        mask = y_true == idx
        if mask.sum() == 0:
            result[label] = None
            continue
        result[label] = float(np.mean(y_pred_proba[mask, idx]))
    return result


def minority_class_report(y_true, y_pred, classes=None, minority_label=None):
    """
    Precision/recall/F1 with explicit emphasis on the minority class.

    If `minority_label` is not given, the class with the lowest support
    in `y_true` is auto-detected.

    Returns
    -------
    dict with keys: minority_label, support, precision, recall, f1,
    confusion_matrix
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    labels, counts = np.unique(y_true, return_counts=True)
    if minority_label is None:
        minority_label = labels[np.argmin(counts)]

    precision = precision_score(
        y_true, y_pred, labels=[minority_label], average="macro", zero_division=0
    )
    recall = recall_score(
        y_true, y_pred, labels=[minority_label], average="macro", zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, labels=[minority_label], average="macro", zero_division=0
    )
    support = int(np.sum(y_true == minority_label))

    return {
        "minority_label": minority_label,
        "support": support,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
