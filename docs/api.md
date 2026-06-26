# API Reference

All public functions are importable directly from `imbeval`.

---

### `evaluation_report(y_true, y_pred_proba, cost_fp=None, cost_fn=None, n_bins=10)`

Combined production-readiness report.

**Parameters**
- `y_true` (array-like): binary ground truth labels (0/1).
- `y_pred_proba` (array-like): predicted probability of the positive class.
- `cost_fp` (float, optional): cost of one false positive. Required together with `cost_fn` to get a cost-sensitive threshold.
- `cost_fn` (float, optional): cost of one false negative.
- `n_bins` (int, default 10): bins used for calibration scoring.

**Returns** `dict`:
```python
{
  "minority_class": {...},          # see minority_class_report
  "calibration_error": 0.04,        # float, ECE
  "optimal_f1_threshold": {...},    # see optimal_threshold
  "cost_sensitive_threshold": {...} or None,
  "verdict": "..."                  # plain-English summary
}
```

---

### `minority_class_report(y_true, y_pred, classes=None, minority_label=None)`

Precision/recall/F1/support/confusion matrix focused on the minority class.

**Parameters**
- `y_true`, `y_pred` (array-like): true and predicted integer labels.
- `minority_label`: explicit label to treat as minority. If omitted, auto-detected as the class with lowest support.

**Returns** `dict` with keys: `minority_label`, `support`, `precision`, `recall`, `f1`, `confusion_matrix`.

---

### `per_class_confidence(y_true, y_pred_proba, classes=None)`

Mean predicted probability the model assigns to the *true* class, per class.

**Parameters**
- `y_true` (array-like): integer class labels.
- `y_pred_proba` (array-like, shape `(n_samples, n_classes)`): predicted probabilities.
- `classes` (list, optional): display labels for each class index.

**Returns** `dict` mapping class label → mean confidence (or `None` if no samples for that class).

---

### `calibration_score(y_true, y_pred_proba, n_bins=10)`

Expected Calibration Error (ECE). 0 = perfectly calibrated.

**Returns** `float`.

---

### `reliability_curve(y_true, y_pred_proba, n_bins=10)`

Binned data for plotting a reliability diagram.

**Returns** `dict` with keys `bin_confidence`, `bin_accuracy`, `bin_count` (each a list of length `n_bins`).

---

### `optimal_threshold(y_true, y_pred_proba, metric="f1", n_steps=200)`

Sweeps thresholds and returns the one maximizing the chosen metric.

**Returns** `dict`: `{"threshold": float, "score": float}`.

---

### `cost_sensitive_threshold(y_true, y_pred_proba, cost_fp, cost_fn, n_steps=200)`

Finds the threshold minimizing `fp * cost_fp + fn * cost_fn`.

**Returns** `dict`: `{"threshold": float, "total_cost": float, "false_positives": int, "false_negatives": int}`.

---

## Type conventions

- All `y_true` / `y_pred` for binary functions use `0`/`1` integer labels.
- All `y_pred_proba` for binary functions is the probability of the **positive (1)** class — i.e. `model.predict_proba(X)[:, 1]`.
- `per_class_confidence` is the only function expecting a full `(n_samples, n_classes)` probability matrix, for multi-class use.
