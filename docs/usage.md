# Usage Guide

## 1. The core workflow

```python
from sklearn.linear_model import LogisticRegression
from imbeval import evaluation_report

model = LogisticRegression().fit(X_train, y_train)
y_pred_proba = model.predict_proba(X_test)[:, 1]

report = evaluation_report(y_test, y_pred_proba, cost_fp=1, cost_fn=20)
print(report["verdict"])
```

`evaluation_report` is the one function most people need. It is intentionally
opinionated: it tells you in plain English whether your model has a problem,
not just a pile of numbers to interpret yourself.

## 2. Reading the minority-class report

```python
from imbeval import minority_class_report

preds = (y_pred_proba >= 0.5).astype(int)
report = minority_class_report(y_test, preds)
print(report)
# {'minority_label': 1, 'support': 48, 'precision': 0.62, 'recall': 0.41, 'f1': 0.5, ...}
```

If you already know which label is the minority/rare class, pass it explicitly:

```python
minority_class_report(y_test, preds, minority_label=1)
```

## 3. Checking calibration

A model can have great accuracy and still be miscalibrated — e.g. it says
"90% confident" but is only right 60% of the time at that confidence level.
This matters a lot if you use the probability output for downstream decisions
(e.g. ranking leads, setting alert priority).

```python
from imbeval import calibration_score, reliability_curve

ece = calibration_score(y_test, y_pred_proba)
print(f"Expected Calibration Error: {ece:.3f}")  # 0 = perfect, >0.1 = concerning

curve = reliability_curve(y_test, y_pred_proba, n_bins=10)
# Plot curve["bin_confidence"] vs curve["bin_accuracy"] for a reliability diagram
```

## 4. Picking a better threshold than 0.5

The 0.5 default threshold assumes balanced classes and equal costs. Neither
is usually true for imbalanced problems.

```python
from imbeval import optimal_threshold

result = optimal_threshold(y_test, y_pred_proba)
print(result)  # {'threshold': 0.27, 'score': 0.71}
```

## 5. Cost-sensitive thresholding (the most useful function for real decisions)

If you know roughly what a false positive and a false negative cost your
business, use this instead — it directly minimizes cost rather than an
abstract metric.

```python
from imbeval import cost_sensitive_threshold

# Example: fraud detection. A false alarm costs $1 in review time.
# A missed fraud case costs $200 on average.
result = cost_sensitive_threshold(y_test, y_pred_proba, cost_fp=1, cost_fn=200)
print(result)
# {'threshold': 0.08, 'total_cost': 1340.0, 'false_positives': 210, 'false_negatives': 6}
```

This typically pushes the threshold much lower than 0.5 when false negatives
are expensive — which is the common case in fraud, medical screening, and
safety-critical anomaly detection.

## 6. Multi-class confidence breakdown

```python
from imbeval import per_class_confidence

confidences = per_class_confidence(y_test, y_pred_proba_matrix, classes=["normal", "fraud", "abuse"])
print(confidences)
# {'normal': 0.91, 'fraud': 0.58, 'abuse': 0.44}
```

A low number for a specific class tells you the model is unsure specifically
about that class, even if overall accuracy looks fine.

## Common pitfalls this library is built to catch

- **"99% accuracy" on a 1%-positive-rate dataset** — `minority_class_report`
  exposes that this can mean the model just predicts the majority class always.
- **High AUC, useless probabilities** — `calibration_score` catches this even
  when ranking metrics look great.
- **Using 0.5 by default out of habit** — `optimal_threshold` and
  `cost_sensitive_threshold` replace that habit with a number backed by your
  actual data and actual costs.
