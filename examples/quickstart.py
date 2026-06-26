"""
Quickstart example for imbeval.

Run with: python examples/quickstart.py
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification

from imbeval import evaluation_report

# Simulate a realistic imbalanced dataset (5% positive class — e.g. fraud)
X, y = make_classification(
    n_samples=5000,
    n_features=20,
    weights=[0.95, 0.05],
    flip_y=0.02,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

model = LogisticRegression(max_iter=1000).fit(X_train, y_train)
y_pred_proba = model.predict_proba(X_test)[:, 1]

report = evaluation_report(
    y_test,
    y_pred_proba,
    cost_fp=1,      # cost of a false alarm
    cost_fn=25,     # cost of a missed positive case
)

print("=" * 60)
print("VERDICT:", report["verdict"])
print("=" * 60)
print("Minority class report:", report["minority_class"])
print("Calibration error (ECE):", round(report["calibration_error"], 4))
print("Optimal F1 threshold:", report["optimal_f1_threshold"])
print("Cost-sensitive threshold:", report["cost_sensitive_threshold"])
