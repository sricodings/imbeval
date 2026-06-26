"""
imbeval — Honest evaluation for imbalanced classification models.

Most metric libraries hand you numbers; they don't tell you whether your
model is actually safe to ship on imbalanced data (fraud, medical, anomaly
detection, churn, etc). imbeval combines per-class confidence, calibration
quality, and cost-sensitive thresholding into one report so you can answer
the real question: "is this model usable in production?"
"""

from .report import evaluation_report
from .calibration import calibration_score, reliability_curve
from .threshold import optimal_threshold, cost_sensitive_threshold
from .metrics import per_class_confidence, minority_class_report

__version__ = "0.1.0"

__all__ = [
    "evaluation_report",
    "calibration_score",
    "reliability_curve",
    "optimal_threshold",
    "cost_sensitive_threshold",
    "per_class_confidence",
    "minority_class_report",
    "__version__",
]
