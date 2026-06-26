# Changelog

All notable changes to this project are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/), versioning follows [SemVer](https://semver.org/).

## [0.1.0] - 2026-06-26

### Added
- `evaluation_report`: combined production-readiness report with plain-English verdict.
- `minority_class_report`: precision/recall/F1/confusion matrix focused on the minority class.
- `per_class_confidence`: mean predicted confidence per true class.
- `calibration_score` / `reliability_curve`: Expected Calibration Error and reliability diagram data.
- `optimal_threshold`: F1-maximizing decision threshold sweep.
- `cost_sensitive_threshold`: business-cost-minimizing decision threshold sweep.
- Initial test suite (8 tests, all passing).
- Full docs: README, usage guide, API reference, publishing guide.

### Roadmap (not yet implemented)
- Multi-class cost-sensitive thresholding (currently binary only).
- Built-in matplotlib plotting helper for `reliability_curve`.
- Bootstrap confidence intervals on all reported metrics.
