# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this project is

**Organon** is an enterprise-grade AutoML library for Python. It covers automated feature engineering, data quality monitoring, and multiple ML task types (tabular, text, image). This directory is an installed site-packages distribution — source tests and build tooling are not present here.

## Top-level modules

| Module | Purpose |
|--------|---------|
| `organon.fl` | Foundational Library — DataFrames, math, logging, serialization, I/O |
| `organon.afe` | Automated Feature Extraction — temporal feature engineering for transactional/time-series data |
| `organon.idq` | Integrated Data Quality — statistical drift detection, PSI, distribution comparison |
| `organon.ml` | Machine Learning — tabular modelling, feature selection/reduction, text classification, object detection/classification |
| `organon.common` | Shared dev-mode helpers |

## High-level architecture

### Service layer pattern
Every major module exposes a high-level service class that hides orchestration complexity. These are the intended entry points:

```python
from organon.afe.services.afe_executor import AFE
from organon.idq.services.idq_executor import IDQ
from organon.ml.text_classification.services.text_classifier import TextClassifier
from organon.ml.object_detection.services.object_detector import ObjectDetector
from organon.ml.object_detection.services.object_detection_trainer import ObjectDetectionTrainer
from organon.ml.object_classification.services.object_classifier import ObjectClassifier
```

### Settings-driven configuration
Operations are configured through immutable settings objects rather than method kwargs. Settings are validated before execution and enable reproducible pipelines (e.g., `AfeModellingSettings`, `TextClassificationSettings`).

### IDataFrame abstraction (`organon.fl.core`)
A unified DataFrame interface wraps pandas, Dask, numpy 2D arrays, and dict-based frames. All domain logic operates against `IDataFrame` rather than concrete types — this is the main extensibility seam for distributed or custom backends.

### BaseModeller (`organon.ml.modelling`)
Abstract base for all tabular estimators. Sklearn-compatible (`fit`, `predict`, `score`, `get_params`/`set_params`) and enforces a consistent interface across Logistic Regression, Random Forest, XGBoost, LightGBM, GAM, MLP, and ensemble methods. All classifiers and regressors extend this; do not bypass it.

### Internal folder conventions
Each sub-module follows a consistent layout:
- `domain/` — core algorithms and business logic
- `services/` — user-facing API classes
- `dataaccess/` — reading/writing data
- `settings/` — configuration objects
- `helpers/` — utility functions
- `enums/` — constants and type enumerations
- `core/` — foundational base classes

## Key dependencies

- `pandas`, `numpy` — tabular data
- `scikit-learn` — estimator interface and utilities
- `scipy` — statistical tests (used heavily in IDQ)
- `xgboost`, `lightgbm` — gradient boosted tree models
- `ultralytics` — YOLO-based object detection
- `tensorflow` / `transformers` — image classification and BERT text models
- `dask` — distributed DataFrame backend

## ML sub-modules at a glance

- **`ml/modelling`** — classification and regression with sklearn GridSearch compatibility
- **`ml/feature_reduction`** — removes high-correlation, high-similarity, and null-heavy features automatically
- **`ml/feature_selection`** — ranks and selects features by predictive importance
- **`ml/preprocessing`** — normalization and transformation pipeline
- **`ml/sampling`** — train/validation/test split strategies
- **`ml/text_classification`** — BERT fine-tuning with hyperparameter grid search
- **`ml/object_detection`** — YOLO training and inference wrapper
- **`ml/object_classification`** — transfer learning for image classification

## AFE (Automated Feature Extraction)

Designed for transactional/time-series data. Generates time-windowed aggregate features (counts, sums, averages, etc.) over configurable lookback windows. The `dataaccess/` layer abstracts record reading so both in-memory and database-backed sources are supported.

## IDQ (Integrated Data Quality)

Compares data distributions across partitions using PSI (Population Stability Index), statistical tests, and control thresholds. Results surface as traffic-light (green/amber/red) reports. Operates on `IDataFrame` so it works on both pandas and Dask inputs.
