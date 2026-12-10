# Architecture

![Pipeline from the research plan](assets/fraud_pipeline.png)

## Data and training flow

```mermaid
flowchart LR
  A[creditcard.csv<br/>Kaggle API or TF mirror] -->|SHA-256 + row/fraud counts| B[validate]
  B --> C[drop exact duplicates]
  C --> D{split}
  D -->|70%| TR[train]
  D -->|15%| VA[validation]
  D -->|15%| TE[test: untouched]
  TR -->|fit| P[FraudPreprocessor<br/>log1p Amount, RobustScaler, clip +-20]
  P -->|transform| TRt[train']
  P -->|transform| VAt[val']
  P -->|transform| TEt[test']
  TRt --> S[SMOTE ratio r<br/>train only]
  S --> M[ANN / baselines]
  VAt -->|early stopping, ratio choice,<br/>threshold, calibrator| M
  M -->|frozen| EV[single test evaluation]
  TEt --> EV
  M --> X[bundle: model + preprocessor +<br/>threshold + calibrator + SHAP background]
```

Two split strategies share the same code (`configs/default.yaml: split.strategy`):

- **stratified** (primary): random 70/15/15 with class stratification.
- **chronological**: ordered by Time; first 70% train, next 15% validation, last 15% test.
  This tests generalisation to later transactions.

## Package layout (`src/fraud`)

| Module | Responsibility |
|---|---|
| `config.py` | YAML config, project-relative paths, feature order (`FEATURES`), seeding |
| `data/acquire.py` | Kaggle or mirror download, checksum, provenance record |
| `data/validate.py` | Schema and statistics checks |
| `data/eda.py` | EDA figures and `reports/data_quality_report.json` |
| `preprocessing/pipeline.py` | `FraudPreprocessor`, deduplication, split logic |
| `preprocessing/prepare.py` | Builds and persists splits and the fitted preprocessor |
| `sampling/smote.py` | SMOTE with ratio validation and adaptive k |
| `models/ann.py` | Configurable Keras ANN (plan architecture by default) |
| `models/baselines.py` | Logistic regression, random forest |
| `training/train_ann.py` | Fit loop: EarlyStopping on val PR-AUC, ModelCheckpoint, ReduceLROnPlateau, CSV/JSON history |
| `training/experiments.py` | SMOTE sweep, experiments A-F, CV demo, seed study, export of bundles and registry |
| `evaluation/metrics.py` | Threshold and ranking metrics, curves, latency |
| `evaluation/thresholds.py` | max-F1, target recall, precision floor, minimum cost, sweeps |
| `evaluation/calibration.py` | none / prior-shift / Platt / isotonic, chosen by cross-fitted validation log loss |
| `evaluation/report.py` | Figures, bootstrap CIs, comparison tables |
| `explainability/shap_explain.py` | SHAP permutation explanations, global plots, case studies |
| `inference/bundle.py` | Loads a bundle and scores raw 30-feature rows |

## Model bundle (`models/<strategy>/<experiment>/`)

| File | Content |
|---|---|
| `model.keras` or `model.joblib` | Trained model |
| `preprocessor.joblib` | `FraudPreprocessor` fitted on that strategy's training split |
| `calibrator.joblib` | `ScoreCalibrator` fitted on validation scores |
| `meta.json` | Threshold, validation threshold strategies, calibration summary, metrics, dataset SHA-256 |
| `feature_schema.json` | Ordered feature list |
| `shap_background.npy` | 100 training rows for SHAP (created by the explainability step) |

`models/registry.json` lists all bundles; `default` is `stratified-F`.

## Serving

```mermaid
flowchart LR
  UI[React dashboard :5173] -->|JSON / CSV| API[FastAPI :8000]
  API --> SVC[FraudService]
  SVC --> REG[models/registry.json + bundles]
  SVC --> DB[(SQLite: transactions,<br/>batch_jobs, app_settings)]
  SVC --> EXP[experiments/*/results.json]
  SVC --> RP[data/processed/stratified/test_raw.csv<br/>replay source]
```

Request path for `POST /api/predict`: pydantic validates the 30 named features (extra fields such as
`Class` are rejected), `FraudPreprocessor` reorders and transforms them, the model scores, the
validated calibrator maps the score to a probability, thresholds from `app_settings` (or the validated
defaults in `meta.json`) set `risk_level` (`low` < review threshold <= `review` < alert threshold <= `high`),
and the row is logged to SQLite.

Risk thresholds: the alert threshold is the validation max-F1 threshold; the review threshold is the
validation threshold reaching 85% recall (`threshold.target_recall`). Both can be overridden per model
through `PUT /api/config/threshold` and reset to validated values.

The replay simulator reads held-out stratified test rows in dataset Time order, scores them with the
active model, and stores them with `source = 'replay'` and the dataset label. It is labelled in the API
and UI as a replay of public dataset records.
