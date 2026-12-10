# Financial fraud detection with an ANN and SMOTE

A trained, end-to-end research prototype for card fraud detection on the ULB credit card dataset
(284,807 transactions, 492 frauds, 0.173%). It covers dataset verification, leakage-safe preprocessing,
SMOTE ratio selection, the ANN from the research plan, six-way model comparison, validation-only threshold
and calibration choices, SHAP explanations, a FastAPI service with SQLite logging, and a React dashboard.

The specification is [`research_and_plan.md`](research_and_plan.md). Where the build differs from it, the
reason is in [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md#deviations-from-research_and_planmd).
Progress and open items: [`PROGRESS.md`](PROGRESS.md). Literature and dataset checks:
[`RESEARCH.md`](RESEARCH.md). System design: [`ARCHITECTURE.md`](ARCHITECTURE.md).

This is not a production banking system. The data is two days of anonymised European card transactions
from September 2013, and the dashboard replays held-out dataset records. It is not connected to any bank
or payment network.

## Results

All numbers below are copied from [`reports/stratified_comparison.md`](reports/stratified_comparison.md)
and [`reports/chronological_comparison.md`](reports/chronological_comparison.md), which the pipeline writes.
SMOTE ratio, thresholds and calibrators were chosen on the validation split; the test split was scored once
afterwards. AP is scikit-learn's step-wise average precision (the primary metric). Brackets are 95%
stratified bootstrap intervals (1,000 resamples).

### Stratified 70/15/15 split (test: 42,559 rows, 71 frauds)

| Exp | Model | Imbalance handling | Threshold | Precision | Recall | AP | ROC-AUC | MCC | TP/FP/FN |
|---|---|---|---:|---|---|---|---:|---:|---|
| A | Logistic regression | none | 0.5 | 0.875 [0.78, 0.96] | 0.592 [0.48, 0.70] | 0.723 [0.60, 0.82] | 0.961 | 0.719 | 42/6/29 |
| B | Random forest | class weights | 0.5 | 0.929 [0.86, 0.98] | 0.732 [0.62, 0.83] | 0.810 [0.71, 0.89] | 0.955 | 0.824 | 52/4/19 |
| C | ANN | none | 0.5 | 0.857 [0.78, 0.94] | 0.761 [0.65, 0.85] | 0.825 [0.73, 0.90] | 0.961 | 0.807 | 54/9/17 |
| D | ANN | class weights | 0.5 | 0.186 [0.16, 0.21] | 0.873 [0.77, 0.94] | 0.709 [0.58, 0.82] | 0.955 | 0.401 | 62/272/9 |
| E | ANN | SMOTE (ratio 0.1) | 0.5 | 0.694 [0.61, 0.78] | 0.831 [0.73, 0.90] | 0.815 [0.73, 0.89] | 0.964 | 0.759 | 59/26/12 |
| F | ANN | SMOTE + validation threshold | 0.9014 | 0.803 [0.71, 0.89] | 0.803 [0.70, 0.89] | 0.815 [0.73, 0.89] | 0.964 | 0.802 | 57/14/14 |

### Chronological split (train on the earliest 70%, test on the latest 15%; 52 test frauds)

| Exp | Model | Threshold | Precision | Recall | AP | TP/FP/FN |
|---|---|---:|---|---|---|---|
| A | Logistic regression | 0.5 | 0.771 | 0.519 | 0.633 [0.50, 0.77] | 27/8/25 |
| B | Random forest, class weights | 0.5 | 1.000 | 0.635 | 0.762 [0.63, 0.87] | 33/0/19 |
| C | ANN | 0.5 | 1.000 | 0.673 | 0.758 [0.63, 0.87] | 35/0/17 |
| D | ANN, class weights | 0.5 | 0.140 | 0.808 | 0.757 [0.64, 0.86] | 42/257/10 |
| E | ANN, SMOTE (ratio 0.5) | 0.5 | 0.776 | 0.731 | 0.767 [0.64, 0.87] | 38/11/14 |
| F | ANN, SMOTE + validation threshold | 0.9774 | 1.000 | 0.692 | 0.767 [0.64, 0.87] | 36/0/16 |

### What the results say

- **SMOTE did not clearly beat the plain ANN.** On the stratified split the ANN without resampling (C) has
  the highest test AP. Across three seeds (42, 7, 123) the mean test AP is 0.823 (sd 0.003) for C and
  0.794 (sd 0.025) for E; SMOTE runs vary more between seeds. On the chronological split E is marginally
  ahead (0.764 vs 0.758 mean). Every bootstrap interval overlaps, so the ranking between B, C, E and F is
  not settled by a 71-fraud test set.
- **Most of the gain from "SMOTE + threshold" comes from the threshold.** At the default 0.5 cut, SMOTE
  and class weights both buy recall with many false positives (D flags 334 transactions to catch 62).
  Choosing the threshold on validation brings every model to a similar precision and recall balance
  (see "Same models, threshold tuned on validation" in the reports).
- **Time matters.** Every model loses AP on the later time window (stratified 0.81-0.83 for the best
  models, chronological 0.76-0.77), and the validation-chosen thresholds transfer imperfectly.
- **Scores are calibrated after the fact.** Resampling inflates raw scores. A calibrator (Platt for the
  ANNs) was chosen by cross-fitted validation log loss. The API returns `probability` only from a validated
  calibrator and always labels the raw output `score`.
- **SHAP** (permutation explainer, exactly additive within 6e-8) ranks V14, V10, V4, V12 and V3 highest.
  V1-V28 are anonymised PCA components, so this says which components drive a score, not why a
  transaction is fraudulent.

Figures: [`docs/figures/`](docs/figures/) (EDA, PR/ROC curves, confusion matrices, threshold sweeps,
training curves, SMOTE PCA projections, calibration, SHAP).

## Quick start

Requirements: macOS or Linux, Python 3.12 via [uv](https://docs.astral.sh/uv/), Node.js 20+. Runs on CPU;
developed on an Apple M5 with 16 GB.

```bash
uv sync --all-extras
```

```bash
./scripts/run_pipeline.sh
```

The pipeline downloads and verifies the data, runs EDA, trains and evaluates both split strategies with
the seed study, writes reports and figures, computes SHAP, executes the notebooks and runs the tests.
Model training for one strategy takes a few minutes on the M5 (each ANN trains in 8 to 17 s).

Start the API and the dashboard in two terminals:

```bash
uv run uvicorn backend.app.main:app --port 8000
```

```bash
cd frontend && npm install && npm run dev
```

Open http://localhost:5173. The database starts empty. Use **Simulated feed** on the Overview page to
replay held-out test records, or upload a CSV on **Batch analysis**.

### Dataset and Kaggle credentials

`fraud.data.acquire` tries the Kaggle API first and falls back to the TensorFlow-hosted copy of the same
`creditcard.csv` used by the TensorFlow imbalanced-data tutorial. Either way the file must match the
pinned SHA-256 and the expected row and fraud counts, or acquisition stops.

To use Kaggle: create an API token at https://www.kaggle.com/settings (Account, "Create New Token"), then
either save the downloaded `kaggle.json` to `~/.kaggle/kaggle.json` with `chmod 600`, or export
`KAGGLE_USERNAME` and `KAGGLE_KEY` in the shell before running acquisition. Force a source with
`uv run python -m fraud.data.acquire --source kaggle` or `--source mirror`.

### Individual steps

```bash
uv run python -m fraud.data.acquire
uv run python -m fraud.data.eda
uv run python -m fraud.training.experiments --strategy stratified --seeds 7 123
uv run python -m fraud.evaluation.report --strategy stratified
uv run python -m fraud.explainability.shap_explain --strategy stratified --model F
uv run python scripts/build_notebooks.py --execute
uv run pytest
```

Every parameter (seed, split, SMOTE ratios and k, ANN settings, threshold strategies, costs) is in
[`configs/default.yaml`](configs/default.yaml).

## How leakage is prevented

1. Exact duplicate rows (1,081 extra copies) are removed before splitting, so no record sits in both
   training and evaluation data.
2. The split happens first. The scaler (log1p on Amount, RobustScaler, clip to +-20) is fitted on
   training rows only.
3. SMOTE runs only on the transformed training split; validation and test keep the real class mix.
4. Cross-validation uses `imblearn.pipeline.Pipeline`, which refits scaling and SMOTE inside each
   training fold.
5. SMOTE ratio, thresholds and calibrators are chosen on validation data. The test split is scored once.

Tests in [`tests/`](tests/) check these rules, for example that splits share no duplicate rows, that the
preprocessor is fitted on training rows only, that the experiment runner applies SMOTE after the split,
and that the cross-validation pipeline resamples the training fold only.

## Repository layout

| Path | Contents |
|---|---|
| `src/fraud/` | Python package: data, preprocessing, sampling, models, training, evaluation, explainability, inference |
| `configs/default.yaml` | All experiment parameters |
| `notebooks/` | Six executed notebooks (EDA, preprocessing, SMOTE, ANN training, comparison, inference) that import `fraud.*` |
| `backend/app/` | FastAPI service and SQLite store |
| `frontend/` | React 19, TypeScript, Tailwind CSS 4, Recharts dashboard |
| `reports/` | Comparison tables (Markdown and CSV) and the data quality report |
| `experiments/<strategy>/` | `results.json`, bootstrap intervals, SHAP summaries |
| `docs/figures/` | All generated figures |
| `scripts/` | Pipeline runner, smoke test, notebook builder |
| `tests/` | pytest suite (46 tests) |
| `data/`, `models/` | Generated, not committed |

Each exported model in `models/<strategy>/<A-F>/` is a self-contained bundle: model file (`.keras` or
`.joblib`), fitted preprocessor, calibrator, threshold and validation threshold options in `meta.json`,
feature schema, and SHAP background.

## API

| Method and path | Purpose |
|---|---|
| `GET /health` | Status, active model, number of available models |
| `GET /api/models`, `PUT /api/models/active` | List bundles, switch the active one |
| `POST /api/predict` | Score one transaction (30 features); rejects a `Class` field |
| `POST /api/predict/batch` | Score up to 5,000 rows as JSON |
| `POST /api/upload/csv` | Background CSV scoring job (up to 100,000 rows) |
| `GET /api/batch`, `GET /api/batch/{id}`, `GET /api/batch/{id}/download` | Job list, progress, results CSV |
| `GET /api/transactions`, `GET /api/transactions/{id}` | Logged predictions with filters |
| `PATCH /api/transactions/{id}/review` | Analyst decision and note |
| `POST /api/explain` | SHAP contributions for a logged transaction or raw features |
| `GET` and `PUT /api/config/threshold` | Alert and review thresholds |
| `GET /api/metrics`, `GET /api/experiments` | Evaluation results from `experiments/` |
| `GET /api/stats/overview` | Dashboard aggregates from SQLite |
| `POST /api/replay/next`, `GET /api/replay/status`, `POST /api/replay/reset` | Held-out record replay |
| `GET /api/sample` | A held-out test record, for the single-transaction form |

Interactive docs at http://localhost:8000/docs. Settings use the `FRAUD_` environment prefix (see
`.env.example`).

## Dashboard

| Page | What it shows |
|---|---|
| Overview | Totals and alert counts from SQLite, score distribution against the thresholds, trend, replay ground truth, and the simulated feed control |
| Transaction explorer | Filterable, paged log of every scored transaction |
| Fraud investigation | Alert queue and review band, case detail with SHAP contributions, analyst decisions |
| Batch analysis | CSV upload with header checks, progress, downloadable results; single-transaction form |
| Model performance | Test metrics with intervals, PR and ROC curves, confusion matrices, threshold sweep, calibration, for both splits |
| Settings | Active model, draggable alert and review thresholds, validation threshold options |

Replayed records are tagged "Replay" and batch rows "CSV batch". Ground truth is shown only for replayed
held-out records, where the label is known.

## Limitations

- Two days of 2013 data from one European issuer. Nothing here shows the models would hold on current
  payment traffic; the chronological split already shows a drop over a few hours.
- V1-V28 are PCA components with no published meaning. There is no merchant, location, device or customer
  history, so the model cannot use, and the dashboard does not show, any of those.
- The test sets hold 71 (stratified) and 52 (chronological) frauds. One missed fraud moves recall by
  1.4 to 1.9 points, and most model differences are inside the bootstrap intervals.
- Thresholds come from a cost assumption (false negative = 25 false positives) and recall or precision
  targets that are placeholders, not a bank's real costs.
- Single-row latency is measured on one laptop, without network or feature-pipeline overhead.
- The API has no authentication. Run it locally only.

## Licences

- Dataset: ULB Machine Learning Group and Worldline, distributed on Kaggle under the Database Contents
  License (DbCL) v1.0. Cite Dal Pozzolo et al., "Calibrating Probability with Undersampling for
  Unbalanced Classification", IEEE SSCI 2015. The dataset is not redistributed in this repository.
- Code: no licence has been chosen yet. Until one is added, all rights are reserved by the author.

## AI assistance

This project was built with AI assistance. Claude Code (Anthropic, model Claude Opus) wrote most of the
code and documentation under the author's direction, from the specification in `research_and_plan.md`:
the Python package, training and evaluation pipeline, tests, FastAPI backend, React dashboard,
notebooks and these documents. Every reported number was produced by running that code on the real
dataset; none were written by hand or generated by the model. The author set the requirements and is
responsible for reviewing the work.
