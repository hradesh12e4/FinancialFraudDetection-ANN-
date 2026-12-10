# AGENTS.md

Working rules for anyone (human or coding agent) changing this repository.

## Source of truth

- `research_and_plan.md` and `assets/` are the original project specification. Do not edit or delete them.
- Deviations from the plan go in `IMPLEMENTATION_PLAN.md` (section "Deviations") with a technical reason.
- `PROGRESS.md` is updated after every milestone.

## Non-negotiable ML rules

1. Split before any fitted transformation. Exact duplicates are dropped before splitting.
2. The preprocessor is fitted on training rows only (`FraudPreprocessor.fit(X_train)`).
3. SMOTE runs only on the transformed training split. Never on validation or test.
4. Inside cross-validation, scaling and SMOTE are refitted per training fold (`imblearn.pipeline.Pipeline`).
5. SMOTE ratio, thresholds and calibrators are chosen on validation data. The test split is scored once,
   after every choice is frozen, by `fraud.training.experiments`.
6. Never report accuracy as a success metric. Average precision (step-wise, scikit-learn) is the primary
   ranking metric; always say whether a PR number is AP or trapezoidal PR-AUC.
7. Never invent meanings for V1-V28. They are anonymized PCA components.
8. Never fabricate results. Every number in docs or the dashboard must come from a file produced by code
   (`experiments/*/results.json`, `reports/*`, the SQLite database).
9. Replayed transactions in the dashboard are held-out dataset records and must be labelled as such.

## Layout

| Path | Purpose |
|---|---|
| `configs/default.yaml` | All experiment parameters (seed, split, SMOTE ratios, ANN, thresholds) |
| `src/fraud/` | Reusable Python package (data, preprocessing, sampling, models, training, evaluation, explainability, inference) |
| `scripts/` | Entry points (`run_pipeline.sh`, smoke test, notebook builder) |
| `notebooks/` | Narrative notebooks that import `fraud.*`; no duplicated logic |
| `backend/app/` | FastAPI service |
| `frontend/` | React + TypeScript + Tailwind dashboard |
| `tests/` | pytest unit and integration tests |
| `data/`, `models/`, `experiments/**/runs` | Generated; ignored by git |

## Commands

```bash
uv sync --all-extras                                   # environment (Python 3.12, pinned by uv.lock)
uv run python -m fraud.data.acquire                    # download + verify dataset
uv run python -m fraud.data.eda                        # EDA figures + data quality report
uv run python -m fraud.training.experiments --strategy stratified --seeds 7 123
uv run python -m fraud.training.experiments --strategy chronological --seeds 7 123
uv run python -m fraud.evaluation.report --strategy stratified
uv run python -m fraud.explainability.shap_explain --strategy stratified --model F
uv run pytest                                          # tests
uv run uvicorn backend.app.main:app --port 8000        # API
cd frontend && npm install && npm run dev              # dashboard on :5173
```

## Style

- Python 3.12, type hints, `ruff` line length 110.
- Documentation and comments: direct sentences, no em dashes.
- Commit messages: plain, imperative, no AI attribution trailers (AI use is disclosed in README).
