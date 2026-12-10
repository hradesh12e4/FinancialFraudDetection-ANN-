# Implementation plan

The specification is `research_and_plan.md`. This file maps each phase to the code that implements it and
records every deviation with its technical reason. Status of each phase is tracked in `PROGRESS.md`.

## Phases and where they live

| Phase | Scope | Implementation |
|---|---|---|
| 0. Foundation | Docs, environment, git | `README.md`, `AGENTS.md`, `RESEARCH.md`, `ARCHITECTURE.md`, `pyproject.toml` + `uv.lock` (Python 3.12), `.env.example`, `.gitignore` |
| 1. Structure | Modular package | `src/fraud/{data,preprocessing,sampling,models,training,evaluation,explainability,inference}` |
| 2. Data | Acquisition, validation, EDA | `fraud.data.acquire` (Kaggle API or pinned mirror, SHA-256 check), `fraud.data.validate`, `fraud.data.eda` -> `docs/figures/eda/`, `reports/data_quality_report.json` |
| 3. Preprocessing | Splits and scaling without leakage | `fraud.preprocessing.pipeline` (`deduplicate`, `split_indices`, `FraudPreprocessor`), `fraud.preprocessing.prepare` (persisted splits) |
| 4. SMOTE | Ratios 0.01, 0.1, 0.5, 1.0 with k = 5 | `fraud.sampling.smote.apply_smote`; sweep and selection in `fraud.training.experiments.smote_sweep`; PCA plots in `fraud.evaluation.report` |
| 5. ANN | Plan architecture, Adam 0.001, batch 256, 50 epochs, early stopping 5 on validation PR-AUC, seed 42 | `fraud.models.ann.build_ann`, `fraud.training.train_ann` (checkpointing, ReduceLROnPlateau, CSV and JSON history, `.keras` export); `scripts/smoke_test.py` |
| 6. Experiments A-F | Identical test records for every model | `fraud.training.experiments` -> `experiments/<strategy>/results.json`, `scores.npz`; seed study; per-fold resampling CV |
| 7. Thresholds and calibration | Validation-only decisions | `fraud.evaluation.thresholds` (max F1, target recall, precision floor, minimum cost), `fraud.evaluation.calibration` (none, prior shift, Platt, isotonic) |
| 8. Explainability | Global, by class, local, FP and FN cases | `fraud.explainability.shap_explain` -> `experiments/<strategy>/shap_F.json`, SHAP figures |
| 9. Backend | FastAPI, SQLite, review workflow, CSV jobs | `backend/app/` |
| 10. Frontend | Six pages and a labelled replay simulator | `frontend/src/` |
| Report | Tables with bootstrap intervals, figures | `fraud.evaluation.report` -> `reports/`, `docs/figures/<strategy>/` |
| Notebooks | The six notebooks from plan section 14 | `scripts/build_notebooks.py` -> `notebooks/` (they import `fraud.*`; no duplicated logic) |
| Pipeline | One command rebuild | `scripts/run_pipeline.sh` |

## Deviations from research_and_plan.md

Each item states what the plan said, what was built, and why.

1. **Dataset source.** Plan: download `creditcard.csv` from Kaggle. Built: Kaggle API when credentials
   exist, otherwise the TensorFlow-hosted copy of the same file (the one loaded by plan reference [2]).
   Reason: no Kaggle credentials were available. The mirror is accepted only if its SHA-256 matches the
   pinned hash and it has exactly 284,807 rows, 492 frauds and the expected 31 columns, so the content is
   verified identical to the published dataset.

2. **Exact duplicates are removed before splitting.** Plan: "Avoid cross-split duplicates." Built: the
   1,081 extra copies of identical rows are dropped before any split (283,726 rows, 473 frauds remain).
   Reason: this is the simplest way to guarantee the same record never appears in both training and
   evaluation data. No duplicate feature vector had conflicting labels, so no label information is lost.
   Consequence: the test sets hold 71 (stratified) and 52 (chronological) frauds rather than 74.

3. **Feature scaling details.** Plan: fit feature scaling on training data. Built: `log1p` on Amount, then
   `RobustScaler` on all 30 features, then clipping to +-20. Reason: Amount spans 0 to 25,691 with a heavy
   tail, and after robust scaling some PCA components reach |z| = 258. Median/IQR scaling is less
   distorted by those extremes, and the clip keeps a few extreme rows from dominating gradient updates.
   Measured on the full file, 1,912 rows (0.7%) have at least one clipped value (2,996 cells). The
   outlier analysis showed extreme values are a fraud signal, so rows are clipped, not dropped: a clipped
   value still sits at the far end of its feature's range.

4. **Learning-rate schedule added.** Plan section 8 lists a fixed learning rate of 0.001. Built:
   `ReduceLROnPlateau` (factor 0.5, patience 2, floor 1e-5) on validation PR-AUC, as required by the
   project brief's training phase. Early stopping (patience 5, restore best weights) is unchanged and
   still decides the epoch count.

5. **Early-stopping metric vs. selection metric.** Keras `AUC(curve="PR")` (interpolated) drives early
   stopping because it is computed inside the training loop. All reported numbers and all selection
   decisions use scikit-learn's step-wise average precision on validation predictions. The two are
   reported separately (`best_val_pr_auc_keras` in `results.json`).

6. **Experiments E and F share one network.** Plan: E = ANN + SMOTE, F = ANN + SMOTE + threshold
   optimization. Built: F reuses E's trained network and changes only the decision threshold (validation
   max F1). Reason: training a second network would mix the effect of the threshold with seed noise.
   Consequence: E and F have identical AP and ROC-AUC by construction.

7. **SMOTE ratio is selected separately per split strategy.** The validation sweep picked 0.1 for the
   stratified split and 0.5 for the chronological split. Each strategy uses its own validation choice;
   no ratio was carried over from test results.

8. **Calibration method is selected, not assumed.** Plan: "consider calibration on a separate validation
   set." Built: four candidates (none, analytic prior shift, Platt, isotonic) compared by cross-fitted log
   loss on the validation split; the winner is refitted on all validation rows and saved with the model.
   The API exposes `probability` only for a bundle whose calibrator passed this selection, and always
   labels the raw output `score`.

9. **Two thresholds in the product.** The plan describes one optimized threshold. The dashboard needs a
   review queue as well as alerts, so each bundle carries:
   - the alert threshold, which is the validation max-F1 threshold (the same one as experiment F);
   - the review threshold, which is the validation threshold reaching 85% recall, capped below the
     alert threshold.
   Scores between the two land in a "review" band. Both come from `threshold_strategies_validation` in
   the bundle's `meta.json`, and analysts can override them on the Settings page. Overrides are stored
   and labelled "custom".

10. **SHAP explainer.** Plan: SHAP (optional). Built: `shap.PermutationExplainer` with an independent
    masker over 100 training rows, applied to the model's score function. Reason: one model-agnostic
    method explains the Keras ANN and the scikit-learn baselines the same way, and it is exactly additive
    (maximum error 6e-8). `DeepExplainer` and `GradientExplainer` depend on TensorFlow graph internals
    that change between TensorFlow 2.x and Keras 3 releases. The offline sample includes all test frauds
    and all test false positives, so it is not representative of the class mix; this is stated in
    `shap_F.json` and on the figures.

11. **Visualization libraries.** Plan lists Matplotlib and Plotly. Built: Matplotlib for every report and
    notebook figure, Recharts in the dashboard. Plotly was not needed and was removed from the
    dependencies.

12. **Database.** Plan: SQLite or Supabase. Built: SQLite (`backend/fraud.db`), which needs no account and
    runs offline.

13. **Logistic regression baseline (A).** Plan: "None" for imbalance handling. Built exactly as stated
    (no class weights). Random forest (B) uses `class_weight="balanced"`, as planned.

14. **Dashboard content.** `assets/dashboard_mockup.png` shows example figures. Every number in the built
    dashboard comes from the SQLite log or from `experiments/*/results.json`; nothing from the mockup was
    copied. Merchant, location and customer fields do not exist in the dataset and are not shown.

## Findings that change the plan's framing

The plan proposes ANN + SMOTE + threshold optimization as the strongest configuration. The experiments
do not support a clear advantage for SMOTE:

- On the stratified split, the plain ANN (C) has the highest test AP (0.825) and the most stable seed
  study (mean 0.823, sd 0.003, against 0.794, sd 0.025, for ANN + SMOTE).
- On the chronological split, ANN + SMOTE is marginally ahead (mean test AP 0.764 against 0.758).
- All bootstrap intervals for B, C, E and F overlap.
- Threshold choice on validation matters more than the imbalance method: tuned thresholds bring every
  model to a similar precision and recall balance.

The deployed default model stays `stratified-F` because it is the configuration the project set out to
build and evaluate. Model C is one click away on the Settings page, and the README reports both.

## Not done

- Final written report and presentation (plan section 15). The README, reports and figures are the
  material for them.
- Hyperparameter search beyond the SMOTE ratio. The plan's architecture and training settings were used
  as given, so the comparison isolates the imbalance method.
