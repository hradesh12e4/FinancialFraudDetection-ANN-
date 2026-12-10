# Progress

Updated after each milestone. Dates are 2026-12-10 unless stated. Numbers come from files the pipeline
writes; see `README.md` for the result tables.

## Status

| Phase | Status | Evidence |
|---|---|---|
| 0. Foundation | Done | Docs, `pyproject.toml` + `uv.lock`, `.env.example`, `.gitignore`, git repository |
| 1. Structure | Done | `src/fraud/` package, `backend/`, `frontend/`, `tests/`, `scripts/`, `notebooks/` |
| 2. Data and EDA | Done | `data/raw/PROVENANCE.json` (SHA-256 verified), `reports/data_quality_report.json`, 7 EDA figures |
| 3. Preprocessing | Done | Stratified and chronological splits in `data/processed/`; leakage tests pass |
| 4. SMOTE | Done | Validation sweep over 0.01, 0.1, 0.5, 1.0; selected 0.1 (stratified), 0.5 (chronological); PCA figures |
| 5. ANN | Done | Plan architecture; smoke test passes; `.keras` bundles exported |
| 6. Experiments A-F | Done | `experiments/{stratified,chronological}/results.json`, seed study (42, 7, 123), per-fold resampling CV |
| 7. Thresholds and calibration | Done | Four threshold strategies and four calibrators chosen on validation; calibration figures |
| 8. Explainability | Done | SHAP global, by class, true positive, false positive and false negative cases |
| 9. Backend | Done | 22 endpoints, SQLite log, review workflow, CSV jobs; API tests pass |
| 10. Frontend | Done | Six pages and the labelled replay feed; verified in a browser with no console errors |
| Notebooks | Done | Six notebooks executed without errors |
| Final report and presentation | Not started | Material is in `README.md`, `reports/` and `docs/figures/` |

## Milestone log

1. **Environment.** Python 3.12 via uv; TensorFlow 2.20.0, scikit-learn 1.7.2, imbalanced-learn 0.14.2,
   SHAP 0.49.1, pandas 2.3.3, NumPy 2.2.6, FastAPI 0.166.0. CPU only on an Apple M5, 16 GB.
2. **Dataset.** No Kaggle credentials, so the TensorFlow-hosted copy was downloaded (06:04 UTC) and
   verified: 284,807 rows, 492 frauds (0.1727%), 31 columns, SHA-256 pinned in `configs/default.yaml`.
   Licence confirmed as DbCL v1.0 on the Kaggle page (an early draft said ODbL; corrected).
3. **EDA.** No missing values; 1,081 duplicate copies (dropped before splitting); 1,825 zero-amount rows
   (kept); V1-V28 mutually uncorrelated, as expected from PCA; outliers kept because they carry the fraud
   signal.
4. **Preprocessing.** Stratified split: 198,608 / 42,559 / 42,559 rows with 331 / 71 / 71 frauds.
   Chronological split: 366 / 55 / 52 frauds.
5. **SMOTE sweep (validation AP).** Stratified: 0.830, 0.849, 0.825, 0.830 for ratios 0.01, 0.1, 0.5,
   1.0. Chronological: 0.855, 0.837, 0.863, 0.853. Ratio 1.0 doubles the training set to about 397k rows
   and trains in 16 s, so memory was not a constraint.
6. **Experiments.** Stratified test AP: A 0.723, B 0.810, C 0.825, D 0.709, E/F 0.815. Chronological:
   A 0.633, B 0.762, C 0.758, D 0.757, E/F 0.767. Reruns with the same seed reproduce every number.
7. **Seed study.** Stratified mean test AP: C 0.823 (sd 0.003), D 0.698 (sd 0.014), E 0.794 (sd 0.025).
   Chronological: C 0.758, D 0.756, E 0.764.
8. **Cross-validation with per-fold SMOTE** (logistic regression): fold AP 0.760 (sd 0.046) stratified,
   0.730 (sd 0.064) chronological.
9. **Calibration.** Platt selected for every ANN; isotonic for the random forest. Selection by
   cross-fitted validation log loss.
10. **SHAP.** Top components by mean |SHAP| for `stratified-F`: V14, V10, V4, V12, V3. Additivity error
    6e-8.
11. **API and dashboard.** Seeded locally with 3,000 replayed held-out records (13 flagged; 10 true
    positives, 3 false positives, 0 missed frauds at the time of checking) and one 2,000-row CSV batch
    (8 flagged). The database is local and not committed.
12. **Verification.** 46 tests pass; `ruff check` is clean; `npm run build` succeeds; notebooks execute.

## Issues found and fixed

- PR curves looked like straight lines because the curve export down-sampled points; it now keeps every
  point where recall changes.
- Quantile bins made the calibration plot unreadable at a 0.17% base rate; switched to fixed log-spaced
  bins and a two-panel figure.
- EDA histograms piled clipped values into the edge bins; bin ranges fixed.
- `/api/explain` by transaction id returned 500 because the row decoder assumed columns the query did not
  select; fixed, with a regression test.
- The offline SHAP sample (all frauds plus 400 random legitimate rows) contained none of the 14 test
  false positives, so the false-positive case study was empty. All test false positives are now always
  included.
- Only the analysed bundle received a SHAP background file, so a fresh pipeline run could not explain
  other models through the API. Every exported bundle now gets one.
- At narrow widths one wide table stretched every panel on Settings and Model performance (grid items
  default to `min-width: auto`). Panels now have `min-width: 0` and wide tables scroll inside the panel.
- Unknown dashboard URLs rendered an empty page; there is now a "Page not found" route.
- `VITE_API_BASE` was documented but unused; the client now honours it.

## Open items

- Choose a code licence (none selected yet).
- Write the final report and presentation.

## Decisions

- **Default served model: `stratified-F` (kept, 2026-12-10).** F is the configuration the project set out
  to build (ANN + SMOTE + validation-optimized threshold). Model C has a higher stratified test AP and is
  more stable across seeds, but the difference is inside the bootstrap intervals. C remains selectable on
  the Settings page.
