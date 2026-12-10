# Research notes

## Problem

Binary classification of card transactions as fraudulent or legitimate under extreme class imbalance
(0.173% fraud). The research plan (`research_and_plan.md`) proposes a deep ANN combined with SMOTE and
validation-based threshold optimization, compared against classical baselines.

## Dataset (verified)

Source: ULB Machine Learning Group and Worldline, "Credit Card Fraud Detection",
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud. Kaggle lists the licence as Database Contents
License (DbCL) v1.0.

Acquisition used the TensorFlow-hosted copy of the same file
(`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`, the file loaded by the
TensorFlow imbalanced-data tutorial cited in the plan), because no Kaggle credentials were configured.
`fraud.data.acquire` prefers the Kaggle API whenever credentials exist. Verification results
(`data/raw/PROVENANCE.json`):

| Check | Expected (Kaggle page / plan) | Observed |
|---|---:|---:|
| Rows | 284,807 | 284,807 |
| Fraud | 492 | 492 |
| Fraud rate | 0.173% | 0.1727% |
| Columns | 31 (30 features + Class) | 31 |
| Size | 150.83 MB | 150,828,752 bytes |
| SHA-256 | (not published) | `76274b69...98551a89` (pinned in config) |

Data quality findings (`reports/data_quality_report.json`):

- No missing values.
- 1,081 extra copies of exact duplicate rows (19 of them fraud). No duplicate feature vector carries
  conflicting labels. Duplicates are dropped before splitting so the same record cannot sit in both
  training and evaluation splits. After deduplication: 283,726 rows, 473 fraud.
- 1,825 rows have Amount = 0, 27 of them fraud. They are kept (a zero-amount authorisation is plausible).
- Fraud median amount 9.25 vs legitimate 22.00; fraud maximum 2,125.87 vs legitimate 25,691.16.
- V1-V28 are PCA outputs: their pairwise correlations are numerically zero (max |r| about 2e-14).
- Time spans 47.998 hours. Hourly fraud rate ranges from 0% to 2.06% and peaks at hour indices 2, 26
  and 28, inside the two low-volume periods that look like overnight lulls (clock time is not given).
- 53,336 rows exceed 3 x IQR on at least one feature, including 452 of 492 frauds. Outliers are kept:
  extreme values are the main fraud signal. Scaled values are clipped to +-20 for numerical stability.

What the dataset does not contain: merchant, location, cardholder identity, device, or the original
variables behind V1-V28. The dashboard therefore shows only Time, Amount, V1-V28, model outputs and
analyst workflow fields. It does not invent metadata.

## Method background

- **SMOTE** (Chawla, Bowyer, Hall and Kegelmeyer, JAIR 16, 2002): synthesises minority samples on line
  segments between a minority sample and one of its k nearest minority neighbours,
  `x_new = x_i + lambda (x_j - x_i)`, lambda in [0, 1].
- **Leakage**: resampling before splitting, or before cross-validation, puts synthetic copies of
  evaluation points into training and inflates scores. The imbalanced-learn "common pitfalls" guide
  recommends resampling inside the training fold only, which `imblearn.pipeline.Pipeline` enforces.
- **Evaluation under imbalance**: Saito and Rehmsmeier (PLoS ONE 2015) show precision-recall analysis is
  more informative than ROC when positives are rare. scikit-learn's `average_precision_score` is a
  step-wise sum without interpolation and differs from the trapezoidal area under the PR curve; both are
  reported, AP is primary.
- **Calibration after resampling**: oversampling or class weighting changes the class prior the network
  sees, so its outputs overstate fraud probability. Dal Pozzolo, Caelen, Johnson and Bontempi (IEEE SSCI
  2015, the dataset authors) derive the closed-form prior correction for undersampling; the same odds
  correction applies to SMOTE ratios. van den Goorbergh et al. (JAMIA 2022) show imbalance corrections can
  harm calibration without improving discrimination, which this project tests empirically.
- **Thresholds and costs**: Elkan (IJCAI 2001) gives the cost-sensitive decision rule; the operating
  threshold should come from costs or constraints on validation data, not a default 0.5.
- **Explainability**: SHAP (Lundberg and Lee, NeurIPS 2017). With PCA-anonymised inputs, attributions
  identify which components drive a score, never a business reason.
- **Reference implementation**: TensorFlow tutorial "Classification on imbalanced data" uses this dataset
  with class weights and oversampling and was used to cross-check the training setup.

## Findings so far

See `reports/stratified_comparison.md`, `reports/chronological_comparison.md` and `PROGRESS.md`
for numbers produced by the pipeline. The headline results are summarised in `README.md`.
