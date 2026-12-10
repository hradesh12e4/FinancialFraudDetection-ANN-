# Project 2 — Intelligent Financial Fraud Detection Using ANN and SMOTE

## Project overview

| Parameter | Proposed approach |
|---|---|
| Domain | Financial technology |
| Learning type | Supervised binary classification |
| Architecture | Deep artificial neural network (ANN) |
| Special technique | SMOTE and classification threshold optimization |
| Framework | TensorFlow / Keras |
| Dataset | ULB Credit Card Fraud Detection (Kaggle) |
| Difficulty | Intermediate |
| Estimated duration | 2–3 weeks for model work; six-week combined schedule includes app and reporting |
| Final product | Fraud detection dashboard |

## 1. Problem statement

Financial institutions face significant challenges detecting fraudulent transactions because legitimate transactions vastly outnumber fraudulent transactions. Conventional classifiers may favor the majority class and miss fraud. Develop a deep ANN integrated with the Synthetic Minority Over-sampling Technique (SMOTE) to classify financial transactions, optimize decision thresholds, and evaluate the trade-off between false alerts and missed fraud.

## 2. Proposed product

A financial fraud monitoring dashboard that accepts complete transaction feature vectors, produces fraud scores and classifications, and enables review of flagged transactions.

![Dashboard mockup](assets/dashboard_mockup.png)

The displayed transaction IDs, scores, counts and statuses are simulated examples, not measured results. A score is not a calibrated fraud probability unless calibration has been performed.

Core features:

- Individual transaction prediction and bulk CSV analysis.
- Fraud alerts and analyst review queue.
- Adjustable score thresholds.
- Model performance and transaction monitoring visualizations.
- Downloadable fraud reports.

## 3. Dataset research

[Credit Card Fraud Detection — ULB / Worldline on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). The dataset contains transactions by European cardholders across two days in September 2013. Most predictors are PCA-anonymized. [1, 2]

![Dataset imbalance](assets/class_imbalance.png)

| Class | Count | Share |
|---|---:|---:|
| Legitimate | 284,315 | 99.827% |
| Fraud | 492 | 0.173% |
| Total | 284,807 | 100% |

Approximately one fraud per 578 legitimate records. Predicting every transaction as legitimate would give approximately 99.83% accuracy but zero fraud recall; accuracy alone is therefore misleading.

| Feature | Description |
|---|---|
| V1–V28 | Anonymized PCA features |
| Time | Seconds elapsed since first transaction |
| Amount | Transaction amount |
| Class = 0 | Legitimate |
| Class = 1 | Fraud |
| Input dimensions | 30 numerical features |

Retain the 30-feature order and fitted preprocessing artifacts for deployment. The dataset lacks real merchant names, locations, cardholder identities and raw definitions of V1–V28. Simulated metadata must be explicitly labeled. A prediction API needs the complete input vector; amount alone is insufficient.

## 4. SMOTE (Synthetic Minority Over-sampling Technique)

![Conceptual SMOTE illustration](assets/smote_visualization.png)

SMOTE generates synthetic minority samples by interpolating between nearby minority-class data points:

$$x_{new}=x_i+\lambda(x_j-x_i)$$

Here, x_i is an existing fraud sample, x_j is a selected minority-class neighbor and lambda is between 0 and 1.

### SMOTE planning example

![SMOTE ratio](assets/smote_ratio.png)

Using approximate training counts of 199,020 legitimate and 344 fraud records (70% of the full dataset), the following ratios give:

| Minority:majority after SMOTE | Resulting fraud count | Synthetic fraud added |
|---|---:|---:|
| 1:100 (0.01) | 1,990 | 1,646 |
| 1:10 (0.1) | 19,902 | 19,558 |
| 1:2 (0.5) | 99,510 | 99,166 |
| 1:1 (1.0) | 199,020 | 198,676 |

These values are planning approximations; actual split counts will vary. The 1:10 option is a starting experiment, not a guaranteed optimum. Select the ratio using validation performance on the original class distribution.

**Critical leakage prevention:** split first, fit the scaler only on training data, then resample only the training portion. Never apply SMOTE to validation or test data. For cross-validation, place scaling and resampling inside each training fold. [3, 4]

## 5. System architecture

![Fraud detection pipeline](assets/fraud_pipeline.png)

Raw dataset → EDA and split → training scaler and SMOTE → ANN training → threshold tuning on validation → final evaluation on untouched test → model and preprocessing export → prediction API → monitoring dashboard.

## 6. Proposed ANN architecture

![ANN architecture](assets/ann_architecture.png)

| Layer | Units | Activation |
|---|---:|---|
| Input | 30 | — |
| Dense 1 | 128 | ReLU |
| Batch normalization | 128 | — |
| Dropout | 30% | — |
| Dense 2 | 64 | ReLU |
| Batch normalization | 64 | — |
| Dropout | 20% | — |
| Dense 3 | 32 | ReLU |
| Output | 1 | Sigmoid |

### Initial model implementation

```python
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization
from tensorflow.keras.metrics import AUC, Precision, Recall

model = Sequential([
    Input(shape=(30,)),
    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    Dense(64, activation="relu"),
    BatchNormalization(),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        Precision(name="precision"),
        Recall(name="recall"),
        AUC(name="roc_auc"),
        AUC(curve="PR", name="pr_auc")
    ]
)
```

Starting architecture only; it has not been trained or optimized. The explicit Input layer is equivalent to the earlier Dense input_shape specification.

## 7. Step-by-step implementation

| Phase | Implementation |
|---|---|
| 1 | Download `creditcard.csv` |
| 2 | Perform exploratory data analysis |
| 3 | Analyze class imbalance, outliers, missing values and duplicates |
| 4 | Create training, validation and test splits |
| 5 | Fit feature scaling on training data; transform other splits |
| 6 | Apply SMOTE only to training data |
| 7 | Train baseline ANN without SMOTE |
| 8 | Train ANN with SMOTE |
| 9 | Tune classification threshold using validation predictions |
| 10 | Evaluate once on untouched test data |
| 11 | Compare models and generate plots |
| 12 | Export best model, feature schema, threshold and scaler |
| 13 | Build prediction API and monitoring dashboard |

Start with a stratified 70:15:15 split; additionally perform a chronological split for a stronger temporal generalization test. Avoid cross-split duplicates. Use the same held-out test records for all comparisons in a given experiment. If choosing among SMOTE ratios, hyperparameters or models, use validation data rather than test performance.

## 8. Training configuration

| Hyperparameter | Initial value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 256 |
| Maximum epochs | 50 |
| Early stopping patience | 5 epochs |
| Loss | Binary cross-entropy |
| SMOTE neighbors | 5 |
| SMOTE ratios | 0.01, 0.1, 0.5, 1.0 |
| Seed | 42 |
| Split | 70:15:15 |

Track validation PR-AUC and restore the best weights. Evaluate sensitivity to seed and threshold. Oversampling changes the apparent class prior; consider calibration on a separate validation set if a probability interpretation is needed.

## 9. Evaluation and experiments

| Metric | Meaning |
|---|---|
| Recall = TP/(TP+FN) | Fraction of actual fraud detected |
| Precision = TP/(TP+FP) | Fraction of fraud alerts that are correct |
| F1 = 2PR/(P+R) | Harmonic mean of precision and recall |
| PR-AUC | Primary ranking metric under extreme imbalance |
| ROC-AUC | Supplementary threshold-independent metric |
| Confusion matrix | Counts of true/false positives and negatives |

![Confusion matrix](assets/confusion_matrix.png)

Compare the following experiments on identical test records:

| Experiment | Algorithm | Imbalance handling |
|---|---|---|
| A | Logistic regression | None |
| B | Random forest | Class weights |
| C | ANN | None |
| D | ANN | Class weights |
| E | ANN | SMOTE |
| F | ANN | SMOTE + threshold optimization |

Report threshold, false-positive rate, missed fraud count, precision, recall, F1, PR-AUC and ROC-AUC. For PR metrics, specify whether using average precision or trapezoidal/interpolated PR-AUC; they are not identical. The TensorFlow tutorial demonstrates related imbalanced classification methods on this same dataset. [2]

## 10. Technology stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Deep learning | TensorFlow, Keras |
| SMOTE | Imbalanced-learn |
| Preprocessing | NumPy, Pandas, Scikit-learn |
| Visualization | Matplotlib, Plotly |
| Explainability | SHAP (optional) |
| Backend | FastAPI |
| Frontend | React, Tailwind CSS |
| Database | SQLite or Supabase |
| Model storage | Keras `.keras` file |
| Development | Jupyter Notebook |

Explainability is limited by PCA-anonymized input features; avoid claiming a specific business cause from SHAP values on V1–V28.

## 11. Official implementation resources

1. [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — original ULB dataset.
2. [TensorFlow classification on imbalanced data](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) — complete ANN reference.
3. [Imbalanced-learn SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html) — oversampling parameters.
4. [Imbalanced-learn common pitfalls and data leakage](https://imbalanced-learn.org/stable/common_pitfalls.html) — leakage-free resampling.
5. [Scikit-learn average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) — evaluation.
6. [Keras model saving](https://keras.io/guides/serialization_and_saving/) — model export.

## 12. Six-week combined development schedule

![Combined schedule](assets/combined_timeline.png)

| Week | Fraud project milestone |
|---|---|
| 1 | Dataset collection and EDA |
| 2 | SMOTE and baseline/optimized ANN training |
| 3 | Model evaluation and threshold optimization |
| 4 | Fraud prediction API and dashboard |
| 5–6 | Integration testing, project report and presentation |

## 13. Hardware requirements

MacBook Air M5, 16 GB unified memory: preprocessing, ANN training and frontend/backend development are suitable tasks for local execution. A cloud GPU is optional. Test TensorFlow installation and memory consumption; the full synthetic 1:1 training dataset is significantly larger. Training runtime is not yet measured.

## 14. Suggested notebook structure

```text
01_eda.ipynb
02_preprocessing.ipynb
03_smote.ipynb
04_ann_training.ipynb
05_model_comparison.ipynb
06_inference.ipynb
```

## 15. Final deliverables

- [ ] Problem statement and literature review
- [ ] Dataset collection and preprocessing scripts
- [ ] Jupyter notebooks with complete implementation
- [ ] Baseline and optimized trained models
- [ ] Comparative evaluation
- [ ] FastAPI backend
- [ ] Interactive React frontend
- [ ] GitHub repository and README
- [ ] Architecture and data flow diagrams
- [ ] Final report and presentation

## 16. Project positioning and limitations

Planning assessment (subjective): technical complexity 7/10, research potential 7/10, learning opportunities 8/10, ease of implementation 9/10, resume value 8/10, computational feasibility 10/10. Build this project first to establish the full ML workflow, then tackle the more research-intensive translation project. Prioritize training and comparison before frontend development.

This is a research prototype using historical, anonymized data, not a production banking fraud detection system. The dataset covers a narrow period and cannot establish generalization to present-day payment systems. All dashboard numbers are illustrative; no model scores are claimed before training and evaluation. Do not infer real merchant or customer attributes from anonymous features.

### Asset notes

All linked diagrams, charts and interface previews are original reconstructions of the earlier response, included as PNG and SVG. Graphviz DOT source is provided for the workflow diagram. The interactive SMOTE ratio selector is preserved as a static comparison table and illustrative chart, not a live widget. Web sources are linked; no third-party web images were displayed in the earlier answer.

The original user-provided problem statement screenshot is also included as `assets/original_problem_statements.png` for context.
