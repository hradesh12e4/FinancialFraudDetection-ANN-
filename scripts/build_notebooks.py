"""Generate the six narrative notebooks from code cells that call the `fraud` package.

    uv run python scripts/build_notebooks.py            # write notebooks
    uv run python scripts/build_notebooks.py --execute  # write and execute (embeds outputs)

The notebooks contain no pipeline logic of their own; they read artifacts produced by the modules.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display
from fraud.config import load_config, resolve, FEATURES
cfg = load_config()
FIG = resolve(cfg["paths"]["figures_dir"])
pd.set_option("display.width", 160, "display.max_columns", 40)"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


NOTEBOOKS = {
    "01_eda.ipynb": [
        md("""# 01 Exploratory data analysis
Dataset: ULB / Worldline credit card fraud (Kaggle `mlg-ulb/creditcardfraud`). Figures and the quality
report are produced by `fraud.data.eda`; this notebook runs it and displays the outputs."""),
        code(SETUP),
        code("""print(json.dumps(json.loads(Path(resolve('data/raw/PROVENANCE.json')).read_text()), indent=2))"""),
        code("""from fraud.data import eda
rep = eda.run(cfg)"""),
        md("## Class imbalance\nPredicting every row as legitimate would score about 99.83% accuracy with zero recall, so accuracy is not used."),
        code("""print('fraud rate %:', rep['fraud_rate_pct'], '| legit per fraud:', rep['legit_per_fraud'],
      '| majority-class accuracy %:', rep['majority_class_accuracy_pct'])
display(Image(FIG / 'eda/class_distribution.png'))"""),
        md("## Missing values and duplicates"),
        code("""print('missing values:', rep['missing_values_total'])
pd.Series(rep['duplicates'])"""),
        md("## Amount and time"),
        code("""display(pd.DataFrame(rep['amount']).T if False else pd.Series({k: v for k, v in rep['amount'].items()}))
display(Image(FIG / 'eda/amount_distribution.png'))
display(Image(FIG / 'eda/temporal_analysis.png'))"""),
        md("## Correlation\nV1-V28 are PCA components, so they are mutually uncorrelated by construction."),
        code("""print('max |corr| among V1-V28:', rep['pca_features_max_abs_corr'])
display(Image(FIG / 'eda/correlation_matrix.png'))
display(Image(FIG / 'eda/feature_target_correlation.png'))"""),
        md("## Fraud versus legitimate distributions\nThe component names carry no business meaning; only their distributions are compared."),
        code("""display(Image(FIG / 'eda/feature_distributions.png'))"""),
        md("## Outliers\nExtreme values are kept: they carry most of the fraud signal."),
        code("""print('rows beyond 3xIQR on any feature:', rep['outliers_3iqr_any_feature_rows'],
      '| of which fraud:', rep['outliers_3iqr_any_feature_fraud'])
display(Image(FIG / 'eda/outliers.png'))"""),
    ],
    "02_preprocessing.ipynb": [
        md("""# 02 Preprocessing and splits
Order: validate, deduplicate, split, fit the preprocessor on training rows only, transform validation and
test without refitting. Implemented in `fraud.preprocessing`."""),
        code(SETUP),
        code("""from fraud.preprocessing.prepare import load_prepared
strat = load_prepared(cfg, 'stratified')
chrono = load_prepared(cfg, 'chronological')
pd.DataFrame({s.summary['strategy']: {f'{k}_{m}': s.summary[k][m] for k in ['train','val','test'] for m in ['rows','fraud','fraud_rate_pct']}
              for s in (strat, chrono)})"""),
        md("## The preprocessor was fitted on training rows only"),
        code("""pre = strat.preprocessor
print(pre)
print('fit rows:', pre.n_fit_rows_, '== training rows:', len(strat.y_train))
raw_test = pd.read_csv(strat.out_dir / 'test_raw.csv')
np.testing.assert_allclose(pre.transform(raw_test[FEATURES]), strat.X_test, rtol=1e-6)
print('stored test matrix equals transform(raw test) with the training-fitted preprocessor')"""),
        md("## Chronological split time ranges"),
        code("""pd.DataFrame(chrono.summary['time_ranges_seconds'], index=['min_time_s', 'max_time_s'])"""),
        md("## Transformed feature summary (training split)"),
        code("""pd.DataFrame(strat.X_train, columns=FEATURES).describe().T[['mean','std','min','max']].round(3)"""),
    ],
    "03_smote.ipynb": [
        md("""# 03 SMOTE
SMOTE is applied only to the transformed training split (`fraud.sampling.smote.apply_smote`). The ratio is
chosen by validation average precision; fully balancing is not assumed to be best."""),
        code(SETUP),
        code("""from fraud.preprocessing.prepare import load_prepared
from fraud.sampling.smote import apply_smote
p = load_prepared(cfg, 'stratified')
rows = []
for r in cfg['smote']['ratios']:
    _, y_res, info = apply_smote(p.X_train, p.y_train, r, cfg['smote']['k_neighbors'], cfg['seed'])
    rows.append({'ratio': r, 'legit': info['resampled']['legitimate'], 'fraud_original': info['original']['fraud'],
                 'fraud_after': info['resampled']['fraud'], 'synthetic_added': info['synthetic'], 'k': info['k_neighbors']})
pd.DataFrame(rows)"""),
        md("Compare with the plan's approximations (199,020 legitimate and 344 fraud). After deduplication the training split has 198,277 legitimate and 331 fraud rows, so counts differ slightly."),
        code("""display(Image(FIG / 'stratified/smote_pca.png'))"""),
        md("## Ratio sweep (validation split)"),
        code("""res = json.loads(resolve('experiments/stratified/results.json').read_text())
sw = res['smote_sweep']
pd.DataFrame({r: {'val_AP': v['validation']['average_precision'], 'val_ROC_AUC': v['validation']['roc_auc'],
                  'P@0.5': v['validation']['at_0.5']['precision'], 'R@0.5': v['validation']['at_0.5']['recall'],
                  'P@maxF1': v['validation']['max_f1']['precision'], 'R@maxF1': v['validation']['max_f1']['recall'],
                  'epochs': v['training']['epochs_run'], 'seconds': v['training']['train_seconds']}
              for r, v in sw.items() if isinstance(v, dict)}).T.round(4)"""),
        code("""print('selected ratio:', sw['selected_ratio'], '| by', sw['selection_metric'])
display(Image(FIG / 'stratified/smote_comparison.png'))"""),
        md("With 71 validation frauds, AP differences of about 0.02 between ratios are within sampling noise (see the seed study in notebook 05)."),
    ],
    "04_ann_training.ipynb": [
        md("""# 04 ANN training
Architecture from the plan (`fraud.models.ann.build_ann`). Training loop: `fraud.training.train_ann`
(EarlyStopping on validation PR-AUC with patience 5, ModelCheckpoint, ReduceLROnPlateau, history persisted)."""),
        code(SETUP),
        code("""from fraud.models.ann import build_ann
m = build_ann(cfg)
m.summary()"""),
        md("## Smoke test: 2 epochs on a subsample\nThe full runs are executed by `python -m fraud.training.experiments`; this cell only shows the loop works."),
        code("""from fraud.preprocessing.prepare import load_prepared
from fraud.sampling.smote import apply_smote
from fraud.training.train_ann import train_ann, predict_scores
from fraud.evaluation.metrics import ranking_metrics
import tempfile
p = load_prepared(cfg, 'stratified')
rng = np.random.default_rng(0)
idx = np.concatenate([rng.choice(np.where(p.y_train == 0)[0], 20000, replace=False), np.where(p.y_train == 1)[0]])
Xs, ys, _ = apply_smote(p.X_train[idx], p.y_train[idx], 0.1)
model, info = train_ann(Xs, ys, p.X_val, p.y_val, cfg, Path(tempfile.mkdtemp()), max_epochs=2, verbose=0)
ranking_metrics(p.y_val, predict_scores(model, p.X_val))"""),
        md("## Full training histories"),
        code("""res = json.loads(resolve('experiments/stratified/results.json').read_text())
pd.DataFrame({k: {x: res['experiments'][k]['training'].get(x) for x in ['epochs_run','best_epoch','train_seconds','train_rows','train_fraud']}
              for k in 'CDE'}).T"""),
        code("""display(Image(FIG / 'stratified/training_curves.png'))"""),
    ],
    "05_model_comparison.ipynb": [
        md("""# 05 Model comparison, thresholds and calibration
All choices (SMOTE ratio, thresholds, calibrators) were made on validation data. The test split was scored
once. Brackets are 95% stratified bootstrap intervals."""),
        code(SETUP),
        code("""display(Markdown(resolve('reports/stratified_comparison.md').read_text()))"""),
        code("""display(Image(FIG / 'stratified/pr_roc_curves.png'))
display(Image(FIG / 'stratified/confusion_matrices.png'))"""),
        md("## Threshold optimisation (validation)"),
        code("""res = json.loads(resolve('experiments/stratified/results.json').read_text())
pd.DataFrame(res['experiments']['F']['threshold_strategies_validation']).T"""),
        code("""display(Image(FIG / 'stratified/threshold_sweep.png'))"""),
        md("## Calibration"),
        code("""cal = res['experiments']['F']['calibration']
display(pd.DataFrame(cal['cross_fitted_validation']).T.round(6))
print('selected:', cal['selected'])
display(pd.DataFrame({'test raw': cal['test_raw'], 'test calibrated': cal['test_calibrated']}).T.round(6))
display(Image(FIG / 'stratified/calibration.png'))"""),
        md("## Chronological split (temporal generalisation)"),
        code("""display(Markdown(resolve('reports/chronological_comparison.md').read_text()))
display(Image(FIG / 'chronological/pr_roc_curves.png'))"""),
    ],
    "06_inference.ipynb": [
        md("""# 06 Inference and explanations
Loads the deployed bundle (`models/stratified/F`): model, training-fitted preprocessor, validation threshold and
calibrator. Raw 30-feature rows go in; risk scores, calibrated probabilities and SHAP attributions come out.

V1-V28 are anonymized PCA components. Attributions say which components the model used, not why a
transaction is fraudulent in business terms."""),
        code(SETUP),
        code("""from fraud.inference.bundle import load_bundle
b = load_bundle(resolve('models/stratified/F'))
print(b.id, '| threshold', round(b.threshold, 4), '| calibration', b.calibration_method)
raw = pd.read_csv(resolve('data/processed/stratified/test_raw.csv'))
sample = pd.concat([raw[raw.Class == 1].head(5), raw[raw.Class == 0].head(5)])
s = b.score(sample[FEATURES])
out = sample[['dataset_row', 'Amount', 'Class']].assign(risk_score=s, calibrated=b.calibrate(s), flagged=s >= b.threshold)
out.round(5)"""),
        md("## Latency"),
        code("""import time
x = sample[FEATURES].iloc[:1]
b.score(x)
t = time.perf_counter(); [b.score(x) for _ in range(50)]; print(f'single row incl. preprocessing: {(time.perf_counter()-t)/50*1000:.2f} ms')"""),
        md("## SHAP global importance and case studies"),
        code("""shap_sum = json.loads(resolve('experiments/stratified/shap_F.json').read_text())
print(shap_sum['method']); print(shap_sum['interpretation_note'])
pd.Series(shap_sum['global_mean_abs_shap']).head(12).round(5)"""),
        code("""display(Image(FIG / 'stratified/shap_beeswarm.png'))
display(Image(FIG / 'stratified/shap_importance_by_class.png'))"""),
        code("""for name in ['false_positives_highest_score', 'false_negatives_lowest_score']:
    print(name)
    for c in shap_sum['case_studies'][name]:
        print('  row', c['dataset_row'], 'class', c['true_class'], 'score', round(c['score'], 4),
              '| top:', ', '.join(f"{t['feature']} {t['contribution']:+.3f}" for t in c['top_contributions'][:4]))
for f in ['shap_case_false_positive.png', 'shap_case_false_negative.png']:
    if (FIG / 'stratified' / f).exists(): display(Image(FIG / 'stratified' / f))"""),
        md("## Explaining one new transaction"),
        code("""e = b.explainer().explain(b.transform(sample[FEATURES].iloc[:1]))
pd.DataFrame({'feature': FEATURES, 'value': sample[FEATURES].iloc[0].values, 'shap': e.values[0]}).sort_values('shap', key=abs, ascending=False).head(8)"""),
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    NB.mkdir(exist_ok=True)
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        path = NB / name
        nbf.write(nb, path)
        if a.execute:
            from nbconvert.preprocessors import ExecutePreprocessor

            ep = ExecutePreprocessor(timeout=900, kernel_name="python3")
            ep.preprocess(nb, {"metadata": {"path": str(ROOT)}})
            nbf.write(nb, path)
        print("wrote", path)


if __name__ == "__main__":
    main()
