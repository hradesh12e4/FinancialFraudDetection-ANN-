"""SHAP explanations for any model in a bundle.

Method: shap.PermutationExplainer over the model's score function with an independent masker drawn from
training rows. It is model-agnostic (works for the Keras ANN and the scikit-learn baselines) and its
attributions add up exactly: base_value + sum(shap_values) = model score.

Interpretation limits: V1-V28 are anonymized PCA components released by the data owner. A large SHAP value
for V14 says the model relied on that component; it says nothing about a business cause (merchant, location,
customer behaviour), because the original variables and the PCA loadings are not public.

Usage:
    uv run python -m fraud.explainability.shap_explain --strategy stratified --model F
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

from fraud.config import FEATURES, load_config, resolve

PCA_NOTE = ("V1-V28 are anonymized PCA components; attributions show which components the model relied on, "
            "not real-world causes.")


class ShapExplainer:
    def __init__(self, predict_fn, background: np.ndarray, seed: int = 42):
        self.predict_fn = predict_fn
        self.background = background
        masker = shap.maskers.Independent(background, max_samples=len(background))
        self._explainer = shap.PermutationExplainer(predict_fn, masker, feature_names=FEATURES, seed=seed)

    def explain(self, X: np.ndarray, max_evals: int | None = None) -> shap.Explanation:
        return self._explainer(X, max_evals=max_evals or 2 * X.shape[1] + 1, silent=True)


def background_sample(X_train: np.ndarray, y_train: np.ndarray, n: int = 100, seed: int = 42) -> np.ndarray:
    """Random training rows (natural class mix) used as the 'absent feature' reference distribution."""
    rng = np.random.default_rng(seed)
    return X_train[rng.choice(len(X_train), n, replace=False)]


def top_contributions(values: np.ndarray, raw_row: np.ndarray, k: int = 10) -> list[dict]:
    order = np.argsort(-np.abs(values))[:k]
    return [{"feature": FEATURES[i], "value": float(raw_row[i]), "contribution": float(values[i]),
             "anonymized_pca": FEATURES[i].startswith("V")} for i in order]


def run(cfg: dict, strategy: str = "stratified", model_exp: str = "F", n_legit: int = 400) -> dict:
    from fraud.inference.bundle import load_bundle
    from fraud.preprocessing.prepare import load_prepared

    b = load_bundle(resolve(cfg["paths"]["models_dir"]) / strategy / model_exp)
    p = load_prepared(cfg, strategy)
    import pandas as pd

    raw_test = pd.read_csv(p.out_dir / "test_raw.csv")
    bg = background_sample(p.X_train, p.y_train, 100, cfg["seed"])
    np.save(b.path / "shap_background.npy", bg)
    exp = ShapExplainer(b.score_transformed, bg, cfg["seed"])

    rng = np.random.default_rng(cfg["seed"])
    fraud_idx = np.where(p.y_test == 1)[0]
    # Every test false positive is included so the FP case study always exists; the rest of the
    # legitimate rows are a random sample.
    all_scores = b.score_transformed(p.X_test)
    fp_idx = np.where((p.y_test == 0) & (all_scores >= b.threshold))[0]
    pool = np.setdiff1d(np.where(p.y_test == 0)[0], fp_idx)
    legit_idx = np.concatenate([fp_idx, rng.choice(pool, max(n_legit - len(fp_idx), 0), replace=False)])
    idx = np.concatenate([fraud_idx, legit_idx])
    sv = exp.explain(p.X_test[idx])
    scores = b.score_transformed(p.X_test[idx])
    y = p.y_test[idx]
    flagged = scores >= b.threshold
    vals = sv.values

    fig_dir = resolve(cfg["paths"]["figures_dir"]) / strategy
    fig_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_test[FEATURES].to_numpy()[idx]
    disp = shap.Explanation(values=vals, base_values=sv.base_values, data=raw, feature_names=FEATURES)

    plt.figure()
    shap.plots.beeswarm(disp, max_display=15, show=False)
    plt.title(f"SHAP values, model {model_exp} (all {len(fraud_idx)} test frauds, all {len(fp_idx)} false positives,"
              f" {len(legit_idx) - len(fp_idx)} random legitimate)", fontsize=9)
    plt.gcf().text(0.01, 0.005, PCA_NOTE, fontsize=6.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_beeswarm.png", dpi=140)
    plt.close("all")

    mean_abs = {
        "fraud": np.abs(vals[y == 1]).mean(0),
        "legitimate": np.abs(vals[y == 0]).mean(0),
        "all": np.abs(vals).mean(0),
    }
    order = np.argsort(-mean_abs["all"])[:15]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    yy = np.arange(len(order))
    ax.barh(yy - 0.2, mean_abs["fraud"][order], 0.4, color="#c4453c", label="actual fraud")
    ax.barh(yy + 0.2, mean_abs["legitimate"][order], 0.4, color="#3b6ea5", label="legitimate")
    ax.set_yticks(yy, [FEATURES[i] for i in order])
    ax.invert_yaxis()
    ax.set(xlabel="mean |SHAP| (score units)", title="Global importance by true class")
    ax.legend()
    _note(fig)
    fig.tight_layout()
    fig.savefig(fig_dir / "shap_importance_by_class.png", dpi=140)
    plt.close(fig)

    def cases(mask, n=3, by=None):
        ids = np.where(mask)[0]
        if by is not None and len(ids):
            ids = ids[np.argsort(by[ids])]
        out = []
        for i in ids[:n]:
            out.append({"dataset_row": int(raw_test["dataset_row"].iloc[idx[i]]), "true_class": int(y[i]),
                        "score": float(scores[i]), "threshold": b.threshold, "flagged": bool(flagged[i]),
                        "base_value": float(np.atleast_1d(sv.base_values)[i] if np.ndim(sv.base_values) else sv.base_values),
                        "top_contributions": top_contributions(vals[i], raw[i], 8)})
        return out

    studies = {
        "true_positives_most_confident": cases(flagged & (y == 1), by=-scores),
        "false_positives_highest_score": cases(flagged & (y == 0), by=-scores),
        "false_negatives_lowest_score": cases(~flagged & (y == 1), by=scores),
        "false_negatives_count_in_sample": int((~flagged & (y == 1)).sum()),
        "false_positives_count_in_sample": int((flagged & (y == 0)).sum()),
    }
    for name, key in [("false_negative", "false_negatives_lowest_score"), ("false_positive", "false_positives_highest_score")]:
        if studies[key]:
            c = studies[key][0]
            j = int(np.where(raw_test["dataset_row"].to_numpy()[idx] == c["dataset_row"])[0][0])
            plt.figure()
            shap.plots.waterfall(disp[j], max_display=12, show=False)
            plt.title(f"{name.replace('_', ' ')} case: dataset row {c['dataset_row']}, score {c['score']:.4f}", fontsize=9)
            plt.tight_layout()
            plt.savefig(fig_dir / f"shap_case_{name}.png", dpi=140)
            plt.close("all")

    summary = {
        "model": f"{strategy}-{model_exp}", "method": "shap.PermutationExplainer, Independent masker, 100 training rows",
        "explained_rows": {"fraud": len(fraud_idx), "legitimate": int(n_legit)},
        "sample_note": "Sample is enriched with all test frauds and all test false positives, so it does not reflect the real class mix.",
        "interpretation_note": PCA_NOTE,
        "global_mean_abs_shap": {FEATURES[i]: float(mean_abs["all"][i]) for i in np.argsort(-mean_abs["all"])},
        "mean_abs_shap_fraud": {FEATURES[i]: float(mean_abs["fraud"][i]) for i in np.argsort(-mean_abs["fraud"])},
        "mean_abs_shap_legitimate": {FEATURES[i]: float(mean_abs["legitimate"][i]) for i in np.argsort(-mean_abs["legitimate"])},
        "additivity_max_error": float(np.max(np.abs(vals.sum(1) + np.ravel(sv.base_values) - scores))),
        "case_studies": studies,
    }
    out = resolve(cfg["paths"]["experiments_dir"]) / strategy / f"shap_{model_exp}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ["explained_rows", "additivity_max_error"]}
                     | {"top5": list(summary["global_mean_abs_shap"])[:5]}, indent=2))
    return summary


def _note(fig):
    fig.text(0.01, 0.005, PCA_NOTE, fontsize=6.5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--strategy", default="stratified")
    ap.add_argument("--model", default="F")
    a = ap.parse_args()
    run(load_config(a.config), a.strategy, a.model)


if __name__ == "__main__":
    main()


__all__ = ["PCA_NOTE", "Path", "ShapExplainer", "background_sample", "top_contributions"]
