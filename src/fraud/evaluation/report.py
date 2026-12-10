"""Figures and tables from a finished experiment run (experiments/<strategy>/results.json + scores.npz).

Outputs:
  docs/figures/<strategy>/*.png
  reports/<strategy>_comparison.md and .csv  (test metrics with 95% bootstrap intervals)
  experiments/<strategy>/bootstrap.json
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from fraud.config import load_config, resolve
from fraud.preprocessing.prepare import load_prepared
from fraud.sampling.smote import apply_smote

COLORS = {"A": "#6b7280", "B": "#8b6f47", "C": "#3b6ea5", "D": "#2f8f83", "E": "#c4453c", "F": "#7a2e8a"}


def bootstrap(y, s, thr, n=1000, seed=0) -> dict:
    """Stratified bootstrap of the test set: resample frauds and legitimate rows separately."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    ap, rec, prec, f1 = [], [], [], []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yy, ss = y[idx], s[idx]
        pred = ss >= thr
        tp = int((pred & (yy == 1)).sum())
        fp = int((pred & (yy == 0)).sum())
        r = tp / len(pos)
        p = tp / (tp + fp) if tp + fp else 0.0
        ap.append(average_precision_score(yy, ss))
        rec.append(r)
        prec.append(p)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"average_precision": ci(ap), "recall": ci(rec), "precision": ci(prec), "f1": ci(f1), "n_boot": n}


def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run(cfg: dict, strategy: str) -> None:
    exp_dir = resolve(cfg["paths"]["experiments_dir"]) / strategy
    res = json.loads((exp_dir / "results.json").read_text())
    sc = np.load(exp_dir / "scores.npz")
    fig_dir = resolve(cfg["paths"]["figures_dir"]) / strategy
    E = res["experiments"]
    y_test = sc["y_test"]

    # ---- Comparison table with bootstrap CIs ---------------------------------------------
    boots, rows = {}, []
    for k, r in E.items():
        b = bootstrap(y_test, sc[f"test_{k}"], r["threshold"])
        boots[k] = b
        t = r["test"]
        rows.append({
            "Exp": k, "Model": r["algorithm"], "Imbalance handling": r["imbalance_handling"],
            "Threshold": round(r["threshold"], 4),
            "Precision": f"{t['precision']:.3f} [{b['precision'][0]:.2f}, {b['precision'][1]:.2f}]",
            "Recall": f"{t['recall']:.3f} [{b['recall'][0]:.2f}, {b['recall'][1]:.2f}]",
            "F1": f"{t['f1']:.3f}",
            "AP": f"{t['average_precision']:.3f} [{b['average_precision'][0]:.2f}, {b['average_precision'][1]:.2f}]",
            "PR-AUC (trap.)": f"{t['pr_auc_trapezoid']:.3f}",
            "ROC-AUC": f"{t['roc_auc']:.4f}",
            "MCC": f"{t['mcc']:.3f}",
            "FPR": f"{t['fpr']:.5f}",
            "FNR": f"{t['fnr']:.3f}",
            "TP/FP/FN": f"{t['confusion_matrix']['tp']}/{t['confusion_matrix']['fp']}/{t['confusion_matrix']['fn']}",
            "Latency 1 row (ms)": r["latency"]["single_row_ms_median"],
            "Per row in batch (us)": r["latency"]["per_row_in_batch_us"],
        })
    df = pd.DataFrame(rows)
    rdir = resolve("reports")
    rdir.mkdir(exist_ok=True)
    df.to_csv(rdir / f"{strategy}_comparison.csv", index=False)
    md = [f"# Model comparison ({strategy} split, untouched test set)", "",
          (f"Test rows: {len(y_test):,}; fraud: {int(y_test.sum())}. Brackets: 95% stratified bootstrap interval "
          f"({boots['A']['n_boot']} resamples). AP = average precision (step-wise). Thresholds for A-E are 0.5; "
          "F uses the validation max-F1 threshold."), "", df.to_markdown(index=False), "",
          "## Same models, threshold tuned on validation (max F1)", "",
          "| Exp | Threshold | Precision | Recall | F1 | FP | FN |", "|---|---|---|---|---|---|---|"]
    for k, r in E.items():
        t = r["test_at_validation_max_f1_threshold"]
        md.append(f"| {k} | {t['threshold']:.4f} | {t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | "
                  f"{t['confusion_matrix']['fp']} | {t['confusion_matrix']['fn']} |")
    if res.get("seed_sensitivity"):
        sdf = pd.DataFrame(res["seed_sensitivity"])
        md += ["", "## Seed sensitivity (ANN variants; threshold = validation max-F1 per run)", "",
               "| Variant | Seed | Val AP | Test AP | Threshold | Test P | Test R |", "|---|---|---|---|---|---|---|"]
        for s in res["seed_sensitivity"]:
            t = s["test_at_threshold"]
            md.append(f"| {s['variant']} | {s['seed']} | {s['val_ap']:.4f} | {s['test_ap']:.4f} | {s['threshold']:.4f} | "
                      f"{t['precision']:.3f} | {t['recall']:.3f} |")
        g = sdf.groupby("variant")[["val_ap", "test_ap"]].agg(["mean", "std"]).round(4)
        md += ["", "Mean and standard deviation across seeds:", "", g.to_markdown()]
    cv = res["cv_fold_resampling"]
    md += ["", f"## Leakage-free CV demo\n\n{cv['model']}, ratio {cv['ratio']}: fold AP mean {cv['mean']:.4f} (sd {cv['std']:.4f})."]
    (rdir / f"{strategy}_comparison.md").write_text("\n".join(md) + "\n")
    (exp_dir / "bootstrap.json").write_text(json.dumps(boots, indent=2))

    # ---- PR and ROC curves ---------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for k, r in E.items():
        if k == "F":
            continue  # same curve as E
        c = r["curves_test"]
        lab = f"{k}: {r['algorithm']} ({r['imbalance_handling']})"
        ax[0].plot(c["pr"]["recall"], c["pr"]["precision"], color=COLORS[k], label=f"{lab} AP={r['test']['average_precision']:.3f}")
        ax[1].plot(c["roc"]["fpr"], c["roc"]["tpr"], color=COLORS[k], label=f"{lab} AUC={r['test']['roc_auc']:.3f}")
    for k in ("E", "F"):
        t = E[k]["test"]
        ax[0].scatter([t["recall"]], [t["precision"]], color=COLORS[k], zorder=5, s=40,
                      label=f"{k} operating point (thr={t['threshold']:.3f})")
    ax[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)", ylim=(0, 1.02))
    ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test, log x)", xscale="log", xlim=(1e-5, 1))
    ax[0].legend(fontsize=7, loc="lower left")
    ax[1].legend(fontsize=7, loc="lower right")
    _save(fig, fig_dir / "pr_roc_curves.png")

    # ---- Confusion matrices --------------------------------------------------------------
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
    for a, (k, r) in zip(axes, E.items(), strict=False):
        cm = r["test"]["confusion_matrix"]
        m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        a.imshow(np.log1p(m), cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{m[i, j]:,}", ha="center", va="center", color="black" if m[i, j] < 1000 else "white")
        a.set_xticks([0, 1], ["Pred legit", "Pred fraud"], fontsize=7)
        a.set_yticks([0, 1], ["Legit", "Fraud"], fontsize=7)
        a.set_title(f"{k}: thr={r['threshold']:.3f}", fontsize=9)
    _save(fig, fig_dir / "confusion_matrices.png")

    # ---- Threshold vs performance (validation, model F) -----------------------------------
    sw = res["threshold_sweep_validation_F"]
    strat = E["F"]["threshold_strategies_validation"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(sw["threshold"], sw["precision"], label="precision", color="#3b6ea5")
    ax.plot(sw["threshold"], sw["recall"], label="recall", color="#c4453c")
    ax.plot(sw["threshold"], sw["f1"], label="F1", color="#111827")
    for name, st in strat.items():
        ax.axvline(st["threshold"], ls="--", lw=0.8, color="#9ca3af")
        ax.text(st["threshold"], 0.02, name, rotation=90, fontsize=7, va="bottom")
    ax.set(xlabel="threshold on ANN score", ylabel="metric", title="Validation threshold sweep (ANN + SMOTE)", ylim=(0, 1.02))
    ax.legend()
    _save(fig, fig_dir / "threshold_sweep.png")

    # ---- Training loss curves ------------------------------------------------------------
    runs = exp_dir / "runs"
    sel = f"smote_{res['smote_sweep']['selected_ratio']:g}"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for a, (name, d) in zip(axes, [("C: ANN plain", "C_ann_plain"), ("D: ANN class weights", "D_ann_class_weight"), (f"E/F: ANN SMOTE {sel}", sel)], strict=False):
        h = json.loads((runs / d / "history.json").read_text())["history"]
        a.plot(h["loss"], label="train loss")
        a.plot(h["val_loss"], label="val loss")
        a2 = a.twinx()
        a2.plot(h["val_pr_auc"], color="#7a2e8a", ls=":", label="val PR-AUC")
        a2.set_ylim(0, 1)
        a.set_title(name)
        a.set_xlabel("epoch")
        a.legend(loc="upper right", fontsize=7)
        a2.legend(loc="lower right", fontsize=7)
    _save(fig, fig_dir / "training_curves.png")

    # ---- SMOTE comparison ----------------------------------------------------------------
    sw = res["smote_sweep"]
    ratios = [r for r in cfg["smote"]["ratios"] if str(r) in sw]
    v = [sw[str(r)]["validation"] for r in ratios]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(ratios))
    ax[0].bar(x - 0.2, [s["smote"]["original"]["fraud"] for s in (sw[str(r)] for r in ratios)], 0.4, label="original fraud", color="#3b6ea5")
    ax[0].bar(x + 0.2, [sw[str(r)]["smote"]["synthetic"] for r in ratios], 0.4, label="synthetic fraud", color="#c4453c")
    ax[0].set_yscale("log")
    ax[0].set_xticks(x, [str(r) for r in ratios])
    ax[0].set(title="Training fraud rows by SMOTE ratio", xlabel="minority:majority ratio")
    ax[0].legend()
    ax[1].plot(x, [s["average_precision"] for s in v], "o-", label="AP")
    ax[1].plot(x, [s["roc_auc"] for s in v], "s-", label="ROC-AUC")
    ax[1].set_xticks(x, [str(r) for r in ratios])
    ax[1].set(title="Validation ranking metrics", ylim=(0.5, 1.01))
    ax[1].legend()
    ax[2].plot(x, [s["at_0.5"]["precision"] for s in v], "o-", color="#3b6ea5", label="precision @0.5")
    ax[2].plot(x, [s["at_0.5"]["recall"] for s in v], "o-", color="#c4453c", label="recall @0.5")
    ax[2].plot(x, [s["max_f1"]["precision"] for s in v], "o--", color="#3b6ea5", alpha=0.6, label="precision @max-F1 thr")
    ax[2].plot(x, [s["max_f1"]["recall"] for s in v], "o--", color="#c4453c", alpha=0.6, label="recall @max-F1 thr")
    ax[2].set_xticks(x, [str(r) for r in ratios])
    ax[2].set(title="Validation precision / recall", ylim=(0, 1.02))
    ax[2].legend(fontsize=7)
    _save(fig, fig_dir / "smote_comparison.png")

    # ---- Calibration ---------------------------------------------------------------------
    cal = E["F"]["calibration"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for key, lab, c in [("reliability_test_raw", "raw ANN score", "#c4453c"),
                        ("reliability_test_calibrated", f"calibrated ({cal['selected']})", "#3b6ea5")]:
        rc = cal[key]
        ax[0].plot(rc["mean_predicted"], rc["fraction_positive"], "o-", color=c, label=lab)
        for xm, yo, n, k in zip(rc["mean_predicted"], rc["fraction_positive"], rc["count"], rc["positives"], strict=False):
            ax[0].annotate(f"{k}/{n}", (xm, yo), fontsize=6, color=c, xytext=(3, 3), textcoords="offset points")
    ax[0].plot([0, 1], [0, 1], "k:", lw=0.8)
    ax[0].set(xlabel="mean predicted (bin)", ylabel="observed fraud rate (bin)",
              title="Reliability on test (fixed bins; labels = frauds/rows)", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    ax[0].legend(loc="upper left")
    names = list(cal["cross_fitted_validation"].keys())
    ll = [cal["cross_fitted_validation"][n]["log_loss"] for n in names]
    ax[1].bar(names, ll, color=["#3b6ea5" if n == cal["selected"] else "#9ca3af" for n in names])
    ax[1].set(title="Calibrator choice: cross-fitted validation log loss (lower is better)", ylabel="log loss")
    for i, v in enumerate(ll):
        ax[1].text(i, v, f"{v:.5f}", ha="center", va="bottom", fontsize=8)
    _save(fig, fig_dir / "calibration.png")
    print(df.to_string(index=False))


def smote_pca_figure(cfg: dict, strategy: str = "stratified", n_legit: int = 4000) -> None:
    """2-D PCA view of real fraud, synthetic fraud and a legitimate subsample (training split only)."""
    p = load_prepared(cfg, strategy)
    rng = np.random.default_rng(cfg["seed"])
    fig_dir = resolve(cfg["paths"]["figures_dir"]) / strategy
    ratios = cfg["smote"]["ratios"]
    pca = PCA(2, random_state=cfg["seed"]).fit(p.X_train)
    legit = p.X_train[rng.choice(np.where(p.y_train == 0)[0], n_legit, replace=False)]
    fraud = p.X_train[p.y_train == 1]
    fig, axes = plt.subplots(1, len(ratios) + 1, figsize=(4.2 * (len(ratios) + 1), 4), sharex=True, sharey=True)
    L, F = pca.transform(legit), pca.transform(fraud)
    for a in axes:
        a.scatter(L[:, 0], L[:, 1], s=3, alpha=0.25, color="#3b6ea5", label=f"legitimate (sample of {n_legit:,})")
    axes[0].scatter(F[:, 0], F[:, 1], s=8, color="#c4453c", label=f"real fraud ({len(F)})")
    axes[0].set_title("Original training data")
    counts = {}
    for a, r in zip(axes[1:], ratios, strict=False):
        Xr, _yr, info = apply_smote(p.X_train, p.y_train, r, cfg["smote"]["k_neighbors"], cfg["seed"])
        syn = Xr[len(p.X_train):]
        show = syn[rng.choice(len(syn), min(3000, len(syn)), replace=False)]
        S = pca.transform(show)
        a.scatter(S[:, 0], S[:, 1], s=3, alpha=0.35, color="#f2a541", label=f"synthetic (shown {len(show):,} of {len(syn):,})")
        a.scatter(F[:, 0], F[:, 1], s=8, color="#c4453c", label="real fraud")
        a.set_title(f"SMOTE ratio {r}")
        counts[str(r)] = info
    for a in axes:
        a.legend(fontsize=6, loc="lower left", markerscale=2)
        a.set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    fig.suptitle(f"PCA of preprocessed training features (explained variance {pca.explained_variance_ratio_.sum():.1%})")
    _save(fig, fig_dir / "smote_pca.png")
    (resolve(cfg["paths"]["evaluation_dir"]) / f"smote_counts_{strategy}.json").write_text(json.dumps(counts, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--strategy", default="stratified")
    a = ap.parse_args()
    cfg = load_config(a.config)
    run(cfg, a.strategy)
    smote_pca_figure(cfg, a.strategy)


if __name__ == "__main__":
    main()
