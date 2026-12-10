"""Exploratory data analysis: figures to docs/figures/eda and a quality report to reports/.

Every number written here is computed from data/raw/creditcard.csv.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud.config import FEATURES, TARGET, load_config, resolve
from fraud.data.validate import check_schema, load_raw

LEGIT_C, FRAUD_C = "#3b6ea5", "#c4453c"


def _save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=140)
    plt.close(fig)


def quality_report(df: pd.DataFrame) -> dict:
    feats = df[FEATURES]
    dup_mask = df.duplicated()
    feat_groups = df.groupby(FEATURES)[TARGET].nunique()
    q1, q3 = feats.quantile(0.25), feats.quantile(0.75)
    iqr = q3 - q1
    outlier = (feats < q1 - 3 * iqr) | (feats > q3 + 3 * iqr)
    by_class = df.groupby(TARGET)
    return {
        "rows": len(df),
        "fraud": int(df[TARGET].sum()),
        "legitimate": int((df[TARGET] == 0).sum()),
        "fraud_rate_pct": round(100 * df[TARGET].mean(), 4),
        "legit_per_fraud": round((df[TARGET] == 0).sum() / df[TARGET].sum(), 1),
        "majority_class_accuracy_pct": round(100 * (1 - df[TARGET].mean()), 3),
        "missing_values_total": int(df.isna().sum().sum()),
        "duplicates": {
            "exact_duplicate_rows_extra_copies": int(dup_mask.sum()),
            "duplicate_extra_copies_fraud": int(df.loc[dup_mask, TARGET].sum()),
            "feature_groups_with_conflicting_labels": int((feat_groups > 1).sum()),
            "rows_after_dedup": int(len(df) - dup_mask.sum()),
            "fraud_after_dedup": int(df.loc[~dup_mask, TARGET].sum()),
        },
        "amount": {
            "zero_amount_rows": int((df.Amount == 0).sum()),
            "zero_amount_fraud": int(df.loc[df.Amount == 0, TARGET].sum()),
            "median_by_class": by_class.Amount.median().round(2).to_dict(),
            "mean_by_class": by_class.Amount.mean().round(2).to_dict(),
            "max_by_class": by_class.Amount.max().round(2).to_dict(),
            "p99": float(df.Amount.quantile(0.99)),
        },
        "time": {
            "span_hours": round(df.Time.max() / 3600, 2),
            "note": "Time is seconds since the first transaction in the file; the dataset covers two days.",
        },
        "outliers_3iqr_rows_per_feature": outlier.sum().astype(int).to_dict(),
        "outliers_3iqr_any_feature_rows": int(outlier.any(axis=1).sum()),
        "outliers_3iqr_any_feature_fraud": int(df.loc[outlier.any(axis=1), TARGET].sum()),
        "pca_features_mean_abs_max": float(df[[f"V{i}" for i in range(1, 29)]].mean().abs().max()),
        "pca_features_max_abs_corr": float(
            np.abs(np.triu(df[[f"V{i}" for i in range(1, 29)]].corr().values, 1)).max()
        ),
    }


def run(cfg: dict) -> dict:
    df = load_raw(resolve(cfg["paths"]["raw_csv"]))
    check_schema(df)
    out = resolve(cfg["paths"]["figures_dir"]) / "eda"
    out.mkdir(parents=True, exist_ok=True)
    rep = quality_report(df)
    fraud, legit = df[df[TARGET] == 1], df[df[TARGET] == 0]

    # 1. Class distribution (linear and log scale)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    counts = df[TARGET].value_counts().sort_index()
    for a, log in zip(ax, [False, True], strict=False):
        a.bar(["Legitimate", "Fraud"], counts.values, color=[LEGIT_C, FRAUD_C])
        if log:
            a.set_yscale("log")
        for i, v in enumerate(counts.values):
            a.text(i, v, f"{v:,}", ha="center", va="bottom")
        a.set_title(f"Class counts ({'log' if log else 'linear'} scale)")
    fig.suptitle(f"Fraud prevalence {rep['fraud_rate_pct']}% ({rep['legit_per_fraud']} legitimate per fraud)")
    _save(fig, out, "class_distribution")

    # 2. Amount distribution
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0, np.log1p(df.Amount.max()), 60)
    ax[0].hist(np.log1p(legit.Amount), bins=bins, density=True, alpha=0.6, color=LEGIT_C, label="Legitimate")
    ax[0].hist(np.log1p(fraud.Amount), bins=bins, density=True, alpha=0.6, color=FRAUD_C, label="Fraud")
    ax[0].set_xlabel("log(1 + Amount)")
    ax[0].set_ylabel("density")
    ax[0].legend()
    ax[0].set_title("Amount distribution by class")
    ax[1].boxplot([legit.Amount, fraud.Amount], showfliers=False)
    ax[1].set_xticks([1, 2], ["Legitimate", "Fraud"])
    ax[1].set_title("Amount (outliers hidden)")
    _save(fig, out, "amount_distribution")

    # 3. Temporal analysis
    hours = (df.Time // 3600).astype(int)
    per_hour = df.groupby(hours)[TARGET].agg(["count", "sum"])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].bar(per_hour.index, per_hour["count"], color=LEGIT_C)
    ax[0].set_ylabel("transactions")
    ax[0].set_title("Transactions per hour since first record (48 h)")
    ax[1].bar(per_hour.index, 100 * per_hour["sum"] / per_hour["count"], color=FRAUD_C)
    ax[1].set_ylabel("fraud rate %")
    ax[1].set_xlabel("hour index")
    _save(fig, out, "temporal_analysis")
    rep["time"]["fraud_rate_pct_by_hour"] = (100 * per_hour["sum"] / per_hour["count"]).round(3).to_dict()

    # 4. Correlation analysis
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Pearson correlation matrix")
    _save(fig, out, "correlation_matrix")

    target_corr = corr[TARGET].drop(TARGET).sort_values()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(target_corr.index, target_corr.values,
           color=[FRAUD_C if v > 0 else LEGIT_C for v in target_corr.values])
    ax.tick_params(axis="x", rotation=90)
    ax.set_title("Correlation of each feature with Class")
    _save(fig, out, "feature_target_correlation")
    rep["feature_target_correlation"] = target_corr.round(4).to_dict()

    # 5. Fraud versus legitimate feature distributions (top 8 by |corr|)
    top = target_corr.abs().sort_values(ascending=False).index[:8]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for a, col in zip(axes.ravel(), top, strict=False):
        lo = min(legit[col].quantile(0.001), fraud[col].quantile(0.02))
        hi = max(legit[col].quantile(0.999), fraud[col].quantile(0.98))
        b = np.linspace(lo, hi, 50)
        a.hist(legit[col], bins=b, density=True, alpha=0.55, color=LEGIT_C, label="Legitimate")
        a.hist(fraud[col], bins=b, density=True, alpha=0.55, color=FRAUD_C, label="Fraud")
        a.set_title(col)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Feature distributions by class (top 8 by |correlation|; x range covers 99.8% of legitimate and 96% of fraud)")
    _save(fig, out, "feature_distributions")

    # 6. Outlier analysis
    s = pd.Series(rep["outliers_3iqr_rows_per_feature"]).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(s.index, s.values, color="#6b7280")
    ax.tick_params(axis="x", rotation=90)
    ax.set_title("Rows beyond 3 x IQR per feature (kept: extreme values carry fraud signal)")
    _save(fig, out, "outliers")

    rdir = resolve("reports")
    rdir.mkdir(exist_ok=True)
    (rdir / "data_quality_report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps({k: rep[k] for k in ["rows", "fraud", "fraud_rate_pct", "duplicates", "amount"]}, indent=2))
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    run(load_config(ap.parse_args().config))


if __name__ == "__main__":
    main()
