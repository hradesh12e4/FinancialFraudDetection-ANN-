"""Evaluation metrics for extreme class imbalance.

PR metrics: `average_precision` is scikit-learn's step-wise AP (no interpolation);
`pr_auc_trapezoid` is the trapezoidal area under the precision-recall curve. They differ;
AP is the primary ranking metric in this project.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def threshold_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if (tp + fp) and (tp + fn) else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "alerts": int(tp + fp),
        "missed_fraud": int(fn),
    }


def ranking_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    p, r, _ = precision_recall_curve(y_true, scores)
    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "pr_auc_trapezoid": float(auc(r, p)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1))),
    }


def full_report(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    return {**ranking_metrics(y_true, scores), **threshold_metrics(y_true, scores, threshold),
            "n": len(y_true), "positives": int(np.sum(y_true))}


def curves(y_true: np.ndarray, scores: np.ndarray, max_points: int = 600) -> dict:
    """Compact PR and ROC curves that keep every point where recall (TPR) changes.

    Under extreme imbalance the informative part of the PR curve has only as many recall steps as there
    are frauds, so uniform down-sampling would erase it. Each recall step keeps its highest-precision point.
    """
    p, r, t = precision_recall_curve(y_true, scores)
    keep = np.r_[True, np.diff(r) != 0] | np.r_[np.diff(r) != 0, True]
    pr_p, pr_r, pr_t = p[keep], r[keep], np.r_[t, 1.0][keep]
    fpr, tpr, t_roc = roc_curve(y_true, scores, drop_intermediate=True)
    if len(fpr) > max_points:
        idx = np.unique(np.r_[np.linspace(0, len(fpr) - 1, max_points).astype(int), np.where(np.diff(tpr, prepend=0) > 0)[0]])
        fpr, tpr, t_roc = fpr[idx], tpr[idx], t_roc[idx]
    rnd = lambda a: np.asarray(a, dtype=float).round(6).tolist()
    return {"pr": {"precision": rnd(pr_p), "recall": rnd(pr_r), "threshold": rnd(np.clip(pr_t, 0, 1))},
            "roc": {"fpr": rnd(fpr), "tpr": rnd(tpr), "threshold": rnd(np.clip(t_roc, 0, 1))}}


def measure_latency(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray, repeats: int = 3) -> dict:
    """Batch throughput and single-row latency (median of repeats), in milliseconds."""
    predict(X[:10])  # warm-up
    batch = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict(X)
        batch.append(time.perf_counter() - t0)
    single = []
    for i in range(min(50, len(X))):
        t0 = time.perf_counter()
        predict(X[i : i + 1])
        single.append(time.perf_counter() - t0)
    b = float(np.median(batch))
    return {
        "batch_rows": len(X),
        "batch_total_ms": round(1000 * b, 2),
        "per_row_in_batch_us": round(1e6 * b / len(X), 3),
        "single_row_ms_median": round(1000 * float(np.median(single)), 3),
    }
