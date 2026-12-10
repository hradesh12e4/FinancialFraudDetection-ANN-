"""Validation-based threshold selection. Never call these with test data during model selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def _pr_table(y: np.ndarray, s: np.ndarray):
    p, r, t = precision_recall_curve(y, s)
    # precision_recall_curve returns len(t) + 1 points; drop the final (recall=0) point.
    return p[:-1], r[:-1], t


def max_f1(y: np.ndarray, s: np.ndarray) -> dict:
    p, r, t = _pr_table(y, s)
    f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0)
    i = int(np.argmax(f1))
    return {"strategy": "max_f1", "threshold": float(t[i]), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i])}


def target_recall(y: np.ndarray, s: np.ndarray, recall: float) -> dict:
    """Highest threshold whose recall is at least `recall` (this maximises precision under the constraint)."""
    p, r, t = _pr_table(y, s)
    ok = np.where(r >= recall)[0]
    if len(ok) == 0:
        i = 0
        feasible = False
    else:
        i = int(ok[-1])  # thresholds ascend, recall descends: last feasible index is the highest threshold
        feasible = True
    return {"strategy": "target_recall", "target": recall, "feasible": feasible,
            "threshold": float(t[i]), "precision": float(p[i]), "recall": float(r[i])}


def min_precision(y: np.ndarray, s: np.ndarray, precision: float) -> dict:
    """Maximum recall subject to precision >= `precision`."""
    p, r, t = _pr_table(y, s)
    ok = np.where(p >= precision)[0]
    if len(ok) == 0:
        i, feasible = int(np.argmax(p)), False
    else:
        i, feasible = int(ok[np.argmax(r[ok])]), True
    return {"strategy": "min_precision", "target": precision, "feasible": feasible,
            "threshold": float(t[i]), "precision": float(p[i]), "recall": float(r[i])}


def min_cost(y: np.ndarray, s: np.ndarray, cost_fp: float, cost_fn: float, grid: np.ndarray | None = None) -> dict:
    """Threshold minimising cost_fp * FP + cost_fn * FN on the given data."""
    y = np.asarray(y)
    if grid is None:
        grid = np.unique(np.concatenate([np.quantile(s, np.linspace(0, 1, 2001)), s[y == 1]]))
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    pos_cum = np.concatenate([[0], np.cumsum(y_sorted)])
    n_pos, n = int(y.sum()), len(y)
    k = np.searchsorted(s_sorted, grid, side="left")  # rows with score < threshold are predicted 0
    fn = pos_cum[k]
    fp = (n - k) - (n_pos - fn)
    cost = cost_fp * fp + cost_fn * fn
    i = int(np.argmin(cost))
    return {"strategy": "min_cost", "cost_fp": cost_fp, "cost_fn": cost_fn, "threshold": float(grid[i]),
            "cost": float(cost[i]), "fp": int(fp[i]), "fn": int(fn[i])}


def all_strategies(y: np.ndarray, s: np.ndarray, tcfg: dict) -> dict:
    return {
        "max_f1": max_f1(y, s),
        "target_recall": target_recall(y, s, tcfg["target_recall"]),
        "min_precision": min_precision(y, s, tcfg["min_precision"]),
        "min_cost": min_cost(y, s, tcfg["cost_fp"], tcfg["cost_fn"]),
    }


def sweep(y: np.ndarray, s: np.ndarray, n: int = 199) -> dict:
    """Precision, recall, F1 and alert counts over a threshold grid, for charts."""
    grid = np.linspace(0.005, 0.995, n)
    y = np.asarray(y).astype(bool)
    pred = s[None, :] >= grid[:, None]
    tp = (pred & y).sum(1)
    fp = (pred & ~y).sum(1)
    fn = (~pred & y).sum(1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    rec = tp / max(int(y.sum()), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return {"threshold": grid.round(4).tolist(), "precision": prec.round(5).tolist(), "recall": rec.round(5).tolist(),
            "f1": f1.round(5).tolist(), "fp": fp.tolist(), "fn": fn.tolist()}
