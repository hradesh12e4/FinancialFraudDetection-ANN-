"""Probability calibration for models trained on a shifted class prior (SMOTE or class weights).

Three candidates are compared on validation data by cross-fitting (fit on k-1 folds, score the held-out fold):
* none: raw model score
* prior_shift: analytic correction of the training-prior shift, odds_true = odds_train * w,
  where w = (fraud/legit ratio in real data) / (fraud/legit ratio the model was trained on).
  Needs no fitting (Dal Pozzolo et al. 2015 derive the same correction for undersampling).
* platt: logistic regression on the score logit
* isotonic: isotonic regression on the score

The candidate with the lowest cross-fitted log loss is fitted on the whole validation split.
All calibrators are monotonic non-decreasing, so ranking metrics are essentially unchanged.
"""

from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class ScoreCalibrator:
    def __init__(self, method: str = "none", prior_weight: float = 1.0):
        self.method = method
        self.prior_weight = prior_weight

    def fit(self, s: np.ndarray, y: np.ndarray) -> ScoreCalibrator:
        s = np.asarray(s, dtype=np.float64)
        if self.method == "platt":
            self.model_ = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(s)[:, None], y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
        return self

    def transform(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        if self.method == "none":
            return s
        if self.method == "prior_shift":
            o = np.exp(_logit(s)) * self.prior_weight
            return o / (1 + o)
        if self.method == "platt":
            return self.model_.predict_proba(_logit(s)[:, None])[:, 1]
        if self.method == "isotonic":
            return self.model_.predict(s)
        raise ValueError(self.method)

    def to_dict(self) -> dict:
        d = {"method": self.method, "prior_weight": self.prior_weight}
        if self.method == "platt":
            d.update(coef=float(self.model_.coef_[0, 0]), intercept=float(self.model_.intercept_[0]))
        return d


# Fixed, log-spaced probability bins. Equal-count bins are useless at 0.17% prevalence because almost
# every bin lands in the near-zero region where no fraud occurs.
BIN_EDGES = np.array([0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 + 1e-9])


def _bin_index(p: np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(BIN_EDGES, p, side="right") - 1, 0, len(BIN_EDGES) - 2)


def expected_calibration_error(y: np.ndarray, p: np.ndarray) -> float:
    """ECE over the fixed BIN_EDGES (count-weighted mean |predicted - observed|)."""
    idx = _bin_index(p)
    ece = 0.0
    for b in range(len(BIN_EDGES) - 1):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray) -> dict:
    idx = _bin_index(p)
    out = {"bin_low": [], "bin_high": [], "mean_predicted": [], "fraction_positive": [], "count": [], "positives": []}
    for b in range(len(BIN_EDGES) - 1):
        m = idx == b
        if m.any():
            out["bin_low"].append(float(BIN_EDGES[b]))
            out["bin_high"].append(float(min(BIN_EDGES[b + 1], 1.0)))
            out["mean_predicted"].append(float(p[m].mean()))
            out["fraction_positive"].append(float(y[m].mean()))
            out["count"].append(int(m.sum()))
            out["positives"].append(int(y[m].sum()))
    return out


def calibration_stats(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, EPS, 1 - EPS)
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)),
            "ece": expected_calibration_error(y, p), "mean_predicted": float(p.mean()), "observed_rate": float(np.mean(y))}


def select_calibrator(s_val: np.ndarray, y_val: np.ndarray, prior_weight: float, seed: int = 42, folds: int = 5) -> tuple[ScoreCalibrator, dict]:
    candidates = ["none", "prior_shift", "platt", "isotonic"]
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    results = {}
    for method in candidates:
        oof = np.zeros_like(s_val, dtype=np.float64)
        for tr, te in skf.split(s_val, y_val):
            c = ScoreCalibrator(method, prior_weight).fit(s_val[tr], y_val[tr])
            oof[te] = c.transform(s_val[te])
        results[method] = calibration_stats(y_val, oof)
    best = min(results, key=lambda m: results[m]["log_loss"])
    return ScoreCalibrator(best, prior_weight).fit(s_val, y_val), {"cross_fitted_validation": results, "selected": best}
