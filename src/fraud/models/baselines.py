"""Classical baselines: logistic regression (no imbalance handling) and random forest (class weights)."""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def logistic_regression(cfg: dict, class_weight=None) -> LogisticRegression:
    p = cfg["baselines"]["logistic_regression"]
    return LogisticRegression(max_iter=p["max_iter"], C=p["C"], class_weight=class_weight, random_state=cfg["seed"])


def random_forest(cfg: dict, class_weight="balanced") -> RandomForestClassifier:
    p = cfg["baselines"]["random_forest"]
    return RandomForestClassifier(
        n_estimators=p["n_estimators"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features=p["max_features"],
        class_weight=class_weight,
        n_jobs=p["n_jobs"],
        random_state=cfg["seed"],
    )
