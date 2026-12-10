"""Leakage-resistant preprocessing.

Order of operations (enforced by `prepare_splits`):
1. validate raw data, 2. drop exact duplicates, 3. split into train/val/test,
4. fit the transformer on the training split only, 5. transform val/test without refitting.
Resampling (SMOTE) happens later and only on the transformed training split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

from fraud.config import FEATURES, TARGET

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]


def _scaler(kind: str):
    return RobustScaler() if kind == "robust" else StandardScaler()


class FraudPreprocessor(BaseEstimator, TransformerMixin):
    """Column-wise transformer with a fixed 30-feature input order.

    Amount: optional log1p, then scaling. Time and V1..V28: scaling.
    Output columns keep the FEATURES order so explanations map one-to-one to inputs.
    Values are clipped to +-clip after scaling to bound the influence of extreme PCA values.
    """

    def __init__(self, scaler: str = "robust", log_amount: bool = True, clip: float | None = 20.0):
        self.scaler = scaler
        self.log_amount = log_amount
        self.clip = clip

    def _as_frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in FEATURES if c not in X.columns]
            if missing:
                raise ValueError(f"missing feature columns: {missing}")
            return X[FEATURES].astype(np.float64)
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(FEATURES):
            raise ValueError(f"expected shape (n, {len(FEATURES)}), got {X.shape}")
        return pd.DataFrame(X, columns=FEATURES)

    def fit(self, X, y=None):
        df = self._as_frame(X)
        amount_steps = [("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if self.log_amount else []
        amount_steps.append(("scale", _scaler(self.scaler)))
        self.ct_ = ColumnTransformer(
            [
                ("time", _scaler(self.scaler), ["Time"]),
                ("pca", _scaler(self.scaler), PCA_FEATURES),
                ("amount", Pipeline(amount_steps), ["Amount"]),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.ct_.fit(df)
        self.n_fit_rows_ = len(df)
        self.feature_names_in_ = np.array(FEATURES)
        return self

    def transform(self, X):
        check_is_fitted(self, "ct_")
        out = self.ct_.transform(self._as_frame(X)).astype(np.float32)
        if self.clip is not None:
            np.clip(out, -self.clip, self.clip, out=out)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURES)


@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray
    strategy: str

    def summary(self) -> dict:
        def s(y):
            return {"rows": len(y), "fraud": int(y.sum()), "fraud_rate_pct": round(100 * float(y.mean()), 4)}

        return {"strategy": self.strategy, "train": s(self.y_train), "val": s(self.y_val), "test": s(self.y_test)}


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows, keeping the first occurrence and the original row index."""
    return df[~df.duplicated(keep="first")]


def split_indices(df: pd.DataFrame, strategy: str, train: float, val: float, test: float, seed: int):
    from sklearn.model_selection import train_test_split

    assert abs(train + val + test - 1.0) < 1e-9, "split fractions must sum to 1"
    idx = df.index.to_numpy()
    y = df[TARGET].to_numpy()
    if strategy == "stratified":
        i_train, i_rest, _, y_rest = train_test_split(idx, y, train_size=train, stratify=y, random_state=seed)
        i_val, i_test = train_test_split(
            i_rest, train_size=val / (val + test), stratify=y_rest, random_state=seed
        )
    elif strategy == "chronological":
        order = df.sort_values("Time", kind="stable").index.to_numpy()
        n = len(order)
        n_tr, n_va = round(train * n), round(val * n)
        i_train, i_val, i_test = order[:n_tr], order[n_tr : n_tr + n_va], order[n_tr + n_va :]
    else:
        raise ValueError(f"unknown split strategy {strategy!r}")
    return np.sort(i_train), np.sort(i_val), np.sort(i_test)


def make_splits(df: pd.DataFrame, cfg: dict, strategy: str | None = None) -> SplitData:
    pcfg, scfg = cfg["preprocessing"], cfg["split"]
    strategy = strategy or scfg["strategy"]
    if pcfg.get("drop_duplicates", True):
        df = deduplicate(df)
    i_tr, i_va, i_te = split_indices(df, strategy, scfg["train"], scfg["val"], scfg["test"], cfg["seed"])
    assert not (set(i_tr) & set(i_va) or set(i_tr) & set(i_te) or set(i_va) & set(i_te)), "split overlap"
    get = lambda i: (df.loc[i, FEATURES], df.loc[i, TARGET].to_numpy())
    (Xtr, ytr), (Xva, yva), (Xte, yte) = get(i_tr), get(i_va), get(i_te)
    return SplitData(Xtr, ytr, Xva, yva, Xte, yte, i_tr, i_va, i_te, strategy)


def build_preprocessor(cfg: dict) -> FraudPreprocessor:
    p = cfg["preprocessing"]
    return FraudPreprocessor(scaler=p.get("scaler", "robust"), log_amount=p.get("log_amount", True), clip=p.get("clip", 20.0))
