"""SMOTE utilities. Only ever called on (already transformed) training data."""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE


def effective_k(n_minority: int, k: int) -> int:
    """SMOTE needs k < n_minority; shrink k when the minority class is tiny (for example inside CV folds)."""
    if n_minority < 2:
        raise ValueError("SMOTE needs at least 2 minority samples")
    return max(1, min(k, n_minority - 1))


def apply_smote(X: np.ndarray, y: np.ndarray, ratio: float, k_neighbors: int = 5, seed: int = 42):
    """Oversample the minority class to `ratio` = n_minority / n_majority after resampling.

    Returns X_res, y_res, info. The original rows come first in imblearn's output, followed by
    synthetic rows, so `info["synthetic"]` rows at the end are synthetic.
    """
    y = np.asarray(y)
    n_min, n_maj = int((y == 1).sum()), int((y == 0).sum())
    current = n_min / n_maj
    if ratio <= current:
        raise ValueError(f"ratio {ratio} must exceed the current minority ratio {current:.5f}")
    k = effective_k(n_min, k_neighbors)
    sm = SMOTE(sampling_strategy=ratio, k_neighbors=k, random_state=seed)
    X_res, y_res = sm.fit_resample(X, y)
    info = {
        "ratio": ratio,
        "k_neighbors": k,
        "original": {"legitimate": n_maj, "fraud": n_min},
        "resampled": {"legitimate": int((y_res == 0).sum()), "fraud": int((y_res == 1).sum())},
        "synthetic": int(len(y_res) - len(y)),
    }
    return X_res.astype(np.float32), y_res.astype(np.int64), info
