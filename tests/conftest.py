import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd
import pytest

from fraud.config import FEATURES, TARGET, load_config


def synthetic_frame(n: int = 4000, fraud_rate: float = 0.02, seed: int = 0) -> pd.DataFrame:
    """Small dataset with the real schema. Fraud rows are shifted in a few PCA features."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 30))
    y = (rng.random(n) < fraud_rate).astype(int)
    X[y == 1, 1:5] -= 3.0
    df = pd.DataFrame(X, columns=FEATURES)
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = np.abs(rng.lognormal(3, 1.2, n))
    df[TARGET] = y
    return df


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def frame():
    return synthetic_frame()
