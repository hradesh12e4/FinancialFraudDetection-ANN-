"""Schema and statistics validation for the raw dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import FEATURES, TARGET

EXPECTED_COLUMNS = [*FEATURES, TARGET]


class SchemaError(ValueError):
    pass


def load_raw(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={c: np.float64 for c in FEATURES} | {TARGET: np.int64})


def check_schema(df: pd.DataFrame) -> None:
    if list(df.columns) != EXPECTED_COLUMNS:
        missing = set(EXPECTED_COLUMNS) - set(df.columns)
        extra = set(df.columns) - set(EXPECTED_COLUMNS)
        raise SchemaError(f"column mismatch; missing={sorted(missing)} extra={sorted(extra)}")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise SchemaError(f"{TARGET} must be binary 0/1")
    non_numeric = [c for c in FEATURES if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise SchemaError(f"non-numeric feature columns: {non_numeric}")
    if (df["Amount"] < 0).any():
        raise SchemaError("negative Amount values")
    if (df["Time"] < 0).any():
        raise SchemaError("negative Time values")


def validate_raw(path: str | Path, cfg: dict) -> dict:
    df = load_raw(path)
    check_schema(df)
    ds = cfg["dataset"]
    rows, fraud = len(df), int(df[TARGET].sum())
    report = {
        "rows": rows,
        "columns": df.shape[1],
        "fraud": fraud,
        "legitimate": rows - fraud,
        "fraud_rate_pct": round(100 * fraud / rows, 4),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "time_range_seconds": [float(df["Time"].min()), float(df["Time"].max())],
        "matches_expected": rows == ds["expected_rows"]
        and fraud == ds["expected_fraud"]
        and df.shape[1] == ds["expected_columns"],
    }
    if not report["matches_expected"]:
        raise SchemaError(
            f"statistics differ from the published dataset: rows={rows} (expected {ds['expected_rows']}), "
            f"fraud={fraud} (expected {ds['expected_fraud']})"
        )
    return report
