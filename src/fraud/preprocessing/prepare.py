"""Build train/validation/test splits and the fitted preprocessor; persist them under data/processed/<strategy>/."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud.config import FEATURES, load_config, resolve
from fraud.data.validate import check_schema, load_raw
from fraud.preprocessing.pipeline import FraudPreprocessor, build_preprocessor, make_splits


@dataclass
class Prepared:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    preprocessor: FraudPreprocessor
    summary: dict
    out_dir: Path


def prepare(cfg: dict, strategy: str | None = None, save: bool = True) -> Prepared:
    df = load_raw(resolve(cfg["paths"]["raw_csv"]))
    check_schema(df)
    sp = make_splits(df, cfg, strategy)
    pre = build_preprocessor(cfg).fit(sp.X_train)  # fitted on training rows only
    Xtr, Xva, Xte = pre.transform(sp.X_train), pre.transform(sp.X_val), pre.transform(sp.X_test)
    summary = sp.summary() | {
        "rows_before_dedup": len(df),
        "preprocessor": {"scaler": pre.scaler, "log_amount": pre.log_amount, "clip": pre.clip, "fit_rows": pre.n_fit_rows_},
        "time_ranges_seconds": {
            k: [float(x["Time"].min()), float(x["Time"].max())]
            for k, x in [("train", sp.X_train), ("val", sp.X_val), ("test", sp.X_test)]
        },
    }
    out = resolve(cfg["paths"]["processed_dir"]) / sp.strategy
    if save:
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "split_indices.npz", train=sp.idx_train, val=sp.idx_val, test=sp.idx_test)
        np.savez_compressed(out / "arrays.npz", X_train=Xtr, y_train=sp.y_train, X_val=Xva, y_val=sp.y_val,
                            X_test=Xte, y_test=sp.y_test)
        joblib.dump(pre, out / "preprocessor.joblib")
        # Untransformed held-out test rows: used by the dashboard replay simulator and batch demos.
        test_raw = sp.X_test.copy()
        test_raw.insert(0, "dataset_row", sp.idx_test)
        test_raw["Class"] = sp.y_test
        test_raw.to_csv(out / "test_raw.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return Prepared(Xtr, sp.y_train, Xva, sp.y_val, Xte, sp.y_test, pre, summary, out)


def load_prepared(cfg: dict, strategy: str) -> Prepared:
    out = resolve(cfg["paths"]["processed_dir"]) / strategy
    a = np.load(out / "arrays.npz")
    return Prepared(a["X_train"], a["y_train"], a["X_val"], a["y_val"], a["X_test"], a["y_test"],
                    joblib.load(out / "preprocessor.joblib"), json.loads((out / "summary.json").read_text()), out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--strategy", choices=["stratified", "chronological"])
    args = ap.parse_args()
    p = prepare(load_config(args.config), args.strategy)
    print(json.dumps(p.summary, indent=2))


if __name__ == "__main__":
    main()


__all__ = ["FEATURES", "Prepared", "load_prepared", "pd", "prepare"]
