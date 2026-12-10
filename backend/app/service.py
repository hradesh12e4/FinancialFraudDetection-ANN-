"""Model registry, threshold configuration and scoring service used by the API routes."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import FEATURES
from fraud.inference.bundle import ModelBundle, load_bundle

from .db import Database, now


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class FraudService:
    def __init__(self, db: Database, models_dir: Path, experiments_dir: Path, processed_dir: Path):
        self.db = db
        self.models_dir = models_dir
        self.experiments_dir = experiments_dir
        self.processed_dir = processed_dir
        reg_path = models_dir / "registry.json"
        if not reg_path.exists():
            raise FileNotFoundError(f"{reg_path} missing: train models first (see README)")
        self.registry = json.loads(reg_path.read_text())
        self._bundles: dict[str, ModelBundle] = {}
        self._lock = threading.Lock()
        self._replay: pd.DataFrame | None = None

    # ---- models ---------------------------------------------------------------------
    def model_ids(self) -> list[str]:
        return [m["id"] for m in self.registry["models"]]

    def active_model_id(self) -> str:
        mid = self.db.get_setting("active_model", self.registry["default"])
        return mid if mid in self.model_ids() else self.registry["default"]

    def bundle(self, model_id: str | None = None) -> ModelBundle:
        mid = model_id or self.active_model_id()
        if mid not in self.model_ids():
            raise ServiceError(404, "unknown_model", f"model {mid!r} not found; available: {self.model_ids()}")
        with self._lock:
            if mid not in self._bundles:
                entry = next(m for m in self.registry["models"] if m["id"] == mid)
                self._bundles[mid] = load_bundle(self.models_dir.parent / entry["path"])
            return self._bundles[mid]

    def list_models(self) -> list[dict]:
        active = self.active_model_id()
        out = []
        for m in self.registry["models"]:
            meta = json.loads((self.models_dir.parent / m["path"] / "meta.json").read_text())
            out.append({**m, "active": m["id"] == active, "metrics": meta["metrics"], "calibration": meta["calibration"],
                        "threshold_strategies_validation": meta["threshold_strategies_validation"],
                        "thresholds": self.thresholds(m["id"])})
        return out

    # ---- thresholds -------------------------------------------------------------------
    def validated_thresholds(self, model_id: str) -> dict:
        b = self.bundle(model_id)
        strat = b.meta["threshold_strategies_validation"]
        alert = b.threshold
        review = min(strat["target_recall"]["threshold"], alert)
        if review >= alert:
            review = alert / 2
        return {"alert_threshold": alert, "review_threshold": review, "source": "validation"}

    def thresholds(self, model_id: str | None = None) -> dict:
        mid = model_id or self.active_model_id()
        custom = self.db.get_setting(f"thresholds:{mid}")
        base = self.validated_thresholds(mid)
        return ({**custom, "source": "custom"} if custom else base) | {"model_id": mid, "validated": base}

    def set_thresholds(self, model_id: str | None, alert: float | None, review: float | None, reset: bool) -> dict:
        mid = model_id or self.active_model_id()
        self.bundle(mid)  # validates id
        if reset:
            with self.db.tx() as c:
                c.execute("DELETE FROM app_settings WHERE key = ?", (f"thresholds:{mid}",))
            return self.thresholds(mid)
        cur = self.thresholds(mid)
        alert = cur["alert_threshold"] if alert is None else alert
        review = cur["review_threshold"] if review is None else review
        if review > alert:
            raise ServiceError(422, "invalid_thresholds", "review_threshold must be <= alert_threshold")
        self.db.set_setting(f"thresholds:{mid}", {"alert_threshold": alert, "review_threshold": review})
        return self.thresholds(mid)

    def set_active_model(self, model_id: str) -> None:
        self.bundle(model_id)
        self.db.set_setting("active_model", model_id)

    # ---- scoring ------------------------------------------------------------------------
    def score_frame(self, X: pd.DataFrame, model_id: str | None = None) -> pd.DataFrame:
        b = self.bundle(model_id)
        th = self.thresholds(b.id)
        s = b.score(X[FEATURES])
        cal = b.calibrate(s) if b.meta["calibration"].get("validated") else None
        level = np.where(s >= th["alert_threshold"], "high", np.where(s >= th["review_threshold"], "review", "low"))
        return pd.DataFrame({
            "model_id": b.id, "risk_score": s, "calibrated_probability": cal if cal is not None else np.nan,
            "risk_level": level, "flagged": s >= th["alert_threshold"],
            "alert_threshold": th["alert_threshold"], "review_threshold": th["review_threshold"],
        }, index=X.index)

    def record(self, X: pd.DataFrame, scored: pd.DataFrame, source: str, batch_id: str | None = None,
               dataset_rows=None, dataset_labels=None) -> list[int]:
        ts = now()
        rows = []
        for i, (idx, x) in enumerate(X[FEATURES].iterrows()):
            sc = scored.loc[idx]
            rows.append({
                "created_at": ts, "source": source, "batch_id": batch_id,
                "dataset_row": None if dataset_rows is None else int(dataset_rows[i]),
                "features": json.dumps({k: float(x[k]) for k in FEATURES}),
                "amount": float(x["Amount"]), "time_feature": float(x["Time"]), "model_id": sc["model_id"],
                "risk_score": float(sc["risk_score"]),
                "calibrated_probability": None if pd.isna(sc["calibrated_probability"]) else float(sc["calibrated_probability"]),
                "alert_threshold": float(sc["alert_threshold"]), "review_threshold": float(sc["review_threshold"]),
                "risk_level": sc["risk_level"], "flagged": int(bool(sc["flagged"])),
                "dataset_label": None if dataset_labels is None else int(dataset_labels[i]),
            })
        return self.db.insert_predictions(rows)

    # ---- explanations -------------------------------------------------------------------
    def explain(self, vector: list[float], model_id: str | None, top_k: int) -> dict:
        from fraud.explainability.shap_explain import PCA_NOTE, top_contributions

        b = self.bundle(model_id)
        Xt = b.transform(np.asarray(vector)[None, :])
        try:
            ex = b.explainer().explain(Xt)
        except RuntimeError as e:
            raise ServiceError(503, "explainer_unavailable", str(e)) from e
        vals = ex.values[0]
        base = float(np.ravel(ex.base_values)[0])
        score = float(b.score_transformed(Xt)[0])
        contribs = top_contributions(vals, np.asarray(vector), top_k)
        return {"model_id": b.id, "risk_score": score, "base_value": base,
                "contributions": contribs, "all_contributions": {FEATURES[i]: float(v) for i, v in enumerate(vals)},
                "additivity_error": float(abs(base + vals.sum() - score)),
                "method": "SHAP permutation explainer on the model risk score (100 training rows as background)",
                "note": PCA_NOTE}

    # ---- replay -------------------------------------------------------------------------
    def replay_source(self) -> pd.DataFrame:
        if self._replay is None:
            path = self.processed_dir / "stratified" / "test_raw.csv"
            if not path.exists():
                raise ServiceError(503, "replay_unavailable", "held-out test records not prepared")
            df = pd.read_csv(path)
            # Order by the dataset's own Time so replay follows the recorded sequence.
            self._replay = df.sort_values(["Time", "dataset_row"]).reset_index(drop=True)
        return self._replay

    def replay_next(self, n: int, model_id: str | None) -> list[int]:
        df = self.replay_source()
        pos = int(self.db.get_setting("replay_position", 0))
        if pos >= len(df):
            pos = 0
        chunk = df.iloc[pos : pos + n]
        scored = self.score_frame(chunk, model_id)
        ids = self.record(chunk, scored, "replay", dataset_rows=chunk["dataset_row"].to_numpy(),
                          dataset_labels=chunk["Class"].to_numpy())
        self.db.set_setting("replay_position", pos + len(chunk))
        return ids
