"""Load a deployable model bundle (model + fitted preprocessor + threshold + calibrator) and score raw rows."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud.config import FEATURES


@dataclass
class ModelBundle:
    path: Path
    meta: dict
    model: object
    preprocessor: object
    calibrator: object
    background: np.ndarray | None = None
    _explainer: object = field(default=None, repr=False)

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"])

    @property
    def calibration_method(self) -> str:
        return self.calibrator.method

    def transform(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return self.preprocessor.transform(X)
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        return self.preprocessor.transform(pd.DataFrame(X, columns=FEATURES))

    def score_transformed(self, Xt: np.ndarray) -> np.ndarray:
        Xt = np.asarray(Xt, dtype=np.float32)
        if self.meta["kind"] == "sklearn":
            return self.model.predict_proba(Xt)[:, 1].astype(np.float64)
        # Direct call avoids predict()'s per-call overhead for small batches.
        out = self.model(Xt, training=False) if len(Xt) <= 4096 else self.model.predict(Xt, batch_size=8192, verbose=0)
        return np.asarray(out, dtype=np.float64).ravel()

    def score(self, X) -> np.ndarray:
        return self.score_transformed(self.transform(X))

    def calibrate(self, scores: np.ndarray) -> np.ndarray:
        return self.calibrator.transform(scores)

    def explainer(self):
        if self._explainer is None:
            from fraud.explainability.shap_explain import ShapExplainer

            if self.background is None:
                raise RuntimeError(f"no shap_background.npy in {self.path}; run fraud.explainability.shap_explain")
            self._explainer = ShapExplainer(self.score_transformed, self.background)
        return self._explainer


def load_bundle(path: str | Path) -> ModelBundle:
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta["kind"] == "keras":
        import keras

        model = keras.models.load_model(path / meta["model_file"])
    else:
        model = joblib.load(path / meta["model_file"])
    bg = np.load(path / "shap_background.npy") if (path / "shap_background.npy").exists() else None
    return ModelBundle(path, meta, model, joblib.load(path / "preprocessor.joblib"), joblib.load(path / "calibrator.joblib"), bg)
