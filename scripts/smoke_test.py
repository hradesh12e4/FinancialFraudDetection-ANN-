"""Smoke test: 2 epochs of the ANN on a SMOTE-resampled training subset. Checks that the pipeline runs end to end."""
import json
import time

import numpy as np

from fraud.config import load_config, resolve
from fraud.evaluation.metrics import ranking_metrics
from fraud.preprocessing.prepare import load_prepared
from fraud.sampling.smote import apply_smote
from fraud.training.train_ann import predict_scores, train_ann

cfg = load_config()
p = load_prepared(cfg, "stratified")
rng = np.random.default_rng(0)
legit = np.where(p.y_train == 0)[0]
fraud = np.where(p.y_train == 1)[0]
idx = np.concatenate([rng.choice(legit, 30000, replace=False), fraud])
Xs, ys, info = apply_smote(p.X_train[idx], p.y_train[idx], 0.1, 5, 42)
t = time.perf_counter()
model, h = train_ann(Xs, ys, p.X_val, p.y_val, cfg, resolve("experiments/_smoke"), max_epochs=2, verbose=2)
s = predict_scores(model, p.X_val)
m = ranking_metrics(p.y_val, s)
print(json.dumps({"smote": info, "epochs": h["epochs_run"], "seconds": round(time.perf_counter()-t,1), "val": m}, indent=2))
assert np.isfinite(s).all() and s.min() >= 0 and s.max() <= 1
assert m["average_precision"] > 0.1, "smoke model failed to learn anything"
print("SMOKE TEST PASSED")
