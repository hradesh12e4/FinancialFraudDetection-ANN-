"""ANN training loop with checkpointing, early stopping, LR scheduling and history persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path

import keras
import numpy as np

from fraud.config import set_seed
from fraud.models.ann import build_ann


def train_ann(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict,
    run_dir: Path,
    class_weight: dict | None = None,
    seed: int | None = None,
    max_epochs: int | None = None,
    verbose: int = 2,
) -> tuple[keras.Model, dict]:
    seed = cfg["seed"] if seed is None else seed
    set_seed(seed)
    a = cfg["ann"]
    run_dir.mkdir(parents=True, exist_ok=True)
    epochs = max_epochs or a["max_epochs"]

    model = build_ann(cfg, n_features=X_train.shape[1])
    ckpt = run_dir / "best.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor=a["monitor"], mode="max", patience=a["early_stopping_patience"],
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ModelCheckpoint(ckpt, monitor=a["monitor"], mode="max", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor=a["monitor"], mode="max", factor=a["reduce_lr_factor"],
                                          patience=a["reduce_lr_patience"], min_lr=a["min_lr"], verbose=1),
        keras.callbacks.CSVLogger(run_dir / "history.csv"),
    ]
    t0 = time.perf_counter()
    hist = model.fit(
        X_train, y_train, validation_data=(X_val, y_val), batch_size=a["batch_size"], epochs=epochs,
        class_weight=class_weight, callbacks=callbacks, shuffle=True, verbose=verbose,
    )
    train_seconds = time.perf_counter() - t0
    # restore_best_weights only triggers when early stopping fires; reload the checkpoint to be certain.
    model = keras.models.load_model(ckpt)
    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best_epoch = int(np.argmax(h[a["monitor"]])) + 1
    info = {
        "epochs_run": len(h["loss"]),
        "best_epoch": best_epoch,
        "best_val_pr_auc_keras": float(max(h[a["monitor"]])),
        "train_seconds": round(train_seconds, 1),
        "train_rows": len(y_train),
        "train_fraud": int(y_train.sum()),
        "class_weight": class_weight,
        "seed": seed,
        "history": h,
    }
    (run_dir / "history.json").write_text(json.dumps(info, indent=2))
    return model, info


def predict_scores(model: keras.Model, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    return model.predict(X, batch_size=batch_size, verbose=0).ravel().astype(np.float64)
