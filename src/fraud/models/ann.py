"""Configurable deep ANN (Keras 3, TensorFlow backend, CPU friendly)."""

from __future__ import annotations

import keras
from keras import layers


def build_ann(cfg: dict, n_features: int = 30, output_bias: float | None = None) -> keras.Model:
    """Build the architecture from the research plan.

    Defaults (configs/default.yaml): Dense128-BN-Dropout0.3, Dense64-BN-Dropout0.2, Dense32, sigmoid output.
    `output_bias` optionally initialises the output logit to log(p/(1-p)) of the training prior.
    """
    a = cfg["ann"]
    units, bns, drops = a["hidden_units"], a["batch_norm"], a["dropout"]
    assert len(units) == len(bns) == len(drops), "ann.hidden_units, batch_norm, dropout must align"
    inputs = keras.Input(shape=(n_features,), name="features")
    x = inputs
    for i, (u, bn, dr) in enumerate(zip(units, bns, drops, strict=False), start=1):
        x = layers.Dense(u, activation="relu", name=f"dense_{i}")(x)
        if bn:
            x = layers.BatchNormalization(name=f"bn_{i}")(x)
        if dr:
            x = layers.Dropout(dr, name=f"dropout_{i}")(x)
    bias_init = keras.initializers.Constant(output_bias) if output_bias is not None else "zeros"
    outputs = layers.Dense(1, activation="sigmoid", bias_initializer=bias_init, name="risk_score")(x)
    model = keras.Model(inputs, outputs, name="fraud_ann")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=a["learning_rate"]),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model
