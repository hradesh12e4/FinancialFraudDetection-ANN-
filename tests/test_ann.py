import numpy as np

from fraud.models.ann import build_ann


def test_ann_matches_research_architecture(cfg):
    m = build_ann(cfg)
    kinds = [(type(layer).__name__, getattr(layer, "units", None), getattr(layer, "rate", None)) for layer in m.layers[1:]]
    assert kinds == [
        ("Dense", 128, None), ("BatchNormalization", None, None), ("Dropout", None, 0.3),
        ("Dense", 64, None), ("BatchNormalization", None, None), ("Dropout", None, 0.2),
        ("Dense", 32, None), ("Dense", 1, None),
    ]
    assert m.input_shape == (None, 30)
    assert m.layers[-1].activation.__name__ == "sigmoid"
    assert abs(float(m.optimizer.learning_rate.numpy()) - 0.001) < 1e-9


def test_ann_outputs_scores_in_unit_interval(cfg):
    m = build_ann(cfg)
    out = m.predict(np.random.default_rng(0).normal(size=(16, 30)).astype("float32"), verbose=0)
    assert out.shape == (16, 1) and (out >= 0).all() and (out <= 1).all()
