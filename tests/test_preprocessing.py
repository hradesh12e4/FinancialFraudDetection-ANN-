import numpy as np
import pandas as pd
import pytest

from fraud.config import FEATURES, TARGET
from fraud.data.validate import SchemaError, check_schema
from fraud.preprocessing.pipeline import FraudPreprocessor, deduplicate, make_splits


def test_schema_accepts_expected_frame(frame):
    check_schema(frame)


def test_schema_rejects_missing_column(frame):
    with pytest.raises(SchemaError):
        check_schema(frame.drop(columns=["V3"]))


def test_schema_rejects_non_binary_target(frame):
    bad = frame.copy()
    bad.loc[0, TARGET] = 2
    with pytest.raises(SchemaError):
        check_schema(bad)


def test_deduplicate_keeps_first(frame):
    dup = pd.concat([frame, frame.iloc[:10]], ignore_index=True)
    out = deduplicate(dup)
    assert len(out) == len(frame)
    assert out.index.max() < len(frame)  # the appended copies were the ones dropped


def test_stratified_split_disjoint_and_proportional(frame, cfg):
    sp = make_splits(frame, cfg, "stratified")
    sets = [set(sp.idx_train), set(sp.idx_val), set(sp.idx_test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(map(len, sets)) == len(frame)
    rate = frame[TARGET].mean()
    for y in (sp.y_train, sp.y_val, sp.y_test):
        assert abs(y.mean() - rate) < 0.01
    assert abs(len(sp.y_train) / len(frame) - 0.70) < 0.01


def test_chronological_split_respects_time(frame, cfg):
    sp = make_splits(frame, cfg, "chronological")
    assert sp.X_train["Time"].max() <= sp.X_val["Time"].min()
    assert sp.X_val["Time"].max() <= sp.X_test["Time"].min()


def test_split_has_no_cross_split_duplicates(frame, cfg):
    dup = pd.concat([frame, frame.sample(200, random_state=1)], ignore_index=True)
    sp = make_splits(dup, cfg, "stratified")
    key = lambda X: set(map(tuple, X.round(10).to_numpy()))
    assert not (key(sp.X_train) & key(sp.X_test))
    assert not (key(sp.X_train) & key(sp.X_val))


def test_preprocessor_fits_on_training_rows_only(frame, cfg):
    sp = make_splits(frame, cfg, "stratified")
    pre = FraudPreprocessor(scaler="robust").fit(sp.X_train)
    center = pre.ct_.named_transformers_["pca"].center_
    np.testing.assert_allclose(center, sp.X_train[[f"V{i}" for i in range(1, 29)]].median().to_numpy())
    before = center.copy()
    pre.transform(sp.X_test)  # transforming must not refit
    np.testing.assert_array_equal(before, pre.ct_.named_transformers_["pca"].center_)


def test_preprocessor_enforces_feature_order(frame):
    pre = FraudPreprocessor().fit(frame[FEATURES])
    shuffled = frame[FEATURES[::-1]]
    np.testing.assert_allclose(pre.transform(shuffled), pre.transform(frame[FEATURES]))


def test_preprocessor_rejects_wrong_shape(frame):
    pre = FraudPreprocessor().fit(frame[FEATURES])
    with pytest.raises(ValueError):
        pre.transform(np.zeros((3, 29)))
    with pytest.raises(ValueError):
        pre.transform(frame[FEATURES].drop(columns=["Amount"]))


def test_preprocessor_output_bounded_and_float32(frame):
    pre = FraudPreprocessor(clip=5.0).fit(frame[FEATURES])
    extreme = frame[FEATURES].iloc[:5].copy()
    extreme["V1"] = 1e6
    out = pre.transform(extreme)
    assert out.dtype == np.float32
    assert out.max() <= 5.0 and out.min() >= -5.0
