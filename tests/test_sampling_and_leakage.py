import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, ClassifierMixin

from fraud.config import FEATURES
from fraud.preprocessing.pipeline import FraudPreprocessor, make_splits
from fraud.sampling.smote import apply_smote, effective_k


def test_smote_reaches_requested_ratio_and_keeps_originals(frame):
    X = frame[FEATURES].to_numpy(np.float32)
    y = frame["Class"].to_numpy()
    Xr, yr, info = apply_smote(X, y, 0.5, 5, 0)
    n0 = (yr == 0).sum()
    assert n0 == (y == 0).sum(), "majority class must be untouched"
    assert abs((yr == 1).sum() / n0 - 0.5) < 0.01
    np.testing.assert_array_equal(Xr[: len(X)], X)  # originals first, synthetic appended
    assert info["synthetic"] == len(yr) - len(y)


def test_smote_synthetic_points_lie_between_minority_samples(frame):
    X = frame[FEATURES].to_numpy(np.float32)
    y = frame["Class"].to_numpy()
    Xr, _yr, _ = apply_smote(X, y, 0.3, 5, 0)
    synth = Xr[len(X):]
    fraud = X[y == 1]
    assert (synth.min(0) >= fraud.min(0) - 1e-4).all() and (synth.max(0) <= fraud.max(0) + 1e-4).all()


def test_smote_rejects_ratio_below_current(frame):
    X, y = frame[FEATURES].to_numpy(), frame["Class"].to_numpy()
    with pytest.raises(ValueError):
        apply_smote(X, y, 0.001)


def test_effective_k_shrinks_for_tiny_minority():
    assert effective_k(3, 5) == 2
    assert effective_k(100, 5) == 5
    with pytest.raises(ValueError):
        effective_k(1, 5)


class _RecordingClassifier(BaseEstimator, ClassifierMixin):
    """Records the label counts it was fitted on and the number of rows it predicted."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.fit_counts_ = np.bincount(y, minlength=2)
        return self

    def predict_proba(self, X):
        self.predicted_rows_ = len(X)
        return np.tile([0.5, 0.5], (len(X), 1))


def test_cv_pipeline_resamples_training_fold_only(frame, cfg):
    sp = make_splits(frame, cfg, "stratified")
    clf = _RecordingClassifier()
    pipe = ImbPipeline([("pre", FraudPreprocessor()), ("smote", SMOTE(sampling_strategy=1.0, random_state=0)), ("clf", clf)])
    pipe.fit(sp.X_train, sp.y_train)
    assert clf.fit_counts_[1] == clf.fit_counts_[0], "training fold should be balanced by SMOTE"
    pipe.predict_proba(sp.X_test)
    assert clf.predicted_rows_ == len(sp.X_test), "evaluation rows must not be resampled"


def test_experiment_runner_applies_smote_after_split_only():
    """Static guard: SMOTE in the runner is only ever applied to training arrays."""
    import inspect

    from fraud.training import experiments

    src = inspect.getsource(experiments)
    for line in src.splitlines():
        if "apply_smote(" in line and "def " not in line:
            assert "X_train" in line and "X_val" not in line.split("apply_smote(")[1].split(")")[0]
