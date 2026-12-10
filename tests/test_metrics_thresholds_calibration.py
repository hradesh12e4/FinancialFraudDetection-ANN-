import numpy as np

from fraud.evaluation import thresholds as T
from fraud.evaluation.calibration import ScoreCalibrator, expected_calibration_error, select_calibrator
from fraud.evaluation.metrics import full_report, threshold_metrics

rng = np.random.default_rng(0)
Y = (rng.random(5000) < 0.05).astype(int)
S = np.clip(rng.normal(0.25 + 0.5 * Y, 0.15), 0, 1)


def _brute(y, s, f):
    best, bt = -1, None
    for t in np.unique(s):
        m = threshold_metrics(y, s, t)
        v = f(m)
        if v is not None and v > best:
            best, bt = v, t
    return best, bt


def test_threshold_metrics_confusion():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.6, 0.4, 0.9])
    m = threshold_metrics(y, s, 0.5)
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["fpr"] == 0.5 and m["fnr"] == 0.5


def test_max_f1_matches_brute_force():
    r = T.max_f1(Y, S)
    best, _ = _brute(Y, S, lambda m: m["f1"])
    assert abs(r["f1"] - best) < 1e-9
    assert abs(threshold_metrics(Y, S, r["threshold"])["f1"] - best) < 1e-9


def test_target_recall_is_feasible_and_tightest():
    r = T.target_recall(Y, S, 0.9)
    assert r["feasible"] and threshold_metrics(Y, S, r["threshold"])["recall"] >= 0.9
    higher = np.unique(S[r["threshold"] < S])
    if len(higher):
        assert threshold_metrics(Y, S, higher[0])["recall"] < 0.9


def test_min_precision_constraint_holds():
    r = T.min_precision(Y, S, 0.8)
    m = threshold_metrics(Y, S, r["threshold"])
    assert r["feasible"] and m["precision"] >= 0.8
    best, _ = _brute(Y, S, lambda m: m["recall"] if m["precision"] >= 0.8 else None)
    assert abs(m["recall"] - best) < 1e-9


def test_min_cost_matches_brute_force():
    r = T.min_cost(Y, S, 1.0, 20.0, grid=np.unique(S))
    costs = [(threshold_metrics(Y, S, t)["confusion_matrix"], t) for t in np.unique(S)]
    best = min(c["fp"] * 1 + c["fn"] * 20 for c, _ in costs)
    assert r["cost"] == best


def test_full_report_has_required_metrics():
    r = full_report(Y, S, 0.5)
    for k in ["precision", "recall", "f1", "average_precision", "pr_auc_trapezoid", "roc_auc", "mcc", "fpr", "fnr", "confusion_matrix"]:
        assert k in r


def test_prior_shift_matches_closed_form():
    c = ScoreCalibrator("prior_shift", prior_weight=0.1)
    p = c.transform(np.array([0.5]))[0]
    assert abs(p - 0.1 / 1.1) < 1e-9


def test_calibrators_are_monotonic():
    for method in ["prior_shift", "platt", "isotonic"]:
        c = ScoreCalibrator(method, 0.2).fit(S, Y)
        grid = np.linspace(0, 1, 101)
        assert np.all(np.diff(c.transform(grid)) >= -1e-12), method


def test_calibration_improves_on_shifted_scores():
    # Scores trained on a 1:1 prior overstate risk at 5% prevalence; calibration should reduce ECE.
    shifted = 1 / (1 + np.exp(-(np.log(S / (1 - S + 1e-9) + 1e-9) + 3)))
    cal, rep = select_calibrator(shifted, Y, prior_weight=np.exp(-3))
    assert rep["selected"] != "none"
    assert expected_calibration_error(Y, cal.transform(shifted)) < expected_calibration_error(Y, shifted)
