"""End-to-end experiment runner.

Selection protocol (no test data used for any choice):
1. SMOTE ratio sweep: one ANN per ratio, compared by validation average precision.
2. Experiments A-F trained on the training split; thresholds and calibrators chosen on validation.
3. The untouched test split is scored once at the end, for every model, with the frozen choices.

Usage:
    uv run python -m fraud.training.experiments --strategy stratified
    uv run python -m fraud.training.experiments --strategy chronological
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from fraud.config import FEATURES, load_config, resolve, set_seed
from fraud.evaluation import thresholds as T
from fraud.evaluation.calibration import calibration_stats, reliability_curve, select_calibrator
from fraud.evaluation.metrics import curves, full_report, measure_latency, ranking_metrics, threshold_metrics
from fraud.models.baselines import logistic_regression, random_forest
from fraud.preprocessing.pipeline import build_preprocessor
from fraud.preprocessing.prepare import Prepared, load_prepared, prepare
from fraud.sampling.smote import apply_smote
from fraud.training.train_ann import predict_scores, train_ann

EXPERIMENTS = {
    "A": ("Logistic regression", "none"),
    "B": ("Random forest", "class weights"),
    "C": ("ANN", "none"),
    "D": ("ANN", "class weights"),
    "E": ("ANN", "SMOTE"),
    "F": ("ANN", "SMOTE + validation-optimized threshold"),
}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), indent=2))


def _val_summary(y, s) -> dict:
    return {**ranking_metrics(y, s), "at_0.5": threshold_metrics(y, s, 0.5), "max_f1": T.max_f1(y, s)}


def smote_sweep(p: Prepared, cfg: dict, out: Path, log) -> tuple[dict, dict]:
    sweep, models = {}, {}
    for ratio in cfg["smote"]["ratios"]:
        tag = f"smote_{ratio:g}"
        Xs, ys, info = apply_smote(p.X_train, p.y_train, ratio, cfg["smote"]["k_neighbors"], cfg["seed"])
        log(f"[sweep] ratio={ratio} rows={len(ys)} synthetic={info['synthetic']}")
        model, hist = train_ann(Xs, ys, p.X_val, p.y_val, cfg, out / "runs" / tag, verbose=0)
        s_val = predict_scores(model, p.X_val)
        sweep[str(ratio)] = {"smote": info, "training": {k: v for k, v in hist.items() if k != "history"},
                             "validation": _val_summary(p.y_val, s_val)}
        models[ratio] = (model, s_val, info)
        log(f"[sweep] ratio={ratio} val AP={sweep[str(ratio)]['validation']['average_precision']:.4f} "
            f"epochs={hist['epochs_run']} ({hist['train_seconds']}s)")
    best = max(cfg["smote"]["ratios"], key=lambda r: sweep[str(r)]["validation"]["average_precision"])
    return sweep | {"selected_ratio": best, "selection_metric": "validation average_precision"}, models[best]


def cv_with_fold_resampling(p: Prepared, raw_train, cfg: dict, ratio: float) -> dict:
    """5-fold CV on the training split where scaling and SMOTE are refitted inside each training fold.

    Uses logistic regression to keep it fast; the point is a leakage-free protocol demonstration.
    """
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    X, y = raw_train, p.y_train
    scores = []
    for tr, te in skf.split(X, y):
        pipe = ImbPipeline([
            ("pre", build_preprocessor(cfg)),
            ("smote", SMOTE(sampling_strategy=ratio, k_neighbors=min(5, int(y[tr].sum()) - 1), random_state=cfg["seed"])),
            ("clf", logistic_regression(cfg)),
        ])
        pipe.fit(X.iloc[tr], y[tr])  # imblearn applies SMOTE only during fit, never on the held-out fold
        scores.append(average_precision_score(y[te], pipe.predict_proba(X.iloc[te])[:, 1]))
    return {"model": "LR + SMOTE (refit per fold)", "ratio": ratio, "fold_average_precision": scores,
            "mean": float(np.mean(scores)), "std": float(np.std(scores))}


def run(cfg: dict, strategy: str, seeds_extra: list[int] | None = None, fresh_prepare: bool = False) -> dict:
    set_seed(cfg["seed"])
    out = resolve(cfg["paths"]["experiments_dir"]) / strategy
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run.log", "a")  # noqa: SIM115 - closed at the end of run()

    def log(msg):
        line = f"{datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    pdir = resolve(cfg["paths"]["processed_dir"]) / strategy
    p = prepare(cfg, strategy) if fresh_prepare or not (pdir / "arrays.npz").exists() else load_prepared(cfg, strategy)
    log(f"[data] {json.dumps({k: p.summary[k] for k in ['train', 'val', 'test']})}")
    n0, n1 = int((p.y_train == 0).sum()), int((p.y_train == 1).sum())
    real_ratio = n1 / n0

    # ---- 1. SMOTE ratio sweep -------------------------------------------------------------
    sweep, (ann_smote, s_val_E, smote_info) = smote_sweep(p, cfg, out, log)
    ratio = sweep["selected_ratio"]
    log(f"[sweep] selected ratio {ratio}")

    # ---- 2. Experiments A-D (E reuses the selected sweep model) -----------------------------
    models, val_scores, prior_w, train_info = {}, {}, {}, {}
    t = time.perf_counter()
    lr = logistic_regression(cfg).fit(p.X_train, p.y_train)
    models["A"], val_scores["A"], prior_w["A"] = lr, lr.predict_proba(p.X_val)[:, 1], 1.0
    train_info["A"] = {"train_seconds": round(time.perf_counter() - t, 1)}
    log(f"[A] LR val AP={average_precision_score(p.y_val, val_scores['A']):.4f}")

    t = time.perf_counter()
    rf = random_forest(cfg).fit(p.X_train, p.y_train)
    w_bal = {0: len(p.y_train) / (2 * n0), 1: len(p.y_train) / (2 * n1)}
    models["B"], val_scores["B"], prior_w["B"] = rf, rf.predict_proba(p.X_val)[:, 1], w_bal[0] / w_bal[1]
    train_info["B"] = {"train_seconds": round(time.perf_counter() - t, 1)}
    log(f"[B] RF val AP={average_precision_score(p.y_val, val_scores['B']):.4f}")

    ann_c, h = train_ann(p.X_train, p.y_train, p.X_val, p.y_val, cfg, out / "runs" / "C_ann_plain", verbose=0)
    models["C"], val_scores["C"], prior_w["C"] = ann_c, predict_scores(ann_c, p.X_val), 1.0
    train_info["C"] = {k: v for k, v in h.items() if k != "history"}
    log(f"[C] ANN val AP={average_precision_score(p.y_val, val_scores['C']):.4f} epochs={h['epochs_run']}")

    ann_d, h = train_ann(p.X_train, p.y_train, p.X_val, p.y_val, cfg, out / "runs" / "D_ann_class_weight",
                         class_weight=w_bal, verbose=0)
    models["D"], val_scores["D"], prior_w["D"] = ann_d, predict_scores(ann_d, p.X_val), w_bal[0] / w_bal[1]
    train_info["D"] = {k: v for k, v in h.items() if k != "history"}
    log(f"[D] ANN+CW val AP={average_precision_score(p.y_val, val_scores['D']):.4f} epochs={h['epochs_run']}")

    smote_w = real_ratio / ratio
    for k in ("E", "F"):
        models[k], val_scores[k], prior_w[k] = ann_smote, s_val_E, smote_w
        train_info[k] = sweep[str(ratio)]["training"]

    # ---- 3. Validation-only decisions: thresholds and calibration --------------------------
    decisions = {}
    for k in EXPERIMENTS:
        sv = val_scores[k]
        strategies = T.all_strategies(p.y_val, sv, cfg["threshold"])
        deploy_thr = 0.5 if k != "F" else strategies[cfg["threshold"]["deploy_strategy"]]["threshold"]
        cal, cal_report = select_calibrator(sv, p.y_val, prior_w[k], seed=cfg["seed"])
        decisions[k] = {"threshold": deploy_thr, "threshold_strategies_validation": strategies,
                        "validation_tuned_max_f1_threshold": strategies["max_f1"]["threshold"],
                        "calibration": cal_report | {"calibrator": cal.to_dict()}, "calibrator": cal,
                        "validation": full_report(p.y_val, sv, deploy_thr)}
    log("[decisions] thresholds: " + ", ".join(f"{k}={d['threshold']:.4f}" for k, d in decisions.items()))

    # ---- 4. Single final evaluation on the untouched test split ----------------------------
    def score(k, X):
        m = models[k]
        return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else predict_scores(m, X)

    results, test_scores = {}, {}
    for k, (algo, handling) in EXPERIMENTS.items():
        st = score(k, p.X_test)
        test_scores[k] = st
        d = decisions[k]
        cal = d["calibrator"]
        pred_fn = (lambda X, m=models[k]: m.predict_proba(X)[:, 1]) if hasattr(models[k], "predict_proba") \
            else (lambda X, m=models[k]: m(X, training=False).numpy())
        results[k] = {
            "experiment": k, "algorithm": algo, "imbalance_handling": handling,
            "threshold": d["threshold"],
            "test": full_report(p.y_test, st, d["threshold"]),
            "test_at_validation_max_f1_threshold": threshold_metrics(p.y_test, st, d["validation_tuned_max_f1_threshold"]),
            "validation": d["validation"],
            "threshold_strategies_validation": d["threshold_strategies_validation"],
            "calibration": {**d["calibration"],
                            "test_raw": calibration_stats(p.y_test, st),
                            "test_calibrated": calibration_stats(p.y_test, cal.transform(st)),
                            "reliability_test_raw": reliability_curve(p.y_test, st),
                            "reliability_test_calibrated": reliability_curve(p.y_test, cal.transform(st))},
            "latency": measure_latency(pred_fn, p.X_test[:10000]),
            "training": train_info[k],
            "curves_test": curves(p.y_test, st),
        }
        r = results[k]["test"]
        log(f"[test] {k} {algo:<20} {handling:<40} AP={r['average_precision']:.4f} P={r['precision']:.3f} "
            f"R={r['recall']:.3f} F1={r['f1']:.3f} MCC={r['mcc']:.3f} thr={r['threshold']:.4f}")

    # ---- 5. Extra analyses ---------------------------------------------------------------
    raw = load_raw_train(cfg, strategy)
    cv = cv_with_fold_resampling(p, raw, cfg, ratio)
    log(f"[cv] LR+SMOTE fold AP mean={cv['mean']:.4f} sd={cv['std']:.4f}")

    # Seed sensitivity for the three ANN variants (C plain, D class weights, E SMOTE). The primary seed's
    # runs are reused; extra seeds retrain the network (and re-draw SMOTE samples for E).
    seed_runs = []
    if seeds_extra:
        for variant in ("C", "D", "E"):
            for sd in [cfg["seed"], *seeds_extra]:
                if sd == cfg["seed"]:
                    sv, st = val_scores[variant], test_scores[variant]
                else:
                    if variant == "E":
                        Xs, ys, _ = apply_smote(p.X_train, p.y_train, ratio, cfg["smote"]["k_neighbors"], sd)
                    else:
                        Xs, ys = p.X_train, p.y_train
                    m, _ = train_ann(Xs, ys, p.X_val, p.y_val, cfg, out / "runs" / f"seed_{variant}_{sd}", seed=sd,
                                     class_weight=w_bal if variant == "D" else None, verbose=0)
                    sv, st = predict_scores(m, p.X_val), predict_scores(m, p.X_test)
                thr = T.all_strategies(p.y_val, sv, cfg["threshold"])[cfg["threshold"]["deploy_strategy"]]["threshold"]
                seed_runs.append({"variant": variant, "seed": sd, "val_ap": average_precision_score(p.y_val, sv),
                                  "test_ap": average_precision_score(p.y_test, st), "threshold": thr,
                                  "test_at_threshold": threshold_metrics(p.y_test, st, thr)})
                log(f"[seed] {variant} seed={sd} val AP={seed_runs[-1]['val_ap']:.4f} test AP={seed_runs[-1]['test_ap']:.4f}")

    # ---- 6. Persist -------------------------------------------------------------------------
    cfg_clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    summary = {
        "strategy": strategy,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": cfg_clean,
        "config_sha256": hashlib.sha256(json.dumps(cfg_clean, sort_keys=True).encode()).hexdigest(),
        "dataset_sha256": cfg["dataset"]["sha256"],
        "data": p.summary,
        "smote_sweep": sweep,
        "experiments": results,
        "cv_fold_resampling": cv,
        "seed_sensitivity": seed_runs,
        "threshold_sweep_validation_F": T.sweep(p.y_val, val_scores["F"]),
        "notes": [
            "All thresholds, SMOTE ratio and calibrators were selected on the validation split.",
            "The test split was scored once after all choices were frozen.",
            "average_precision is the step-wise sklearn AP; pr_auc_trapezoid is the trapezoidal PR area.",
            "Experiments E and F share one trained network; F differs only in the validation-optimized threshold.",
        ],
    }
    _dump(out / "results.json", summary)
    np.savez_compressed(out / "scores.npz", y_val=p.y_val, y_test=p.y_test,
                        **{f"val_{k}": v for k, v in val_scores.items()}, **{f"test_{k}": v for k, v in test_scores.items()})
    export_models(cfg, strategy, p, models, decisions, results, smote_info, ratio)
    log(f"[done] results at {out / 'results.json'}")
    logf.close()
    return summary


def load_raw_train(cfg: dict, strategy: str):
    from fraud.data.validate import load_raw

    df = load_raw(resolve(cfg["paths"]["raw_csv"]))
    idx = np.load(resolve(cfg["paths"]["processed_dir"]) / strategy / "split_indices.npz")["train"]
    return df.loc[idx, FEATURES]


def export_models(cfg, strategy, p: Prepared, models, decisions, results, smote_info, ratio) -> None:
    """Write one deployable bundle per experiment: model + preprocessor + threshold + calibrator + metadata."""
    from fraud.explainability.shap_explain import background_sample

    root = resolve(cfg["paths"]["models_dir"]) / strategy
    registry = []
    for k, (algo, handling) in EXPERIMENTS.items():
        d = root / k
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        m = models[k]
        if hasattr(m, "predict_proba"):
            joblib.dump(m, d / "model.joblib")
            kind, fname = "sklearn", "model.joblib"
        else:
            m.save(d / "model.keras")
            kind, fname = "keras", "model.keras"
        joblib.dump(p.preprocessor, d / "preprocessor.joblib")
        joblib.dump(decisions[k]["calibrator"], d / "calibrator.joblib")
        # SHAP reference distribution so the API can explain any bundle, not only the one analysed offline.
        np.save(d / "shap_background.npy", background_sample(p.X_train, p.y_train, 100, cfg["seed"]))
        r = results[k]
        cal_method = decisions[k]["calibrator"].method
        meta = {
            "id": f"{strategy}-{k}", "experiment": k, "algorithm": algo, "imbalance_handling": handling,
            "strategy": strategy, "kind": kind, "model_file": fname, "features": FEATURES,
            "threshold": decisions[k]["threshold"],
            "threshold_strategies_validation": decisions[k]["threshold_strategies_validation"],
            "calibration": {"method": cal_method, "selected_by": "cross-fitted validation log loss",
                            "validated": True,
                            "test_ece_raw": r["calibration"]["test_raw"]["ece"],
                            "test_ece_calibrated": r["calibration"]["test_calibrated"]["ece"]},
            "smote": smote_info if k in ("E", "F") else None,
            "metrics": {"validation": {x: r["validation"][x] for x in ["average_precision", "pr_auc_trapezoid", "roc_auc", "precision", "recall", "f1"]},
                        "test": {x: r["test"][x] for x in ["average_precision", "pr_auc_trapezoid", "roc_auc", "precision", "recall", "f1", "mcc", "fpr", "fnr"]}},
            "dataset_sha256": cfg["dataset"]["sha256"],
        }
        _dump(d / "meta.json", meta)
        _dump(d / "feature_schema.json", {"features": FEATURES, "order_matters": True, "dtype": "float64",
                                          "notes": "V1-V28 are anonymized PCA components; Time is seconds since the first "
                                                   "transaction in the source file; Amount is the transaction amount."})
        registry.append({k2: meta[k2] for k2 in ["id", "experiment", "algorithm", "imbalance_handling", "strategy", "kind", "threshold"]}
                        | {"path": str(d.relative_to(resolve("."))), "test_average_precision": meta["metrics"]["test"]["average_precision"]})
    reg_path = resolve(cfg["paths"]["models_dir"]) / "registry.json"
    existing = json.loads(reg_path.read_text()) if reg_path.exists() else {"models": [], "default": None}
    existing["models"] = [m for m in existing["models"] if m["strategy"] != strategy] + registry
    if strategy == "stratified":
        existing["default"] = f"{strategy}-F"
    _dump(reg_path, existing)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--strategy", choices=["stratified", "chronological"], default="stratified")
    ap.add_argument("--seeds", type=int, nargs="*", default=[], help="extra seeds for the sensitivity study")
    ap.add_argument("--fresh-prepare", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.strategy, a.seeds, a.fresh_prepare)


if __name__ == "__main__":
    main()
