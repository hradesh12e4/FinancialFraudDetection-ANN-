"""FastAPI backend for the fraud monitoring dashboard.

Run:  uv run uvicorn backend.app.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
import math
import uuid
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from fraud.config import FEATURES, TARGET

from .db import Database, now
from .schemas import (
    BatchPredictRequest,
    ExplainRequest,
    Prediction,
    PredictRequest,
    ReviewUpdate,
    ThresholdConfig,
)
from .service import FraudService, ServiceError
from .settings import settings

SIMULATOR_NOTE = ("Replay of held-out records from the public ULB credit card dataset (September 2013). "
                  "Not connected to any bank or payment network.")


def create_app(db_path: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db = Database(db_path or settings.path(settings.db_path))
        app.state.db = db
        app.state.svc = FraudService(db, settings.path(settings.models_dir), settings.path(settings.experiments_dir),
                                     settings.path(settings.processed_dir))
        yield

    app = FastAPI(title="Fraud Detection API (ANN + SMOTE)", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(ServiceError)
    async def _svc_err(_: Request, e: ServiceError):
        return JSONResponse(status_code=e.status, content={"error": {"code": e.code, "message": e.message}})

    @app.exception_handler(RequestValidationError)
    async def _val_err(_: Request, e: RequestValidationError):
        details = [{"loc": list(x["loc"]), "msg": x["msg"], "type": x["type"]} for x in e.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "validation_error",
                                                                "message": "request failed validation", "details": details}})

    def svc(request: Request) -> FraudService:
        return request.app.state.svc

    def to_predictions(scored: pd.DataFrame, ids=None) -> list[dict]:
        out = []
        for i, (_, r) in enumerate(scored.iterrows()):
            out.append(Prediction(
                id=None if ids is None else ids[i], model_id=r["model_id"], risk_score=float(r["risk_score"]),
                calibrated_probability=None if pd.isna(r["calibrated_probability"]) else float(r["calibrated_probability"]),
                risk_level=r["risk_level"], flagged=bool(r["flagged"]), alert_threshold=float(r["alert_threshold"]),
                review_threshold=float(r["review_threshold"])).model_dump())
        return out

    # ---- health and models ------------------------------------------------------------
    @app.get("/health")
    def health(request: Request):
        s = svc(request)
        return {"status": "ok", "active_model": s.active_model_id(), "models_available": len(s.model_ids()), "time": now()}

    @app.get("/api/models")
    def models(request: Request):
        s = svc(request)
        return {"active": s.active_model_id(), "default": s.registry["default"], "models": s.list_models()}

    @app.put("/api/models/active")
    def set_active(request: Request, body: dict):
        mid = body.get("model_id")
        if not isinstance(mid, str):
            raise ServiceError(422, "validation_error", "model_id (string) is required")
        svc(request).set_active_model(mid)
        return {"active": mid}

    # ---- prediction ---------------------------------------------------------------------
    @app.post("/api/predict")
    def predict(request: Request, body: PredictRequest):
        s = svc(request)
        X = pd.DataFrame([body.transaction.vector()], columns=FEATURES)
        scored = s.score_frame(X, body.model_id)
        ids = s.record(X, scored, "api") if body.log else None
        b = s.bundle(body.model_id)
        return to_predictions(scored, ids)[0] | {"calibration_method": b.calibration_method}

    @app.post("/api/predict/batch")
    def predict_batch(request: Request, body: BatchPredictRequest):
        if len(body.transactions) > settings.max_batch_json_rows:
            raise ServiceError(413, "too_many_rows", f"at most {settings.max_batch_json_rows} rows per JSON batch; use CSV upload")
        s = svc(request)
        X = pd.DataFrame([t.vector() for t in body.transactions], columns=FEATURES)
        scored = s.score_frame(X, body.model_id)
        ids = s.record(X, scored, "api") if body.log else None
        preds = to_predictions(scored, ids)
        return {"count": len(preds), "flagged": int(sum(p["flagged"] for p in preds)), "predictions": preds}

    # ---- CSV upload (background job with progress) ----------------------------------------
    def _process_batch(app_state, job_id: str, df: pd.DataFrame, model_id: str):
        s: FraudService = app_state.svc
        db: Database = app_state.db
        try:
            with db.tx() as c:
                c.execute("UPDATE batch_jobs SET status='running' WHERE id=?", (job_id,))
            chunk = 2000
            flagged = 0
            for start in range(0, len(df), chunk):
                part = df.iloc[start : start + chunk]
                scored = s.score_frame(part, model_id)
                s.record(part, scored, "batch", batch_id=job_id)
                flagged += int(scored["flagged"].sum())
                with db.tx() as c:
                    c.execute("UPDATE batch_jobs SET processed_rows=?, flagged_rows=? WHERE id=?",
                              (start + len(part), flagged, job_id))
            with db.tx() as c:
                c.execute("UPDATE batch_jobs SET status='done' WHERE id=?", (job_id,))
        except Exception as e:  # noqa: BLE001  # pragma: no cover - any failure is surfaced through job status
            with db.tx() as c:
                c.execute("UPDATE batch_jobs SET status='failed', error=? WHERE id=?", (str(e), job_id))

    @app.post("/api/upload/csv", status_code=202)
    async def upload_csv(request: Request, background: BackgroundTasks, file: UploadFile = File(...),
                         model_id: str | None = Query(None)):
        s = svc(request)
        mid = s.bundle(model_id).id
        raw = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw))
        except Exception as e:
            raise ServiceError(400, "invalid_csv", f"could not parse CSV: {e}") from e
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            raise ServiceError(422, "missing_columns", f"CSV is missing required feature columns: {missing}")
        if len(df) == 0:
            raise ServiceError(422, "empty_csv", "CSV has no rows")
        if len(df) > settings.max_upload_rows:
            raise ServiceError(413, "too_many_rows", f"at most {settings.max_upload_rows} rows per upload")
        warnings = []
        extra = [c for c in df.columns if c not in FEATURES]
        if extra:
            warnings.append(f"ignored non-feature columns: {extra}" + (" (labels are never used for scoring)" if TARGET in extra else ""))
        X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        bad = ~np.isfinite(X.to_numpy()).all(axis=1) | (X["Amount"] < 0).to_numpy() | (X["Time"] < 0).to_numpy()
        if bad.any():
            rows = (np.where(bad)[0][:10] + 2).tolist()  # +2: header line and 1-based numbering
            raise ServiceError(422, "invalid_values",
                               f"{int(bad.sum())} rows have missing, non-numeric, infinite or negative Time/Amount values "
                               f"(first CSV lines: {rows})")
        job_id = uuid.uuid4().hex[:12]
        with s.db.tx() as c:
            c.execute("INSERT INTO batch_jobs (id, created_at, filename, status, total_rows, model_id, warnings) "
                      "VALUES (?, ?, ?, 'queued', ?, ?, ?)", (job_id, now(), file.filename, len(X), mid, json.dumps(warnings)))
        background.add_task(_process_batch, request.app.state, job_id, X.reset_index(drop=True), mid)
        return {"job_id": job_id, "rows": len(X), "warnings": warnings, "status_url": f"/api/batch/{job_id}"}

    @app.get("/api/batch")
    def list_batches(request: Request):
        rows = svc(request).db.query("SELECT * FROM batch_jobs ORDER BY created_at DESC LIMIT 50")
        for r in rows:
            r["warnings"] = json.loads(r["warnings"] or "[]")
        return {"jobs": rows}

    @app.get("/api/batch/{job_id}")
    def batch_status(request: Request, job_id: str):
        r = svc(request).db.one("SELECT * FROM batch_jobs WHERE id=?", (job_id,))
        if not r:
            raise ServiceError(404, "not_found", f"batch {job_id} not found")
        r["warnings"] = json.loads(r["warnings"] or "[]")
        r["progress"] = r["processed_rows"] / r["total_rows"] if r["total_rows"] else 1.0
        return r

    @app.get("/api/batch/{job_id}/download")
    def batch_download(request: Request, job_id: str):
        s = svc(request)
        job = s.db.one("SELECT * FROM batch_jobs WHERE id=?", (job_id,))
        if not job:
            raise ServiceError(404, "not_found", f"batch {job_id} not found")
        if job["status"] != "done":
            raise ServiceError(409, "not_ready", f"batch status is {job['status']}")
        rows = s.db.query("SELECT id, features, risk_score, calibrated_probability, risk_level, flagged, alert_threshold, "
                          "model_id FROM transactions WHERE batch_id=? ORDER BY id", (job_id,))
        feats = pd.DataFrame([json.loads(r.pop("features")) for r in rows])[FEATURES]
        out = pd.concat([pd.DataFrame(rows).rename(columns={"id": "transaction_id"}), feats], axis=1)
        buf = io.StringIO()
        out.to_csv(buf, index=False)
        name = f"predictions_{job_id}.csv"
        return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                                 headers={"Content-Disposition": f'attachment; filename="{name}"'})

    # ---- transactions and review -------------------------------------------------------
    @app.get("/api/transactions")
    def list_transactions(
        request: Request,
        source: str | None = Query(None, pattern="^(api|batch|replay)$"),
        flagged: bool | None = None,
        risk_level: str | None = Query(None, pattern="^(low|review|high)$"),
        review_status: str | None = Query(None, pattern="^(unreviewed|confirmed_fraud|legitimate|escalated)$"),
        min_amount: float | None = None,
        max_amount: float | None = None,
        min_score: float | None = None,
        batch_id: str | None = None,
        q: str | None = Query(None, description="transaction id or dataset row"),
        sort: str = Query("id_desc", pattern="^(id_desc|id_asc|score_desc|score_asc|amount_desc|amount_asc)$"),
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
    ):
        where, params = [], []
        for col, val in [("source", source), ("risk_level", risk_level), ("review_status", review_status), ("batch_id", batch_id)]:
            if val is not None:
                where.append(f"{col} = ?")
                params.append(val)
        if flagged is not None:
            where.append("flagged = ?")
            params.append(int(flagged))
        for col, op, val in [("amount", ">=", min_amount), ("amount", "<=", max_amount), ("risk_score", ">=", min_score)]:
            if val is not None:
                where.append(f"{col} {op} ?")
                params.append(val)
        if q:
            if not q.isdigit():
                raise ServiceError(422, "validation_error", "q must be a numeric transaction id or dataset row")
            where.append("(id = ? OR dataset_row = ?)")
            params += [int(q), int(q)]
        order = {"id_desc": "id DESC", "id_asc": "id ASC", "score_desc": "risk_score DESC", "score_asc": "risk_score ASC",
                 "amount_desc": "amount DESC", "amount_asc": "amount ASC"}[sort]
        w = f"WHERE {' AND '.join(where)}" if where else ""
        db = svc(request).db
        total = db.one(f"SELECT COUNT(*) AS n FROM transactions {w}", params)["n"]
        rows = db.query(f"SELECT id, created_at, source, batch_id, dataset_row, amount, time_feature, model_id, risk_score, "
                        f"calibrated_probability, alert_threshold, review_threshold, risk_level, flagged, dataset_label, review_status "
                        f"FROM transactions {w} "
                        f"ORDER BY {order} LIMIT ? OFFSET ?", [*params, limit, offset])
        for r in rows:
            r["flagged"] = bool(r["flagged"])
        return {"total": total, "limit": limit, "offset": offset, "items": rows}

    @app.get("/api/transactions/{tx_id}")
    def get_transaction(request: Request, tx_id: int):
        r = Database.decode(svc(request).db.one("SELECT * FROM transactions WHERE id=?", (tx_id,)))
        if not r:
            raise ServiceError(404, "not_found", f"transaction {tx_id} not found")
        return r

    @app.patch("/api/transactions/{tx_id}/review")
    def review(request: Request, tx_id: int, body: ReviewUpdate):
        db = svc(request).db
        with db.tx() as c:
            cur = c.execute("UPDATE transactions SET review_status=?, analyst_note=?, reviewed_at=? WHERE id=?",
                            (body.review_status, body.analyst_note, now(), tx_id))
            if cur.rowcount == 0:
                raise ServiceError(404, "not_found", f"transaction {tx_id} not found")
        return Database.decode(db.one("SELECT * FROM transactions WHERE id=?", (tx_id,)))

    # ---- explanations ----------------------------------------------------------------------
    @app.post("/api/explain")
    def explain(request: Request, body: ExplainRequest):
        s = svc(request)
        model_id = body.model_id
        if body.transaction_id is not None:
            r = Database.decode(s.db.one("SELECT features, model_id FROM transactions WHERE id=?", (body.transaction_id,)))
            if not r:
                raise ServiceError(404, "not_found", f"transaction {body.transaction_id} not found")
            vector = [r["features"][k] for k in FEATURES]
            model_id = model_id or r["model_id"]
        else:
            vector = body.transaction.vector()
        return s.explain(vector, model_id, body.top_k)

    # ---- thresholds --------------------------------------------------------------------------
    @app.get("/api/config/threshold")
    def get_threshold(request: Request, model_id: str | None = None):
        return svc(request).thresholds(model_id)

    @app.put("/api/config/threshold")
    def put_threshold(request: Request, body: ThresholdConfig):
        return svc(request).set_thresholds(body.model_id, body.alert_threshold, body.review_threshold, body.reset_to_validated)

    # ---- metrics and experiments ----------------------------------------------------------------
    def _results(s: FraudService, strategy: str) -> dict:
        p = s.experiments_dir / strategy / "results.json"
        if not p.exists():
            raise ServiceError(404, "not_found", f"no experiment results for {strategy}")
        return json.loads(p.read_text())

    @app.get("/api/metrics")
    def metrics(request: Request, strategy: str = Query("stratified", pattern="^(stratified|chronological)$")):
        s = svc(request)
        res = _results(s, strategy)
        boot_p = s.experiments_dir / strategy / "bootstrap.json"
        boot = json.loads(boot_p.read_text()) if boot_p.exists() else {}
        exps = {}
        for k, e in res["experiments"].items():
            hist_dir = {"C": "C_ann_plain", "D": "D_ann_class_weight"}.get(k)
            if k in ("E", "F"):
                hist_dir = f"smote_{res['smote_sweep']['selected_ratio']:g}"
            history = None
            if hist_dir and (s.experiments_dir / strategy / "runs" / hist_dir / "history.json").exists():
                history = json.loads((s.experiments_dir / strategy / "runs" / hist_dir / "history.json").read_text())["history"]
            exps[k] = {x: e[x] for x in ["experiment", "algorithm", "imbalance_handling", "threshold", "test", "validation",
                                         "test_at_validation_max_f1_threshold", "latency", "curves_test"]} | {
                "bootstrap_95": boot.get(k),
                "calibration": {x: e["calibration"][x] for x in ["selected", "cross_fitted_validation", "test_raw",
                                                                  "test_calibrated", "reliability_test_raw",
                                                                  "reliability_test_calibrated"]},
                "training": {x: v for x, v in e["training"].items() if x != "history"},
                "history": history,
            }
        sweep = {r: {"smote": v["smote"], "validation": {x: v["validation"][x] for x in ["average_precision", "pr_auc_trapezoid", "roc_auc", "at_0.5", "max_f1"]},
                     "epochs_run": v["training"]["epochs_run"], "train_seconds": v["training"]["train_seconds"]}
                 for r, v in res["smote_sweep"].items() if isinstance(v, dict)}
        return {"strategy": strategy, "created_utc": res["created_utc"], "data": res["data"], "experiments": exps,
                "smote_sweep": sweep, "selected_smote_ratio": res["smote_sweep"]["selected_ratio"],
                "threshold_sweep_validation_F": res["threshold_sweep_validation_F"],
                "seed_sensitivity": res["seed_sensitivity"], "cv_fold_resampling": res["cv_fold_resampling"],
                "notes": res["notes"]}

    @app.get("/api/experiments")
    def experiments(request: Request):
        s = svc(request)
        out = []
        for strategy in ("stratified", "chronological"):
            p = s.experiments_dir / strategy / "results.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text())
            out.append({"strategy": strategy, "created_utc": res["created_utc"], "config_sha256": res["config_sha256"],
                        "dataset_sha256": res["dataset_sha256"], "data": res["data"],
                        "selected_smote_ratio": res["smote_sweep"]["selected_ratio"],
                        "results": {k: {"algorithm": e["algorithm"], "imbalance_handling": e["imbalance_handling"],
                                        "threshold": e["threshold"], **{m: e["test"][m] for m in
                                        ["average_precision", "pr_auc_trapezoid", "roc_auc", "precision", "recall", "f1",
                                         "mcc", "fpr", "fnr", "confusion_matrix"]},
                                        "latency_single_row_ms": e["latency"]["single_row_ms_median"]}
                                    for k, e in res["experiments"].items()}})
        shap_p = s.experiments_dir / "stratified" / "shap_F.json"
        return {"experiments": out, "shap_global": json.loads(shap_p.read_text()) if shap_p.exists() else None}

    # ---- dashboard overview -------------------------------------------------------------------
    @app.get("/api/stats/overview")
    def overview(request: Request, source: str | None = Query(None, pattern="^(api|batch|replay)$")):
        db = svc(request).db
        w, p = ("WHERE source = ?", [source]) if source else ("", [])
        tot = db.one(f"SELECT COUNT(*) n, COALESCE(SUM(flagged),0) f, COALESCE(SUM(risk_level='review'),0) r, "
                     f"COALESCE(SUM(review_status!='unreviewed'),0) reviewed FROM transactions {w}", p)
        by_source = db.query("SELECT source, COUNT(*) n, SUM(flagged) f FROM transactions GROUP BY source")
        scores = np.array([r["risk_score"] for r in db.query(f"SELECT risk_score FROM transactions {w}", p)])
        edges = [0, 0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0000001]
        hist = np.histogram(scores, bins=edges)[0].tolist() if len(scores) else [0] * (len(edges) - 1)
        # Trend: by the dataset's own Time (hour index) for replayed records, by insertion order otherwise.
        trend = db.query(f"SELECT CAST(time_feature / 3600 AS INTEGER) hour, COUNT(*) n, SUM(flagged) f "
                         f"FROM transactions {w} GROUP BY hour ORDER BY hour", p)
        labelled = db.one(f"SELECT SUM(flagged AND dataset_label=1) tp, SUM(flagged AND dataset_label=0) fp, "
                          f"SUM(NOT flagged AND dataset_label=1) fn, COUNT(dataset_label) n FROM transactions {w}", p)
        return {
            "total": tot["n"], "flagged": tot["f"], "review_band": tot["r"], "reviewed": tot["reviewed"],
            "alert_rate": (tot["f"] / tot["n"]) if tot["n"] else 0.0,
            "by_source": by_source,
            "score_histogram": {"edges": [min(e, 1.0) for e in edges], "counts": hist},
            "trend_by_dataset_hour": trend,
            "replay_ground_truth": labelled if labelled and labelled["n"] else None,
        }

    # ---- replay simulator ------------------------------------------------------------------
    @app.post("/api/replay/next")
    def replay_next(request: Request, n: int = Query(10, ge=1, le=500), model_id: str | None = None):
        s = svc(request)
        ids = s.replay_next(n, model_id)
        rows = [Database.decode(s.db.one("SELECT * FROM transactions WHERE id=?", (i,))) for i in ids]
        for r in rows:
            r.pop("features", None)
        return {"note": SIMULATOR_NOTE, "items": rows, "position": s.db.get_setting("replay_position", 0),
                "total": len(s.replay_source())}

    @app.get("/api/replay/status")
    def replay_status(request: Request):
        s = svc(request)
        return {"note": SIMULATOR_NOTE, "position": s.db.get_setting("replay_position", 0), "total": len(s.replay_source())}

    @app.post("/api/replay/reset")
    def replay_reset(request: Request):
        svc(request).db.set_setting("replay_position", 0)
        return {"position": 0}

    @app.get("/api/sample")
    def sample(request: Request, label: int | None = Query(None, ge=0, le=1)):
        """A random held-out test record (features only) to prefill the single-prediction form."""
        df = svc(request).replay_source()
        pool = df if label is None else df[df["Class"] == label]
        r = pool.sample(1).iloc[0]
        return {"dataset_row": int(r["dataset_row"]), "dataset_label": int(r["Class"]),
                "transaction": {k: float(r[k]) for k in FEATURES},
                "note": "Held-out test record from the public dataset; the label is shown for demonstration only."}

    _ = math  # keep import for numeric helpers
    return app


app = create_app()
