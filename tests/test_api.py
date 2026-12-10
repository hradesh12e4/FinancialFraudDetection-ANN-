"""Integration tests for the FastAPI backend against the trained artifacts.

Skipped when models/registry.json does not exist (run the training pipeline first).
"""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud.config import FEATURES, PROJECT_ROOT

pytestmark = pytest.mark.requires_models
if not (PROJECT_ROOT / "models" / "registry.json").exists():
    pytest.skip("trained models not available", allow_module_level=True)

from backend.app.main import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app = create_app(db_path=str(tmp_path_factory.mktemp("db") / "test.db"))
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def test_rows():
    return pd.read_csv(PROJECT_ROOT / "data/processed/stratified/test_raw.csv")


def tx(row) -> dict:
    return {k: float(row[k]) for k in FEATURES}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_models_listing(client):
    body = client.get("/api/models").json()
    ids = [m["id"] for m in body["models"]]
    assert body["active"] in ids and "stratified-F" in ids


def test_predict_matches_offline_scores(client, test_rows):
    """API scoring must equal the offline pipeline (same preprocessor, feature order and model)."""
    import numpy as np

    from fraud.inference.bundle import load_bundle

    b = load_bundle(PROJECT_ROOT / "models/stratified/F")
    rows = test_rows.iloc[:20]
    offline = b.score(rows[FEATURES])
    api = [client.post("/api/predict", json={"transaction": tx(r), "model_id": "stratified-F", "log": False}).json()["risk_score"]
           for _, r in rows.iterrows()]
    np.testing.assert_allclose(api, offline, rtol=1e-5, atol=1e-6)


def test_predict_flags_follow_threshold(client, test_rows):
    fraud = test_rows[test_rows["Class"] == 1].iloc[0]
    r = client.post("/api/predict", json={"transaction": tx(fraud)}).json()
    assert r["flagged"] == (r["risk_score"] >= r["alert_threshold"])
    assert r["risk_level"] in {"low", "review", "high"}
    assert r["id"] is not None


def test_predict_rejects_label_and_unknown_fields(client, test_rows):
    body = tx(test_rows.iloc[0]) | {"Class": 1}
    r = client.post("/api/predict", json={"transaction": body})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_predict_rejects_missing_feature(client, test_rows):
    body = tx(test_rows.iloc[0])
    body.pop("V7")
    assert client.post("/api/predict", json={"transaction": body}).status_code == 422


def test_predict_rejects_negative_amount(client, test_rows):
    body = tx(test_rows.iloc[0]) | {"Amount": -1}
    assert client.post("/api/predict", json={"transaction": body}).status_code == 422


def test_batch_predict(client, test_rows):
    rows = [tx(r) for _, r in test_rows.iloc[:50].iterrows()]
    body = client.post("/api/predict/batch", json={"transactions": rows}).json()
    assert body["count"] == 50 and len(body["predictions"]) == 50


def test_unknown_model_is_404(client, test_rows):
    r = client.post("/api/predict", json={"transaction": tx(test_rows.iloc[0]), "model_id": "nope"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_model"


def test_threshold_roundtrip(client):
    cur = client.get("/api/config/threshold").json()
    r = client.put("/api/config/threshold", json={"alert_threshold": 0.7, "review_threshold": 0.3})
    assert r.status_code == 200 and r.json()["alert_threshold"] == 0.7 and r.json()["source"] == "custom"
    bad = client.put("/api/config/threshold", json={"alert_threshold": 0.2, "review_threshold": 0.3})
    assert bad.status_code == 422
    reset = client.put("/api/config/threshold", json={"reset_to_validated": True}).json()
    assert reset["alert_threshold"] == cur["validated"]["alert_threshold"] and reset["source"] == "validation"


def test_csv_upload_progress_and_download(client, test_rows):
    df = test_rows.iloc[:300].copy()
    buf = io.StringIO()
    df.to_csv(buf, index=False)  # includes dataset_row and Class: must be ignored, with a warning
    r = client.post("/api/upload/csv", files={"file": ("sample.csv", buf.getvalue(), "text/csv")})
    assert r.status_code == 202, r.text
    job = r.json()
    assert any("Class" in w for w in job["warnings"])
    status = client.get(f"/api/batch/{job['job_id']}").json()  # TestClient runs background tasks before returning
    assert status["status"] == "done" and status["processed_rows"] == 300
    dl = client.get(f"/api/batch/{job['job_id']}/download")
    assert dl.status_code == 200
    out = pd.read_csv(io.StringIO(dl.text))
    assert len(out) == 300 and {"risk_score", "flagged", *FEATURES} <= set(out.columns)


def test_csv_upload_rejects_missing_columns(client):
    r = client.post("/api/upload/csv", files={"file": ("bad.csv", "Time,Amount\n1,2\n", "text/csv")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "missing_columns"


def test_csv_upload_rejects_bad_values(client, test_rows):
    df = test_rows.iloc[:5][FEATURES].copy()
    df.loc[df.index[2], "V3"] = "abc"
    r = client.post("/api/upload/csv", files={"file": ("bad.csv", df.to_csv(index=False), "text/csv")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_values"


def test_replay_and_review_workflow(client):
    r = client.post("/api/replay/next?n=25").json()
    assert len(r["items"]) == 25 and "Not connected" in r["note"]
    assert all(i["source"] == "replay" and i["dataset_label"] in (0, 1) for i in r["items"])
    tid = r["items"][0]["id"]
    upd = client.patch(f"/api/transactions/{tid}/review", json={"review_status": "escalated", "analyst_note": "check"})
    assert upd.status_code == 200 and upd.json()["review_status"] == "escalated"
    assert client.patch(f"/api/transactions/{tid}/review", json={"review_status": "bogus"}).status_code == 422
    lst = client.get("/api/transactions?source=replay&limit=10").json()
    assert lst["total"] >= 25 and len(lst["items"]) == 10
    detail = client.get(f"/api/transactions/{tid}").json()
    assert set(FEATURES) == set(detail["features"])


def test_overview_counts_are_consistent(client):
    o = client.get("/api/stats/overview").json()
    lst = client.get("/api/transactions?limit=1").json()
    assert o["total"] == lst["total"]
    assert sum(o["score_histogram"]["counts"]) == o["total"]


def test_explain_is_additive(client, test_rows):
    fraud = test_rows[test_rows["Class"] == 1].iloc[0]
    r = client.post("/api/explain", json={"transaction": tx(fraud), "top_k": 5})
    assert r.status_code == 200, r.text
    e = r.json()
    assert len(e["contributions"]) == 5 and e["additivity_error"] < 1e-3
    assert "anonymized" in e["note"]


def test_explain_by_transaction_id(client):
    tid = client.post("/api/replay/next?n=1").json()["items"][0]["id"]
    r = client.post("/api/explain", json={"transaction_id": tid, "top_k": 3})
    assert r.status_code == 200, r.text
    assert len(r.json()["contributions"]) == 3
    assert client.post("/api/explain", json={"transaction_id": 10**9}).status_code == 404


def test_metrics_and_experiments(client):
    m = client.get("/api/metrics").json()
    assert set(m["experiments"]) == set("ABCDEF")
    assert "pr" in m["experiments"]["F"]["curves_test"]
    e = client.get("/api/experiments").json()
    assert e["experiments"][0]["strategy"] == "stratified"
