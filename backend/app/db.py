"""SQLite persistence for predictions, review workflow, batch jobs and runtime settings."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL CHECK (source IN ('api', 'batch', 'replay')),
    batch_id TEXT,
    dataset_row INTEGER,
    features TEXT NOT NULL,
    amount REAL NOT NULL,
    time_feature REAL NOT NULL,
    model_id TEXT NOT NULL,
    risk_score REAL NOT NULL,
    calibrated_probability REAL,
    alert_threshold REAL NOT NULL,
    review_threshold REAL NOT NULL,
    risk_level TEXT NOT NULL CHECK (risk_level IN ('low', 'review', 'high')),
    flagged INTEGER NOT NULL,
    dataset_label INTEGER,
    review_status TEXT NOT NULL DEFAULT 'unreviewed'
        CHECK (review_status IN ('unreviewed', 'confirmed_fraud', 'legitimate', 'escalated')),
    analyst_note TEXT,
    reviewed_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_tx_flagged ON transactions (flagged, review_status);
CREATE INDEX IF NOT EXISTS ix_tx_source ON transactions (source);
CREATE INDEX IF NOT EXISTS ix_tx_batch ON transactions (batch_id);

CREATE TABLE IF NOT EXISTS batch_jobs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    filename TEXT,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    total_rows INTEGER NOT NULL,
    processed_rows INTEGER NOT NULL DEFAULT 0,
    flagged_rows INTEGER NOT NULL DEFAULT 0,
    model_id TEXT NOT NULL,
    error TEXT,
    warnings TEXT
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def query(self, sql: str, params=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params=()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # ---- settings -------------------------------------------------------------------
    def get_setting(self, key: str, default=None):
        r = self.one("SELECT value FROM app_settings WHERE key = ?", (key,))
        return json.loads(r["value"]) if r else default

    def set_setting(self, key: str, value) -> None:
        with self.tx() as c:
            c.execute("INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                      (key, json.dumps(value)))

    # ---- transactions ---------------------------------------------------------------
    def insert_predictions(self, rows: list[dict]) -> list[int]:
        cols = ["created_at", "source", "batch_id", "dataset_row", "features", "amount", "time_feature", "model_id",
                "risk_score", "calibrated_probability", "alert_threshold", "review_threshold", "risk_level", "flagged",
                "dataset_label"]
        sql = f"INSERT INTO transactions ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        ids = []
        with self.tx() as c:
            for r in rows:
                cur = c.execute(sql, [r.get(k) for k in cols])
                ids.append(cur.lastrowid)
        return ids

    @staticmethod
    def decode(row: dict | None) -> dict | None:
        if row is None:
            return None
        row = dict(row)
        if "features" in row:
            row["features"] = json.loads(row["features"])
        if "flagged" in row:
            row["flagged"] = bool(row["flagged"])
        return row
