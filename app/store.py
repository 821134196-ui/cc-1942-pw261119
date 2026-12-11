"""SQLite persistence for fit jobs.

One database file holds: jobs (status, request, result), and a per-minute
availability heartbeat used by the service-level indicator (SLO) report.
Uses only the standard library so the fit worker stays lightweight.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id            TEXT PRIMARY KEY,
    status        TEXT NOT NULL,            -- queued | running | succeeded | failed | rejected
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    started_at    REAL,
    finished_at   REAL,
    request       TEXT NOT NULL,            -- JSON
    result        TEXT,                     -- JSON
    error_code    TEXT,
    error_message TEXT,
    error_details TEXT,                     -- JSON
    enqueued_ms   REAL,
    run_ms        REAL,
    peak_rss_mib  REAL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);

CREATE TABLE IF NOT EXISTS probes (
    minute      INTEGER PRIMARY KEY,        -- unix minute
    ok          INTEGER NOT NULL,
    latency_ms  REAL NOT NULL
);
"""


class Store:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._lock = threading.Lock()
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    # --- jobs ---------------------------------------------------------

    def create_job(self, request: dict) -> str:
        job_id = uuid.uuid4().hex
        now = time.time()
        with self._lock, self.connection() as conn:
            conn.execute(
                "INSERT INTO jobs (id, status, created_at, updated_at, request) VALUES (?,?,?,?,?)",
                (job_id, "queued", now, now, json.dumps(request)),
            )
        return job_id

    def mark_enqueued(self, job_id: str, enqueued_ms: float) -> None:
        """Record the confirmation latency without touching the status.

        The job keeps status ``queued`` until a worker picks it up; only the
        enqueue latency (the SLO quantity) is persisted on the request path.
        """
        with self._lock, self.connection() as conn:
            conn.execute(
                "UPDATE jobs SET enqueued_ms=? WHERE id=?", (enqueued_ms, job_id)
            )

    def mark_running(self, job_id: str, enqueued_ms: float | None = None) -> None:
        now = time.time()
        with self._lock, self.connection() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, started_at=?, updated_at=?, enqueued_ms=? WHERE id=?",
                ("running", now, now, enqueued_ms, job_id),
            )

    def mark_succeeded(self, job_id: str, result: dict, run_ms: float, peak_rss_mib: float | None) -> None:
        now = time.time()
        with self._lock, self.connection() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, updated_at=?, finished_at=?, result=?, run_ms=?, "
                "peak_rss_mib=? WHERE id=?",
                ("succeeded", now, now, json.dumps(result), run_ms, peak_rss_mib, job_id),
            )

    def mark_failed(
        self,
        job_id: str,
        code: str,
        message: str,
        details: dict | None = None,
        run_ms: float | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self.connection() as conn:
            conn.execute(
                "UPDATE jobs SET status=?, updated_at=?, finished_at=?, error_code=?, "
                "error_message=?, error_details=?, run_ms=? WHERE id=?",
                ("failed", now, now, code, message, json.dumps(details or {}), run_ms, job_id),
            )

    def get_job(self, job_id: str) -> dict | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def list_jobs(self, limit: int = 50) -> list[dict]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id, status, created_at, updated_at, error_code, enqueued_ms, run_ms "
                "FROM jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def queue_depth(self) -> int:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued','running')"
            ).fetchone()
        return int(row["n"])

    def pending_job_ids(self) -> list[str]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE status='queued' ORDER BY created_at"
            ).fetchall()
        return [r["id"] for r in rows]

    def purge_old(self, older_than_hours: float) -> int:
        cutoff = time.time() - older_than_hours * 3600.0
        with self._lock, self.connection() as conn:
            cur = conn.execute("DELETE FROM jobs WHERE created_at < ?", (cutoff,))
        return int(cur.rowcount or 0)

    # --- SLO probes ---------------------------------------------------

    def record_probe(self, ok: bool, latency_ms: float) -> None:
        minute = int(time.time() // 60)
        with self._lock, self.connection() as conn:
            conn.execute(
                "INSERT INTO probes (minute, ok, latency_ms) VALUES (?,?,?) "
                "ON CONFLICT(minute) DO UPDATE SET "
                "ok = MIN(ok, excluded.ok),"
                "latency_ms = MAX(latency_ms, excluded.latency_ms)",
                (minute, 1 if ok else 0, latency_ms),
            )

    def probe_history(self, minutes: int) -> list[sqlite3.Row]:
        since = int(time.time() // 60) - minutes
        with self.connection() as conn:
            return conn.execute(
                "SELECT minute, ok, latency_ms FROM probes WHERE minute >= ? ORDER BY minute",
                (since,),
            ).fetchall()


def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "request": json.loads(row["request"]),
        "result": json.loads(row["result"]) if row["result"] else None,
        "error": (
            {
                "code": row["error_code"],
                "message": row["error_message"],
                "details": json.loads(row["error_details"]) if row["error_details"] else {},
            }
            if row["error_code"]
            else None
        ),
        "enqueued_ms": row["enqueued_ms"],
        "run_ms": row["run_ms"],
        "peak_rss_mib": row["peak_rss_mib"],
    }
