"""Operational guarantees: enqueue p95, memory cap, queue bounds, SLO maths."""

from __future__ import annotations

import time

import numpy as np
import pytest

from app import physics
from app.config import settings
from app.worker import FitPool, MetricRing, QueueFull


def test_metric_ring_percentiles():
    ring = MetricRing(size=1000)
    for value in range(1, 101):
        ring.add(float(value))
    snap = ring.snapshot()
    assert snap["count"] == 100
    assert 94.0 <= snap["p95_ms"] <= 96.0
    assert 49.0 <= snap["p50_ms"] <= 51.0
    assert snap["p99_ms"] >= snap["p95_ms"]


def test_metric_ring_wraps():
    ring = MetricRing(size=10)
    for value in range(50):
        ring.add(float(value))
    snap = ring.snapshot()
    assert snap["count"] == 10
    # Only the most recent ten values (40..49) are retained.
    assert snap["p50_ms"] >= 40.0


def test_store_lifecycle(tmp_path):
    from app.store import Store

    store = Store(tmp_path / "jobs.db")
    job_id = store.create_job({"radius_mm": 5.0})
    assert store.get_job(job_id)["status"] == "queued"
    store.mark_running(job_id, enqueued_ms=3.0)
    assert store.get_job(job_id)["status"] == "running"
    store.mark_succeeded(job_id, {"parameters": {"c10_pa": 1.0}}, run_ms=12.0, peak_rss_mib=80.0)
    job = store.get_job(job_id)
    assert job["status"] == "succeeded"
    assert job["result"]["parameters"]["c10_pa"] == 1.0
    assert job["peak_rss_mib"] == 80.0
    assert store.queue_depth() == 0


def test_store_failure_records_code(tmp_path):
    from app.store import Store

    store = Store(tmp_path / "jobs.db")
    job_id = store.create_job({})
    store.mark_failed(job_id, "negative_jacobian", "bad", {"min_jacobian": 0.01})
    job = store.get_job(job_id)
    assert job["status"] == "failed"
    assert job["error"]["code"] == "negative_jacobian"
    assert job["error"]["details"]["min_jacobian"] == 0.01


def test_store_probe_availability(tmp_path):
    from app.main import _availability
    from app.store import Store

    class Stub:
        def __init__(self, store):
            self.store = store

    s = Store(tmp_path / "jobs.db")
    # Probes are keyed by wall-clock minute, so heartbeat within one minute.
    for i in range(500):
        s.record_probe(ok=True, latency_ms=1.0)
    s.record_probe(ok=False, latency_ms=1.0)
    report = _availability(Stub(s), 0.999, 30)
    # One minute observed, and that minute carries a failed probe.
    assert report["minutes_observed"] == 1
    assert report["minutes_failed"] == 1
    assert report["measured"] == 0.0
    # The budget is the monthly allowance (30 d * 24 * 60 * 0.1 % = 43.2 min),
    # not the observed window; one failed minute consumes 1/43.2 of it.
    assert report["error_budget_minutes"] == pytest.approx(43.2)
    assert report["budget_consumed_minutes"] == 1.0
    assert report["error_budget_remaining"] == pytest.approx(1.0 - 1.0 / 43.2)


def test_availability_all_ok(tmp_path):
    from app.main import _availability
    from app.store import Store

    class Stub:
        def __init__(self, store):
            self.store = store

    s = Store(tmp_path / "jobs.db")
    for _ in range(10):
        s.record_probe(ok=True, latency_ms=1.0)
    report = _availability(Stub(s), 0.999, 30)
    assert report["measured"] == 1.0
    assert report["error_budget_remaining"] == 1.0


def test_queue_capacity_rejects(tmp_path, monkeypatch):
    """A full queue raises QueueFull instead of growing without bound."""
    from app.store import Store

    monkeypatch.setattr(settings.__class__, "queue_capacity", property(lambda self: 1), raising=False)
    store = Store(tmp_path / "j.db")
    pool = FitPool(store)
    try:
        with pool._lock:
            pool._inflight.add("fake")
        with pytest.raises(QueueFull):
            pool.submit("other", {})
    finally:
        pool.shutdown()


def test_default_memory_limit_is_900_mib():
    assert settings.memory_limit_mib <= 900


def test_real_worker_peak_rss_under_limit(tmp_path, monkeypatch):
    """Run a real fit in a forked worker and check its measured peak RSS."""
    import numpy as np

    from app import physics, worker
    from app.store import Store

    csv = "displacement_mm,force_n\n" + "\n".join(
        f"{x},{y}"
        for x, y in zip(
            np.linspace(0.0, 2.2, 400),
            physics.predict_force(
                np.linspace(0.0, 2.2e-3, 400), 5e-3, 30e-3, 1e6, 0.3e6,
                physics.bulk_from_poisson(2.6e6, 0.495),
            ),
        )
    )
    payload = {
        "content": csv.encode(),
        "filename": "c.csv",
        "radius_mm": 5.0,
        "thickness_mm": 30.0,
        "poisson_ratio": 0.495,
        "duplicate_policy": "average",
    }
    pool = FitPool(Store(tmp_path / "j.db"))
    try:
        job_id = pool.store.create_job({})
        pool.submit(job_id, payload)
        import time

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            job = pool.store.get_job(job_id)
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.02)
    finally:
        pool.shutdown()
    assert job["status"] == "succeeded", job
    assert job["peak_rss_mib"] is not None
    assert job["peak_rss_mib"] < settings.memory_limit_mib


def test_worker_applies_rlimit(monkeypatch):
    import resource

    from app import worker

    recorded = {}

    def fake_setrlimit(which, limits):
        recorded[which] = limits

    monkeypatch.setattr(resource, "setrlimit", fake_setrlimit)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    worker._limit_memory()
    assert resource.RLIMIT_AS in recorded
    soft = recorded[resource.RLIMIT_AS][0]
    assert soft == settings.memory_limit_bytes


def test_memory_limit_exceeded_is_reported(tmp_path):
    """A MemoryError inside a job becomes an explainable failure, not a crash."""
    from app import worker

    payload = {
        "content": b"0,0\n1,1\n2,4\n3,9\n4,16\n5,25\n",
        "filename": "c.csv",
        "radius_mm": 5.0,
        "thickness_mm": 30.0,
        "poisson_ratio": 0.495,
        "duplicate_policy": "average",
    }

    import numpy as _np

    original = worker.parse_bytes

    def boom(*args, **kwargs):
        raise MemoryError()

    worker.parse_bytes = boom
    try:
        outcome = worker.run_fit_job(payload)
    finally:
        worker.parse_bytes = original
    assert outcome["ok"] is False
    assert outcome["code"] == "memory_limit_exceeded"


def test_enqueue_latency_budget_in_api(client_factory):
    """Enqueue confirmation stays under the 40 ms p95 target.

    The target applies to the server-side enqueue path (store insert +
    process-pool submit), which is what ``enqueue_latency_ms`` reports.  The
    in-process TestClient adds its own ASGI/multipart overhead that is not
    present on a real socket; that overhead is measured separately by the
    live-server smoke script.
    """
    client = client_factory()
    bulk = physics.bulk_from_poisson(2.6e6, 0.495)
    d = np.linspace(0.0, 2.2e-3, 60)
    f = physics.predict_force(d, 5e-3, 30e-3, 1.0e6, 0.3e6, bulk)
    csv = "displacement_mm,force_n\n" + "\n".join(f"{x * 1e3},{y}" for x, y in zip(d, f))
    server_latencies = []
    for _ in range(10):
        r = client.post(
            "/v1/fits",
            files={"file": ("c.csv", csv)},
            data={"radius_mm": "5", "thickness_mm": "30", "duplicate_policy": "average"},
        )
        assert r.status_code == 202
        server_latencies.append(r.json()["enqueue_latency_ms"])
    p95 = float(np.percentile(server_latencies, 95))
    assert p95 < settings.enqueue_deadline_ms
    metrics = client.get("/metrics").json()["queue"]
    assert metrics["p95_within_target"] is True
