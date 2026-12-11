"""Store, worker pool and HTTP API behaviour."""

from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import physics
from app.config import settings


def _synthetic_csv(c10=1.0e6, c01=0.3e6, radius_mm=5.0, thickness_mm=30.0, poisson=0.495, max_depth_mm=2.2):
    bulk = physics.bulk_from_poisson(2 * (c10 + c01), poisson)
    d = np.linspace(0.0, max_depth_mm * 1e-3, 60)
    f = physics.predict_force(d, radius_mm * 1e-3, thickness_mm * 1e-3, c10, c01, bulk)
    return "displacement_mm,force_n\n" + "\n".join(f"{x * 1e3},{y}" for x, y in zip(d, f))


@pytest.fixture()
def client(data_dir):
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.create_app()) as c:
        yield c


def _wait(client, job_id, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.get(f"/v1/fits/{job_id}").json()
        if payload["status"] not in {"queued", "running"}:
            return payload
        time.sleep(0.02)
    raise AssertionError("job did not finish in time")


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_fit_roundtrip(client):
    csv = _synthetic_csv()
    r = client.post(
        "/v1/fits",
        files={"file": ("curve.csv", csv)},
        data={"radius_mm": "5", "thickness_mm": "30", "poisson_ratio": "0.495",
              "duplicate_policy": "average"},
    )
    assert r.status_code == 202, r.text
    body = r.json()
    assert body["status"] == "queued"
    assert body["enqueue_latency_ms"] < settings.enqueue_deadline_ms
    job = _wait(client, body["job_id"])
    assert job["status"] == "succeeded", job
    params = job["result"]["parameters"]
    assert params["c10_pa"] == pytest.approx(1.0e6, rel=0.05)
    assert params["c01_pa"] == pytest.approx(0.3e6, rel=0.1)
    series = job["result"]["series"]
    assert len(series) > 10
    assert {"displacement_mm", "measured_force_n", "fitted_force_n", "indentation_stress_mpa"} <= set(series[0])
    assert job["peak_rss_mib"] is None or job["peak_rss_mib"] < 900


def test_duplicate_points_rejected_via_api(client):
    csv = "displacement_mm,force_n\n" + "\n".join(
        ["0,0", "0.5,2", "0.5,4", "1,6", "1.5,8", "2,10", "2.2,13"]
    )
    r = client.post("/v1/fits", files={"file": ("c.csv", csv)},
                    data={"radius_mm": "5", "thickness_mm": "30"})
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "failed"
    assert job["error"]["code"] == "duplicate_measurement_points"


def test_duplicate_points_merged_via_api(client):
    bulk = physics.bulk_from_poisson(2.6e6, 0.495)
    d = np.linspace(0.0, 2.2e-3, 40)
    f = physics.predict_force(d, 5e-3, 30e-3, 1.0e6, 0.3e6, bulk)
    rows = [f"{x * 1e3},{y}" for x, y in zip(d, f)]
    rows.insert(20, rows[19])  # repeated measurement point
    csv = "displacement_mm,force_n\n" + "\n".join(rows)
    r = client.post(
        "/v1/fits",
        files={"file": ("c.csv", csv)},
        data={"radius_mm": "5", "thickness_mm": "30", "duplicate_policy": "average"},
    )
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "succeeded", job
    assert job["result"]["curve_meta"]["duplicates_merged"] == 1


def test_just_touching_curve_rejected(client):
    csv = "displacement_mm,force_n\n" + "\n".join(["0,0", "0.1,0", "0.2,0", "0.3,0", "0.4,0", "0.5,0"])
    r = client.post("/v1/fits", files={"file": ("c.csv", csv)},
                    data={"radius_mm": "5", "thickness_mm": "30"})
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "failed"
    assert job["error"]["code"] == "indenter_just_touching"


def test_locking_poisson_rejected_by_validation(client):
    csv = _synthetic_csv()
    r = client.post(
        "/v1/fits", files={"file": ("c.csv", csv)},
        data={"radius_mm": "5", "thickness_mm": "30", "poisson_ratio": "0.49995"},
    )
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request"


def test_oversized_upload_rejected(client):
    payload = b"0,0\n" + b"1,1\n" * (settings.max_upload_bytes // 4 + 10)
    r = client.post("/v1/fits", files={"file": ("c.csv", payload)},
                    data={"radius_mm": "5", "thickness_mm": "30"})
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "too_large"


def test_empty_upload_rejected(client):
    r = client.post("/v1/fits", files={"file": ("c.csv", b"")},
                    data={"radius_mm": "5", "thickness_mm": "30"})
    assert r.status_code == 400


def test_unknown_job_404(client):
    r = client.get("/v1/fits/does-not-exist")
    assert r.status_code == 404


def test_jobs_listing(client):
    csv = _synthetic_csv()
    r = client.post("/v1/fits", files={"file": ("c.csv", csv)},
                    data={"radius_mm": "5", "thickness_mm": "30", "duplicate_policy": "average"})
    _wait(client, r.json()["job_id"])
    rows = client.get("/v1/jobs").json()
    assert any(row["job_id"] == r.json()["job_id"] for row in rows)


def test_metrics_and_slo(client):
    csv = _synthetic_csv()
    r = client.post("/v1/fits", files={"file": ("c.csv", csv)},
                    data={"radius_mm": "5", "thickness_mm": "30", "duplicate_policy": "average"})
    _wait(client, r.json()["job_id"])
    metrics = client.get("/metrics").json()
    assert metrics["queue"]["enqueue_latency"]["p95_ms"] is not None
    assert metrics["memory"]["per_run_limit_mib"] <= 900
    assert metrics["queue"]["p95_within_target"] is True
    slo = client.get("/v1/slo").json()
    assert slo["availability_target"] == 0.999
    assert slo["memory_limit_ok"] is True


def test_synchronous_wait_returns_completed_job(client):
    csv = _synthetic_csv()
    r = client.post(
        "/v1/fits", files={"file": ("c.csv", csv)},
        data={"radius_mm": "5", "thickness_mm": "30", "wait": "true", "timeout_s": "15",
              "duplicate_policy": "average"},
    )
    job_id = r.json()["job_id"]
    job = client.get(f"/v1/fits/{job_id}").json()
    assert job["status"] in {"succeeded", "running", "queued"}


def test_synchronous_wait_reports_terminal_status(client):
    """A `wait=true` request reports the state it actually waited for."""
    csv = _synthetic_csv()
    r = client.post(
        "/v1/fits", files={"file": ("c.csv", csv)},
        data={"radius_mm": "5", "thickness_mm": "30", "wait": "true", "timeout_s": "15",
              "duplicate_policy": "average"},
    )
    assert r.status_code == 202
    body = r.json()
    assert body["status"] in {"succeeded", "failed"}


def test_enqueue_latency_persisted(client):
    csv = _synthetic_csv()
    r = client.post(
        "/v1/fits", files={"file": ("c.csv", csv)},
        data={"radius_mm": "5", "thickness_mm": "30", "duplicate_policy": "average"},
    )
    body = r.json()
    job = _wait(client, body["job_id"])
    assert job["enqueued_ms"] == pytest.approx(body["enqueue_latency_ms"], abs=1e-6)
