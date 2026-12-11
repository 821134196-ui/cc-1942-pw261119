"""Fit worker pool: bounded queue, per-run memory cap, SLO instrumentation.

Memory guarantee
----------------
Every worker process is forked with ``RLIMIT_AS`` set to
``settings.memory_limit_mib`` (default 900 MiB).  Exceeding it surfaces as a
``MemoryError`` inside the worker, which is reported as the explainable
``memory_limit_exceeded`` error instead of taking the service down.  The peak
resident set of each run is measured and stored with the job.

Queue latency guarantee
-----------------------
Enqueueing does two bounded operations: one SQLite insert and one
``ProcessPoolExecutor.submit``.  No parsing, validation or fitting happens on
the request path, so the confirmation latency stays in the low milliseconds.
A fixed-size ring buffer records every enqueue so the p95 can be read from
``/metrics`` (target: 40 ms).  When the queue is at capacity the request is
rejected immediately with a 429 rather than queued indefinitely.
"""

from __future__ import annotations

import concurrent.futures as cf
import logging
import os
import resource
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import physics
from .config import settings
from .curve import Curve, CurveError, parse_bytes
from .fit import FitError, fit_curve

log = logging.getLogger("sealfit.worker")

SERIES_POINTS = 400


# ---------------------------------------------------------------------------
# Worker-side execution (runs inside the child process)
# ---------------------------------------------------------------------------


def _limit_memory() -> None:
    limit = settings.memory_limit_bytes
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard if hard != resource.RLIM_INFINITY else limit))
    except (ValueError, OSError):  # pragma: no cover - platform dependent
        log.warning("Could not apply RLIMIT_AS memory cap", exc_info=True)


def _peak_rss_mib() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS bytes.
    return usage / 1024.0 if os.uname().sysname == "Linux" else usage / (1024.0 * 1024.0)


def _downsample_indices(n: int, limit: int) -> np.ndarray:
    if n <= limit:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, limit)).astype(int))


def _warmup() -> str:
    """Trivial task used to fork the pool before the first real request."""
    return "ready"


def _serialize_result(result, curve: Curve, radius_m: float, thickness_m: float) -> dict[str, Any]:
    idx = _downsample_indices(curve.count, SERIES_POINTS)
    measured = curve.force_n[idx]
    predicted = result.predicted_n[idx]
    depth = curve.displacement_m[idx]
    stress = physics.indentation_stress(predicted, depth, radius_m)
    series = []
    for d, fm, fp, s in zip(depth, measured, predicted, stress):
        series.append(
            {
                "displacement_mm": float(d) * 1e3,
                "measured_force_n": float(fm),
                "fitted_force_n": float(fp),
                "indentation_stress_mpa": float(s) / 1e6,
                "residual_n": float(fp - fm),
            }
        )
    return {
        "parameters": result.parameter_dict(),
        "fit_quality": {
            "rmse_n": result.rmse_n,
            "relative_rmse": result.relative_rmse,
            "r_squared": result.r_squared,
            "max_residual_n": result.residual_max_n,
            "points_used": result.points_used,
            "c01_leverage_at_max_depth": result.c01_leverage_at_max,
        },
        "diagnostics": [d.as_dict() for d in result.diagnostics],
        "curve_meta": {
            "source": curve.source,
            "points": curve.count,
            "raw_points": curve.raw_count,
            "duplicates_merged": curve.duplicate_count,
            "duplicate_policy": curve.duplicate_policy,
            "discarded_rows": curve.discarded,
            "pre_contact_force_n": curve.pre_contact_force_n,
            "max_displacement_mm": float(np.max(curve.displacement_m)) * 1e3,
            "max_force_n": float(np.max(curve.force_n)),
            "radius_mm": radius_m * 1e3,
            "thickness_mm": thickness_m * 1e3,
            "poisson_ratio": result.nu,
        },
        "series": series,
    }


def run_fit_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute one fit job inside a worker process.

    Returns ``{"ok": True, "result": ...}`` or
    ``{"ok": False, "code": ..., "message": ..., "details": ...}``.
    """
    t0 = time.monotonic()
    try:
        curve = parse_bytes(
            payload["content"],
            payload.get("filename") or "curve.csv",
            duplicate_policy=payload.get("duplicate_policy", "error"),
        )
        result = fit_curve(
            curve,
            radius_m=float(payload["radius_mm"]) * 1e-3,
            thickness_m=float(payload["thickness_mm"]) * 1e-3,
            poisson_ratio=float(payload["poisson_ratio"]),
            time_budget_s=settings.fit_timeout_s,
        )
        result_payload = _serialize_result(
            result, curve, float(payload["radius_mm"]) * 1e-3, float(payload["thickness_mm"]) * 1e-3
        )
    except CurveError as exc:
        return {
            "ok": False,
            "code": exc.code,
            "message": str(exc),
            "details": exc.details,
            "run_ms": (time.monotonic() - t0) * 1e3,
        }
    except FitError as exc:
        return {
            "ok": False,
            "code": exc.code,
            "message": str(exc),
            "details": exc.details,
            "run_ms": (time.monotonic() - t0) * 1e3,
        }
    except physics.ModelError as exc:
        return {
            "ok": False,
            "code": exc.code,
            "message": str(exc),
            "details": exc.details,
            "run_ms": (time.monotonic() - t0) * 1e3,
        }
    except MemoryError:
        return {
            "ok": False,
            "code": "memory_limit_exceeded",
            "message": (
                "The fit exceeded the per-run memory limit. Reduce the number of "
                "measurement points or split the curve."
            ),
            "details": {"limit_mib": settings.memory_limit_mib},
            "run_ms": (time.monotonic() - t0) * 1e3,
        }
    except Exception as exc:  # pragma: no cover - defensive
        log.exception("Unhandled fit failure")
        return {
            "ok": False,
            "code": "internal_error",
            "message": "The fit failed for an unexpected reason.",
            "details": {"type": type(exc).__name__},
            "run_ms": (time.monotonic() - t0) * 1e3,
        }
    return {
        "ok": True,
        "result": result_payload,
        "run_ms": (time.monotonic() - t0) * 1e3,
        "peak_rss_mib": _peak_rss_mib(),
    }


# ---------------------------------------------------------------------------
# Request-side queue
# ---------------------------------------------------------------------------


class QueueFull(RuntimeError):
    pass


@dataclass
class EnqueueRecord:
    job_id: str
    latency_ms: float
    at: float


class MetricRing:
    """Fixed-size latency ring buffer with a p95 query."""

    def __init__(self, size: int = 4096):
        self._values = np.full(size, np.nan, dtype=float)
        self._idx = 0
        self._count = 0
        self._lock = threading.Lock()

    def add(self, value: float) -> None:
        with self._lock:
            self._values[self._idx] = value
            self._idx = (self._idx + 1) % self._values.size
            self._count += 1

    def percentile(self, q: float) -> float | None:
        with self._lock:
            n = min(self._count, self._values.size)
            if n == 0:
                return None
            data = self._values[:n].copy()
        return float(np.percentile(data, q))

    def snapshot(self) -> dict[str, float | int | None]:
        with self._lock:
            n = min(self._count, self._values.size)
            if n == 0:
                return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
            data = self._values[:n].copy()
        return {
            "count": int(n),
            "p50_ms": float(np.percentile(data, 50)),
            "p95_ms": float(np.percentile(data, 95)),
            "p99_ms": float(np.percentile(data, 99)),
        }


class FitPool:
    """Owns the process pool, the in-flight accounting and the metrics."""

    def __init__(self, store):
        self.store = store
        self.enqueue_metrics = MetricRing()
        self._inflight: set[str] = set()
        self._lock = threading.Lock()
        self._executor: cf.ProcessPoolExecutor | None = None
        self._closed = False
        self._start_executor()
        self._warmup_pool()

    def _start_executor(self) -> None:
        self._executor = cf.ProcessPoolExecutor(
            max_workers=max(settings.fit_workers, 1),
            initializer=_limit_memory,
            max_tasks_per_child=200,
        )

    def _warmup_pool(self) -> None:
        """Fork the workers up front so the first enqueue is not penalised.

        Process creation is the dominant one-off cost of the first submit
        (tens of milliseconds).  Doing it at startup keeps the enqueue p95
        inside the 40 ms budget from the very first user request.
        """
        assert self._executor is not None
        try:
            futures = [self._executor.submit(_warmup) for _ in range(max(settings.fit_workers, 1))]
            for future in futures:
                future.result(timeout=30.0)
        except Exception:  # pragma: no cover - defensive
            log.exception("Worker pool warm-up failed")

    # -- capacity ------------------------------------------------------

    def inflight_count(self) -> int:
        with self._lock:
            return len(self._inflight)

    def has_capacity(self) -> bool:
        return self.inflight_count() < settings.queue_capacity

    # -- submit --------------------------------------------------------

    def submit(self, job_id: str, payload: dict[str, Any]) -> float:
        """Submit a job; returns the enqueue latency in milliseconds."""
        if self._closed:
            raise RuntimeError("pool is closed")
        t0 = time.perf_counter()
        with self._lock:
            if len(self._inflight) >= settings.queue_capacity:
                raise QueueFull(f"queue is at capacity ({settings.queue_capacity})")
            self._inflight.add(job_id)
        assert self._executor is not None
        try:
            future = self._executor.submit(run_fit_job, payload)
        except (cf.process.BrokenProcessPool, RuntimeError):
            with self._lock:
                self._inflight.discard(job_id)
            self._restart_executor()
            raise
        future.add_done_callback(lambda fut: self._on_done(job_id, fut))
        latency_ms = (time.perf_counter() - t0) * 1e3
        self.enqueue_metrics.add(latency_ms)
        # Persist the confirmation latency now that the job is owned by the
        # pool.  Best-effort: a write failure must not turn a successful
        # enqueue into a request error, and the worker still records the
        # terminal state when it finishes.
        try:
            self.store.mark_enqueued(job_id, latency_ms)
        except Exception:  # pragma: no cover - defensive
            log.exception("Could not persist enqueue latency for %s", job_id)
        return latency_ms

    def _restart_executor(self) -> None:
        with self._lock:
            old = self._executor
            self._start_executor()
        if old is not None:
            old.shutdown(wait=False, cancel_futures=True)

    def _on_done(self, job_id: str, future: cf.Future) -> None:
        with self._lock:
            self._inflight.discard(job_id)
        try:
            outcome = future.result()
        except cf.process.BrokenProcessPool as exc:  # type: ignore[attr-defined]
            self.store.mark_failed(
                job_id,
                "worker_crashed",
                "The fit worker process terminated unexpectedly (likely out of memory).",
                {"reason": str(exc)},
            )
            self._restart_executor()
            return
        except Exception as exc:  # pragma: no cover - defensive
            self.store.mark_failed(
                job_id,
                "internal_error",
                "The fit worker raised an unexpected error.",
                {"type": type(exc).__name__},
            )
            return
        run_ms = float(outcome.get("run_ms", 0.0))
        if outcome.get("ok"):
            self.store.mark_succeeded(
                job_id, outcome["result"], run_ms, outcome.get("peak_rss_mib")
            )
        else:
            self.store.mark_failed(
                job_id,
                outcome.get("code", "fit_failed"),
                outcome.get("message", "The fit failed."),
                outcome.get("details"),
                run_ms=run_ms,
            )

    def shutdown(self) -> None:
        self._closed = True
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
