"""FastAPI application: upload a curve, queue a fit, poll the result.

Endpoints
---------
POST /v1/fits                 multipart upload + options, 202 + job id
GET  /v1/fits/{job_id}        job status / result
GET  /v1/jobs                 recent jobs
GET  /healthz                 liveness
GET  /metrics                 queue + memory + availability
GET  /v1/slo                  service-level objective report
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from . import __version__, physics
from .config import ensure_runtime_dirs, settings
from .fit import FitError
from .models import (
    ErrorBody,
    ErrorResponse,
    FitEnqueued,
    FitJobResponse,
    FitOptions,
    JobSummary,
    MetricsResponse,
    SloResponse,
)
from .runtime import Maintenance
from .store import Store
from .worker import FitPool, QueueFull

log = logging.getLogger("sealfit.api")

# Availability SLO bookkeeping lives on the process; a real deployment would
# aggregate probe rows from its monitoring, which is what /v1/slo reads.
AVAILABILITY_TARGET = 0.999
SLO_WINDOW_DAYS = 30


class AppState:
    def __init__(self, probe_interval_s: float = 20.0) -> None:
        ensure_runtime_dirs()
        self.store = Store(settings.database_path)
        self.pool = FitPool(self.store)
        self.maintenance = Maintenance(self.store, self.pool, probe_interval_s=probe_interval_s)
        self.started_at = time.time()

    def start(self) -> None:
        self.maintenance.start()

    def stop(self) -> None:
        self.maintenance.stop()
        self.pool.shutdown()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = AppState()
    state.start()
    app.state.sealfit = state
    try:
        yield
    finally:
        state.stop()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Seal indentation fitting service",
        version=__version__,
        description=(
            "Recover Mooney-Rivlin parameters from a 3D spherical indentation "
            "force-displacement curve and report the indentation stress."
        ),
        lifespan=lifespan,
    )

    def state(request: Request) -> AppState:
        return request.app.state.sealfit

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_request: Request, exc: RequestValidationError):
        errors = [
            {k: v for k, v in err.items() if k not in {"ctx", "input", "url"}}
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error=ErrorBody(
                    code="invalid_request",
                    message="The request parameters are invalid.",
                    details={"errors": errors},
                )
            ).model_dump(),
        )

    @app.exception_handler(physics.ModelError)
    async def model_handler(_request: Request, exc: physics.ModelError):
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(
                error=ErrorBody(code=exc.code, message=str(exc), details=exc.details)
            ).model_dump(),
        )

    @app.get("/healthz")
    async def healthz():
        return {"status": "ok", "service": settings.service_name, "version": __version__}

    @app.post(
        "/v1/fits",
        status_code=202,
        response_model=FitEnqueued,
        responses={
            400: {"model": ErrorResponse},
            413: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    async def create_fit(
        request: Request,
        file: UploadFile = File(..., description="CSV / TSV / TXT / JSON force-displacement curve"),
        radius_mm: float = Form(5.0),
        thickness_mm: float = Form(10.0),
        poisson_ratio: float | None = Form(None),
        duplicate_policy: str = Form("error"),
        wait: bool = Form(False),
        timeout_s: float = Form(20.0),
    ):
        st = state(request)
        try:
            options = FitOptions(
                radius_mm=radius_mm,
                thickness_mm=thickness_mm,
                poisson_ratio=(
                    poisson_ratio if poisson_ratio is not None else settings.default_poisson_ratio
                ),
                duplicate_policy=duplicate_policy,  # type: ignore[arg-type]
                wait=wait,
                timeout_s=timeout_s,
            )
        except ValidationError as exc:
            return JSONResponse(
                status_code=422,
                content=ErrorResponse(
                    error=ErrorBody(
                        code="invalid_request",
                        message="The request parameters are invalid.",
                        details={"errors": _jsonable_errors(exc)},
                    )
                ).model_dump(),
            )

        # Read the upload with a hard cap before touching the queue.
        content = await file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            return JSONResponse(
                status_code=413,
                content=ErrorResponse(
                    error=ErrorBody(
                        code="too_large",
                        message=f"Upload exceeds the {settings.max_upload_bytes} byte limit.",
                        details={"limit_bytes": settings.max_upload_bytes},
                    )
                ).model_dump(),
            )
        if not content:
            return JSONResponse(
                status_code=400,
                content=ErrorResponse(
                    error=ErrorBody(code="empty_curve", message="The uploaded file is empty.")
                ).model_dump(),
            )
        if not st.pool.has_capacity():
            return JSONResponse(
                status_code=429,
                content=ErrorResponse(
                    error=ErrorBody(
                        code="queue_full",
                        message="The fit queue is at capacity; retry shortly.",
                        details={
                            "capacity": settings.queue_capacity,
                            "inflight": st.pool.inflight_count(),
                        },
                    )
                ).model_dump(),
                headers={"Retry-After": "2"},
            )

        payload = {
            "content": content,
            "filename": file.filename or "curve.csv",
            "radius_mm": options.radius_mm,
            "thickness_mm": options.thickness_mm,
            "poisson_ratio": options.poisson_ratio,
            "duplicate_policy": options.duplicate_policy,
        }
        job_id = st.store.create_job(
            {
                "radius_mm": options.radius_mm,
                "thickness_mm": options.thickness_mm,
                "poisson_ratio": options.poisson_ratio,
                "duplicate_policy": options.duplicate_policy,
                "filename": file.filename,
                "bytes": len(content),
            }
        )
        try:
            latency_ms = st.pool.submit(job_id, payload)
        except QueueFull as exc:
            st.store.mark_failed(job_id, "queue_full", str(exc))
            return JSONResponse(
                status_code=429,
                content=ErrorResponse(
                    error=ErrorBody(code="queue_full", message=str(exc))
                ).model_dump(),
                headers={"Retry-After": "2"},
            )
        except (BrokenPipeError, RuntimeError) as exc:  # pool restarted; safe to retry
            st.store.mark_failed(job_id, "queue_unavailable", "The worker pool is restarting.")
            log.exception("Enqueue failed", exc_info=exc)
            return JSONResponse(
                status_code=503,
                content=ErrorResponse(
                    error=ErrorBody(
                        code="queue_unavailable",
                        message="The fit worker pool is restarting; retry shortly.",
                    )
                ).model_dump(),
                headers={"Retry-After": "1"},
            )

        status = "queued"
        if options.wait:
            deadline = time.monotonic() + min(options.timeout_s, settings.sync_wait_max_s)
            while time.monotonic() < deadline:
                job = st.store.get_job(job_id)
                if job and job["status"] not in {"queued", "running"}:
                    # Report the terminal state; the body is the same job the
                    # caller would have polled for.
                    status = job["status"]
                    break
                # The endpoint is async: yield to the event loop instead of
                # blocking every other request for the duration of the fit.
                await asyncio.sleep(0.02)

        return FitEnqueued(
            job_id=job_id,
            status=status,
            enqueue_latency_ms=latency_ms,
            queue_depth=st.store.queue_depth(),
            links={
                "self": f"/v1/fits/{job_id}",
                "metrics": "/metrics",
            },
        )

    @app.get(
        "/v1/fits/{job_id}",
        response_model=FitJobResponse,
        responses={404: {"model": ErrorResponse}},
    )
    async def get_fit(job_id: str, request: Request):
        job = state(request).store.get_job(job_id)
        if job is None:
            return JSONResponse(
                status_code=404,
                content=ErrorResponse(
                    error=ErrorBody(code="not_found", message="No job with that id.")
                ).model_dump(),
            )
        return FitJobResponse(
            job_id=job["id"],
            status=job["status"],
            created_at=job["created_at"],
            updated_at=job["updated_at"],
            enqueued_ms=job["enqueued_ms"],
            run_ms=job["run_ms"],
            peak_rss_mib=job["peak_rss_mib"],
            result=job["result"],
            error=ErrorBody(**job["error"]) if job["error"] else None,
        )

    @app.get("/v1/jobs", response_model=list[JobSummary])
    async def list_jobs(request: Request, limit: int = 50):
        rows = state(request).store.list_jobs(limit=min(max(limit, 1), 200))
        return [
            JobSummary(
                job_id=r["id"],
                status=r["status"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
                error_code=r["error_code"],
                enqueued_ms=r["enqueued_ms"],
                run_ms=r["run_ms"],
            )
            for r in rows
        ]

    @app.get("/metrics", response_model=MetricsResponse)
    async def metrics(request: Request):
        st = state(request)
        jobs = {"queued": 0, "running": 0, "succeeded": 0, "failed": 0}
        with st.store.connection() as conn:
            for row in conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"):
                if row["status"] in jobs:
                    jobs[row["status"]] = int(row["n"])
        enqueue = st.pool.enqueue_metrics.snapshot()
        return MetricsResponse(
            queue={
                "capacity": settings.queue_capacity,
                "inflight": st.pool.inflight_count(),
                "depth": st.store.queue_depth(),
                "enqueue_latency": enqueue,
                "p95_target_ms": settings.enqueue_deadline_ms,
                "p95_within_target": (enqueue["p95_ms"] or 0.0) <= settings.enqueue_deadline_ms,
            },
            memory={
                "per_run_limit_mib": settings.memory_limit_mib,
                "fit_workers": settings.fit_workers,
            },
            availability=_availability(st, AVAILABILITY_TARGET, SLO_WINDOW_DAYS),
            jobs=jobs,
        )

    @app.get("/v1/slo", response_model=SloResponse)
    async def slo(request: Request):
        st = state(request)
        availability = _availability(st, AVAILABILITY_TARGET, SLO_WINDOW_DAYS)
        enqueue = st.pool.enqueue_metrics.snapshot()
        memory_ok = settings.memory_limit_mib <= 900
        return SloResponse(
            window_days=SLO_WINDOW_DAYS,
            availability_target=AVAILABILITY_TARGET,
            measured_availability=availability["measured"],
            error_budget_remaining=availability["error_budget_remaining"],
            minutes_observed=availability["minutes_observed"],
            minutes_ok=availability["minutes_ok"],
            minutes_failed=availability["minutes_failed"],
            minutes_expected=availability["minutes_expected"],
            probe_coverage=availability["coverage"],
            enqueue_p95_ms=enqueue["p95_ms"],
            enqueue_target_ms=settings.enqueue_deadline_ms,
            memory_limit_mib=settings.memory_limit_mib,
            memory_limit_ok=memory_ok,
            details={
                "error_budget_minutes": availability["error_budget_minutes"],
                "budget_consumed_minutes": availability["budget_consumed_minutes"],
                "fit_workers": settings.fit_workers,
            },
        )

    return app


def _jsonable_errors(exc: ValidationError) -> list[dict]:
    """Validation errors minus the non-serialisable exception objects."""
    out = []
    for err in exc.errors(include_url=False):
        item = {k: v for k, v in err.items() if k not in {"ctx", "input"}}
        if "ctx" in err:
            item["ctx"] = {k: str(v) for k, v in err["ctx"].items()}
        out.append(item)
    return out


def _availability(st: AppState, target: float, window_days: int) -> dict:
    """Aggregate the per-minute probe history into an availability figure.

    Availability itself is measured over the minutes that actually carry a
    probe (unobserved minutes are neither up nor down, and their count is
    reported as ``minutes_expected``/``coverage``).  The error budget, on the
    other hand, is the SLO's monthly allowance —
    ``window_minutes * (1 - target)`` = 43.2 minutes at 99.9 % over 30 days —
    because that is what a failure consumes.
    """
    window_minutes = window_days * 24 * 60
    rows = st.store.probe_history(window_minutes)
    observed = len(rows)
    budget_minutes = window_minutes * (1.0 - target)  # 43.2 min for 99.9 % / 30 d
    if observed == 0:
        # No probes yet: nothing measured, no budget consumed.
        return {
            "measured": 1.0,
            "minutes_observed": 0,
            "minutes_ok": 0,
            "minutes_failed": 0,
            "minutes_expected": window_minutes,
            "coverage": 0.0,
            "error_budget_minutes": budget_minutes,
            "budget_consumed_minutes": 0.0,
            "error_budget_remaining": 1.0,
        }
    ok = sum(int(r["ok"]) for r in rows)
    failed = observed - ok
    remaining = 1.0 if budget_minutes <= 0 else max(0.0, 1.0 - failed / budget_minutes)
    return {
        "measured": ok / observed,
        "minutes_observed": observed,
        "minutes_ok": ok,
        "minutes_failed": failed,
        "minutes_expected": window_minutes,
        "coverage": observed / window_minutes,
        "error_budget_minutes": budget_minutes,
        "budget_consumed_minutes": float(failed),
        "error_budget_remaining": remaining,
    }


app = create_app()
