"""Pydantic request / response models for the public API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from .config import settings


class FitOptions(BaseModel):
    radius_mm: float = Field(..., gt=0.0, le=100.0, description="Indenter radius (mm)")
    thickness_mm: float = Field(..., gt=0.0, le=500.0, description="Seal layer thickness (mm)")
    poisson_ratio: float = Field(
        default_factory=lambda: settings.default_poisson_ratio,
        ge=0.0,
        lt=0.5,
        description="Assumed Poisson ratio; fixed during the fit",
    )
    duplicate_policy: Literal["error", "average", "last"] = Field(
        default="error",
        description="What to do with repeated measurement points",
    )
    wait: bool = Field(
        default=False,
        description="If true, hold the request until the fit completes (bounded)",
    )
    timeout_s: float = Field(default=20.0, gt=0.0, le=60.0)

    @field_validator("poisson_ratio")
    @classmethod
    def reject_locking_ratio(cls, value: float) -> float:
        if value >= settings.locking_reject_poisson:
            raise ValueError(
                "Poisson ratio is in the numerically locked range; use a physical "
                f"value below {settings.locking_reject_poisson}."
            )
        return value


class FitEnqueued(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    enqueue_latency_ms: float
    queue_depth: int
    links: dict[str, str]


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    error: ErrorBody


class FitJobResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: float
    updated_at: float
    enqueued_ms: float | None = None
    run_ms: float | None = None
    peak_rss_mib: float | None = None
    result: dict[str, Any] | None = None
    error: ErrorBody | None = None


class JobSummary(BaseModel):
    job_id: str
    status: str
    created_at: float
    updated_at: float
    error_code: str | None = None
    enqueued_ms: float | None = None
    run_ms: float | None = None


class MetricsResponse(BaseModel):
    queue: dict[str, Any]
    memory: dict[str, Any]
    availability: dict[str, Any]
    jobs: dict[str, int]


class SloResponse(BaseModel):
    window_days: int
    availability_target: float
    measured_availability: float
    error_budget_remaining: float
    minutes_observed: int
    minutes_ok: int
    minutes_failed: int
    minutes_expected: int
    probe_coverage: float
    enqueue_p95_ms: float | None
    enqueue_target_ms: float
    memory_limit_mib: int
    memory_limit_ok: bool
    details: dict[str, Any]
