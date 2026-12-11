"""Runtime configuration for the seal indentation service.

All values can be overridden with environment variables so the same image can
run in a laptop demo and in production without a code change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    return raw.strip() if raw and raw.strip() else default


@dataclass(frozen=True)
class Settings:
    """Immutable service settings (read once at import time)."""

    # --- service identity -------------------------------------------------
    service_name: str = field(default_factory=lambda: _env_str("SEALFIT_SERVICE_NAME", "seal-indentation"))
    version: str = "1.0.0"
    environment: str = field(default_factory=lambda: _env_str("SEALFIT_ENV", "development"))

    # --- HTTP -------------------------------------------------------------
    host: str = field(default_factory=lambda: _env_str("SEALFIT_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("SEALFIT_PORT", 8000))
    max_upload_bytes: int = field(default_factory=lambda: _env_int("SEALFIT_MAX_UPLOAD_BYTES", 8 * 1024 * 1024))
    request_timeout_s: float = field(default_factory=lambda: _env_float("SEALFIT_REQUEST_TIMEOUT_S", 30.0))
    sync_wait_max_s: float = field(default_factory=lambda: _env_float("SEALFIT_SYNC_WAIT_MAX_S", 20.0))

    # --- fitting limits ---------------------------------------------------
    max_points: int = field(default_factory=lambda: _env_int("SEALFIT_MAX_POINTS", 50_000))
    min_points: int = 5
    fit_timeout_s: float = field(default_factory=lambda: _env_float("SEALFIT_FIT_TIMEOUT_S", 20.0))
    memory_limit_mib: int = field(default_factory=lambda: _env_int("SEALFIT_MEMORY_LIMIT_MIB", 900))
    fit_workers: int = field(default_factory=lambda: _env_int("SEALFIT_FIT_WORKERS", 2))
    executor: str = field(default_factory=lambda: _env_str("SEALFIT_EXECUTOR", "process").lower())

    # --- queue ------------------------------------------------------------
    queue_capacity: int = field(default_factory=lambda: _env_int("SEALFIT_QUEUE_CAPACITY", 512))
    job_retention_hours: float = field(default_factory=lambda: _env_float("SEALFIT_JOB_RETENTION_HOURS", 24.0))
    enqueue_deadline_ms: float = field(default_factory=lambda: _env_float("SEALFIT_ENQUEUE_DEADLINE_MS", 40.0))

    # --- physics defaults -------------------------------------------------
    default_poisson_ratio: float = field(default_factory=lambda: _env_float("SEALFIT_DEFAULT_POISSON", 0.495))
    # Above this Poisson ratio the inverse problem is flagged as ill-conditioned
    # unless an explicit finite bulk modulus is supplied.
    locking_reject_poisson: float = field(default_factory=lambda: _env_float("SEALFIT_LOCKING_REJECT_NU", 0.4999))
    locking_warn_poisson: float = field(default_factory=lambda: _env_float("SEALFIT_LOCKING_WARN_NU", 0.499))
    layer_correction_max_ratio: float = field(default_factory=lambda: _env_float("SEALFIT_MAX_A_OVER_H", 3.0))

    # --- storage ----------------------------------------------------------
    data_dir: Path = field(default_factory=lambda: Path(_env_str("SEALFIT_DATA_DIR", "runtime")))

    @property
    def database_path(self) -> Path:
        return self.data_dir / "sealfit.sqlite3"

    @property
    def memory_limit_bytes(self) -> int:
        return self.memory_limit_mib * 1024 * 1024


settings = Settings()


def ensure_runtime_dirs() -> None:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
