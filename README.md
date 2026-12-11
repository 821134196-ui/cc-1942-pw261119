# Seal indentation fitting service

Recover **Mooney-Rivlin** hyperelastic constants from a 3D spherical
indentation force-displacement curve and report the **indentation stress**
(F / πa²) as a function of depth.

```
            upload curve                 queue + fit (process pool)          poll
POST /v1/fits ──────────────► jobs table ────────► 202 + job_id ────────► GET /v1/fits/{id}
     curve.csv/json           202 + latency          ≤ 900 MiB/run           parameters + series
```

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m app.cli serve                # http://localhost:8000/docs
.venv/bin/python -m app.cli fit curve.csv --radius-mm 5 --thickness-mm 30
.venv/bin/pytest -q
```

## API

| Method | Path              | Purpose                                        |
|--------|-------------------|------------------------------------------------|
| POST   | `/v1/fits`        | Upload a curve, queue a fit (202 + job id)      |
| GET    | `/v1/fits/{id}`   | Status, parameters, fit quality, stress series  |
| GET    | `/v1/jobs`        | Recent jobs                                     |
| GET    | `/healthz`        | Liveness                                        |
| GET    | `/metrics`        | Queue latency, memory limits, availability      |
| GET    | `/v1/slo`         | Availability / error budget report              |

`POST /v1/fits` (multipart): `file` plus form fields

| Field              | Default   | Meaning                                        |
|--------------------|-----------|------------------------------------------------|
| `radius_mm`        | 5.0       | Spherical indenter radius                      |
| `thickness_mm`     | 10.0      | Seal layer thickness                           |
| `poisson_ratio`    | 0.495     | Assumed ν (fixed; not fitted)                  |
| `duplicate_policy` | `error`   | `error` / `average` / `last` for repeated points |
| `wait`             | false     | Hold the request until the fit finishes        |

The response contains `parameters` (C10, C01, μ, K, E, ν, ± 1σ),
`fit_quality` (RMSE, R², leverage), `diagnostics`, `curve_meta` and a
downsampled `series` with measured/fitted force and indentation stress.

## The model

The forward model is documented in `app/physics.py`.  In short:

* exact spherical-cap contact radius `a = √(2Rd − d²)`;
* Hertzian displacement profile across the contact;
* uniaxial Mooney-Rivlin stress with the free lateral surface solved by a
  Newton iteration, so the isochoric response is recovered without volumetric
  locking;
* the force is the area integral of the axial stress, calibrated so the
  small-strain limit is exactly Hertzian;
* `C10` and `C01` both shape the finite-strain curvature, which is what makes
  the inverse problem identifiable.

The inverse problem is a bounded robust least squares in
`(log μ, α)` with `C10 = μ/2·(1−α)`, `C01 = μ/2·α`, `0 ≤ α ≤ 0.98`, using a
`soft_l1` loss to tolerate measurement noise.

## Refusal and diagnosis

Every rejection is an explicit, explainable error code.  The user never gets
silent nonsense.

| Code                              | When | What the user sees |
|-----------------------------------|------|--------------------|
| `near_incompressible_locking`     | ν ≥ 0.4999 (or K/μ > 2·10⁴) | Poisson ratio is in the numerically locked range |
| `negative_jacobian` / `layer_penetrated` | Any point reaches the substrate or J ≤ 0.05 | The curve penetrates the seal layer |
| `indenter_just_touching`          | No load, or peak load < 1 mN | The indenter only touched the surface |
| `duplicate_measurement_points`    | Repeated displacement values, policy `error` | Duplicates listed; choose `average` / `last` |
| `depth_ratio_exceeded`            | d > 0.5 R | Beyond spherical-cap validity |
| `layer_too_thin`                  | a/H > 5 | Half-space assumption invalid |
| `c01_poorly_identifiable` / `c01_unresolved` | Curve too linear / noisy for two constants | C01 reported as an upper bound |
| `non_monotonic_displacement`, `negative_force`, `too_few_points`, … | Malformed curve | Parse diagnostics |

A curve that starts with a **non-zero force at zero displacement** is treated
as an already-contacting indenter: the reading is taken as a preload offset,
subtracted from every point, and reported (`pre_contact_force_n`, diagnostic
`pre_contact_offset_removed`).  A non-zero force at d = 0 that would make a
later point negative is rejected as `negative_force`.

Non-fatal warnings (`near_incompressible_warning`, `layer_correction_uncertain`,
`large_residuals`, `c01_at_zero`, …) ride alongside a successful result.

## Non-functional requirements

| Requirement | Where it is enforced | How it is verified |
|-------------|----------------------|--------------------|
| **≤ 900 MiB per fit** | `worker._limit_memory` sets `RLIMIT_AS` per worker; forward model is chunked (`FORWARD_CHUNK`) so 50k-point curves stay near 110 MiB | `MemoryError` → `memory_limit_exceeded`; `peak_rss_mib` stored per job; `tests/test_operations.py` |
| **Enqueue p95 ≤ 40 ms** | only a SQLite insert + pool submit on the request path; workers forked at startup | ring-buffer p95 in `/metrics`, `p95_within_target`; `enqueue_latency_ms` per request |
| **99.9 % monthly availability** | per-minute probes in `app/runtime.py`, error-budget maths in `/v1/slo` | probe rows, `minutes_failed`, `error_budget_remaining` |
| Bounded queue          | `queue_capacity`, 429 + `Retry-After` when full        | `test_queue_capacity_rejects` |
| Stale-job recovery     | jobs left `queued`/`running` fail with `service_restarted` | `app/runtime.py` |

Configuration is environment-driven (`app/config.py`): `SEALFIT_MEMORY_LIMIT_MIB`,
`SEALFIT_QUEUE_CAPACITY`, `SEALFIT_FIT_WORKERS`, `SEALFIT_ENQUEUE_DEADLINE_MS`,
`SEALFIT_DATA_DIR`, ….

## Layout

```
app/physics.py   forward model, geometry validity, stress
app/curve.py     CSV/TSV/whitespace/JSON parsing, duplicates, contact trimming
app/fit.py       inverse problem, diagnostics, uncertainty
app/store.py     SQLite jobs + availability probes
app/worker.py    process pool, RLIMIT_AS, enqueue metrics
app/runtime.py   probes, stale-job recovery, retention
app/main.py      HTTP API
app/cli.py       serve / fit / validate / slo
tests/           physics, curve, fit, API, operations
```
