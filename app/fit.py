"""Inverse problem: recover Mooney-Rivlin constants from a measured curve.

The fit is a bounded, robust least-squares minimisation over

    p = (mu, alpha)      mu = 2 (C10 + C01) > 0,   0 <= alpha <= 0.98
    C10 = mu/2 * (1 - alpha),   C01 = mu/2 * alpha

with the Poisson ratio supplied by the user (or the default) fixed.  This
parameterisation keeps both Mooney-Rivlin constants non-negative (a stable
solid) and makes the shear modulus and the ``C01`` fraction separately
identifiable.  Fitting ``K`` (i.e. Poisson's ratio) from an indentation curve
is ill-posed because the contact response is almost insensitive to ``nu`` in
the near-incompressible range; that is exactly the locking regime the service
refuses silently to enter.

Robustness and diagnosis
------------------------
* Measurement noise: ``soft_l1`` loss and relative residuals.
* Repeated measurement points: handled upstream by the curve parser, which
  either rejects them or merges them (reported in ``diagnostics``).
* Indenter just touching the surface: a curve with no measurable indentation
  or no measurable load beyond contact is rejected with
  ``indenter_just_touching`` and an explanation of what was measured.
* Negative Jacobian / layer penetration: rejected by geometry validation.
* Near-incompressible locking: rejected when ``K/mu`` exceeds the range where
  the reduced model is reliable.
* Poor identifiability: when the strain range is too small for ``C01`` to be
  determined, the fit still returns parameters but carries a warning with the
  amplification at the maximum depth.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import physics
from .config import settings
from .curve import Curve, CurveError

# Fraction of points that must carry a positive load for the curve to be
# considered an indentation measurement.
MIN_LOADED_FRACTION = 0.25

# Minimum peak load (N) for a curve to contain a measurable indentation.
# Below this the signal is indistinguishable from load-cell noise/contact
# transients and the parameters would be set by the noise floor alone.
MIN_PEAK_LOAD_N = 1e-3

# Relative change in force at maximum depth between the C10-only and C01-only
# limits (same shear modulus).  Below this, the curve shape cannot separate
# C01 from C10.
MIN_C01_LEVERAGE = 0.02

# When the C01 standard error exceeds this fraction of its fitted value, the
# constant is not resolved by the measurement and is downgraded to a bound.
MAX_C01_RELATIVE_STD = 0.5

# Maximum number of residual samples handed to the optimiser.  The reduced
# forward model is vectorised, so a few hundred points per evaluation are
# enough to pin the smooth two-parameter model; the final residual report uses
# every measured point.
FIT_SAMPLE_LIMIT = 400


class FitError(ValueError):
    """Raised when the curve cannot be fitted for an explainable reason."""

    def __init__(self, message: str, code: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass
class FitDiagnostic:
    code: str
    severity: str  # "info" | "warning"
    message: str
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class FitResult:
    c10_pa: float
    c01_pa: float
    mu_pa: float
    nu: float
    bulk_pa: float
    youngs_pa: float
    rmse_n: float
    relative_rmse: float
    r_squared: float
    residual_max_n: float
    c01_leverage_at_max: float
    iterations: int
    nfev: int
    wall_time_s: float
    points_used: int
    c10_std_pa: float | None
    c01_std_pa: float | None
    diagnostics: list[FitDiagnostic]
    curve: Curve
    predicted_n: np.ndarray

    def parameter_dict(self) -> dict:
        return {
            "c10_pa": self.c10_pa,
            "c01_pa": self.c01_pa,
            "c10_mpa": self.c10_pa / 1e6,
            "c01_mpa": self.c01_pa / 1e6,
            "mu_pa": self.mu_pa,
            "bulk_pa": self.bulk_pa,
            "youngs_pa": self.youngs_pa,
            "poisson_ratio": self.nu,
            "c10_std_pa": self.c10_std_pa,
            "c01_std_pa": self.c01_std_pa,
        }


def _check_contact(curve: Curve) -> None:
    """Reject curves that never make real contact with the indenter."""
    f = curve.force_n
    d = curve.displacement_m
    loaded = (f > 0.0) & (d > 0.0)
    if not np.any(loaded):
        raise FitError(
            "The curve never registers a positive load at a positive displacement, so "
            "the indenter only touched the surface; there is no indentation to invert.",
            code="indenter_just_touching",
            details={"points": curve.count, "max_force_n": float(np.max(f)) if f.size else 0.0},
        )
    peak_load = float(np.max(f)) if f.size else 0.0
    if peak_load < MIN_PEAK_LOAD_N:
        raise FitError(
            "The peak load is below the measurable threshold; the indenter has only "
            "just touched the surface and no indentation load was recorded.",
            code="indenter_just_touching",
            details={
                "peak_force_n": peak_load,
                "threshold_n": MIN_PEAK_LOAD_N,
                "max_displacement_mm": float(np.max(d)) * 1e3 if d.size else 0.0,
            },
        )
    if np.count_nonzero(loaded) < max(settings.min_points, int(MIN_LOADED_FRACTION * curve.count)):
        raise FitError(
            "Too few points carry a positive load; the indenter has only just touched "
            "the surface and the indentation is not measurable.",
            code="indenter_just_touching",
            details={
                "loaded_points": int(np.count_nonzero(loaded)),
                "total_points": curve.count,
                "required_fraction": MIN_LOADED_FRACTION,
            },
        )
    if float(np.max(d)) <= 0.0:
        raise FitError("No positive indentation depth in the curve.", code="indenter_just_touching")


def _c01_leverage(depth: float, radius: float, thickness: float, mu: float, bulk: float) -> float:
    """Relative force change from moving all of the shear modulus into C01.

    A curve with ``leverage`` below :data:`MIN_C01_LEVERAGE` cannot separate the
    two Mooney-Rivlin constants: both shift the load by almost the same
    amount, so the inverse problem is rank-deficient.
    """
    c10 = mu / 2.0
    c01 = mu / 2.0
    try:
        f_c10 = physics.predict_force(np.array([depth]), radius, thickness, c10, 0.0, bulk)
        f_c01 = physics.predict_force(np.array([depth]), radius, thickness, 0.0, c01, bulk)
    except physics.ModelError:
        return float("nan")
    if f_c10[0] <= 0.0:
        return float("nan")
    return float(abs(f_c01[0] / f_c10[0] - 1.0))


def _initial_guess(curve: Curve, nu: float, radius_m: float) -> tuple[float, float]:
    """Hertzian estimate of the shear modulus, split 80/20 between C10/C01."""
    d = curve.displacement_m
    f = curve.force_n
    good = (d > 0.0) & (f > 0.0)
    if not np.any(good):
        raise FitError(
            "No positive load/displacement pairs for an initial estimate.",
            code="indenter_just_touching",
        )
    # Least-squares through the origin for F = (4/3) E* sqrt(R) d^1.5.
    basis = (4.0 / 3.0) * np.sqrt(radius_m) * np.power(d[good], 1.5)
    e_star = float(np.dot(basis, f[good]) / max(np.dot(basis, basis), 1e-300))
    e_star = max(e_star, 1e3)  # at least 1 kPa; keeps the optimiser in a sane range
    youngs = e_star * (1.0 - nu * nu)
    mu0 = youngs / 3.0  # incompressible E = 3 mu
    return mu0, 0.2


def _subsample(n: int, limit: int) -> np.ndarray:
    if n <= limit:
        return np.arange(n)
    idx = np.unique(np.round(np.linspace(0, n - 1, limit)).astype(int))
    return idx


def fit_curve(
    curve: Curve,
    radius_m: float,
    thickness_m: float,
    poisson_ratio: float,
    max_points: int = FIT_SAMPLE_LIMIT,
    time_budget_s: float | None = None,
) -> FitResult:
    """Fit Mooney-Rivlin constants to ``curve``.

    Raises :class:`FitError` with an explainable code for rejected inputs.
    """
    t0 = time.monotonic()
    diagnostics: list[FitDiagnostic] = []

    if not (0.0 < poisson_ratio < 0.5):
        raise FitError(
            "Poisson ratio must be strictly between 0 and 0.5.",
            code="invalid_poisson",
            details={"poisson_ratio": poisson_ratio},
        )
    if poisson_ratio >= settings.locking_reject_poisson:
        raise FitError(
            "Near-incompressible locking: the requested Poisson ratio leaves an "
            "inverted bulk modulus so large that a displacement-based indentation "
            "model cannot resolve it. Supply a physical (measurement-derived) "
            "Poisson ratio below the locking threshold, or fit an explicit bulk modulus.",
            code="near_incompressible_locking",
            details={
                "poisson_ratio": poisson_ratio,
                "limit": settings.locking_reject_poisson,
            },
        )
    if poisson_ratio >= settings.locking_warn_poisson:
        diagnostics.append(
            FitDiagnostic(
                "near_incompressible_warning",
                "warning",
                (
                    f"Poisson ratio {poisson_ratio:.4f} is in the near-incompressible "
                    "range; the fit is sensitive to the assumed ratio and its uncertainty "
                    "is not represented in the confidence bands."
                ),
                {"poisson_ratio": poisson_ratio, "warn_limit": settings.locking_warn_poisson},
            )
        )

    _check_contact(curve)

    if curve.pre_contact_force_n > 0.0:
        diagnostics.append(
            FitDiagnostic(
                "pre_contact_offset_removed",
                "info",
                (
                    f"The curve started with {curve.pre_contact_force_n:.4g} N at zero "
                    "displacement (indenter already in contact); that offset was "
                    "subtracted from every point before fitting."
                ),
                {"pre_contact_force_n": curve.pre_contact_force_n},
            )
        )

    # Geometry validity (raises negative Jacobian / layer penetration errors).
    try:
        geo_warnings = physics.validate_geometry(curve.displacement_m, radius_m, thickness_m)
    except physics.ModelError as exc:
        raise FitError(str(exc), code=exc.code, details=exc.details) from exc
    for warning in geo_warnings:
        diagnostics.append(FitDiagnostic(warning["code"], warning["severity"], warning["message"],
                                         warning.get("details", {})))

    # Consistent shear modulus / bulk modulus from the assumed Poisson ratio.
    d = curve.displacement_m
    f = curve.force_n
    if np.any(d >= thickness_m):
        raise FitError(
            "One or more measurement points penetrate the layer; the Jacobian would be "
            "non-positive there.",
            code="negative_jacobian",
            details={
                "max_displacement_mm": float(np.max(d)) * 1e3,
                "thickness_mm": thickness_m * 1e3,
            },
        )

    mu0, alpha0 = _initial_guess(curve, poisson_ratio, radius_m)
    idx = _subsample(curve.count, max_points)
    d_fit = d[idx]
    f_fit = f[idx]
    # Relative residual scale: use the per-point load but floor at a fraction of
    # the maximum load so low-load points do not dominate.
    def weight(force: np.ndarray) -> np.ndarray:
        return np.maximum(force, 0.02 * max(float(np.max(force)), 1e-12))

    scale = weight(f_fit)
    log_mu_bounds = (math.log(max(mu0 * 1e-4, 1e-2)), math.log(max(mu0 * 1e4, 1e2)))

    def unpack(p: np.ndarray) -> tuple[float, float, float]:
        mu = float(np.exp(p[0]))
        alpha = float(p[1])
        c10 = mu / 2.0 * (1.0 - alpha)
        c01 = mu / 2.0 * alpha
        mu_eff = 2.0 * (c10 + c01)
        bulk = physics.bulk_from_poisson(mu_eff, poisson_ratio)
        return c10, c01, bulk

    def residual(p: np.ndarray) -> np.ndarray:
        c10, c01, bulk = unpack(p)
        try:
            model = physics.predict_force(d_fit, radius_m, thickness_m, c10, c01, bulk)
        except physics.ModelError as exc:
            code = "negative_jacobian" if exc.code == "negative_jacobian" else "model_infeasible"
            raise FitError(
                "The optimiser reached a parameter set the reduced model cannot evaluate: " + str(exc),
                code=code,
                details=exc.details,
            ) from exc
        return (model - f_fit) / scale

    p0 = np.array([math.log(mu0), alpha0])
    lower = np.array([log_mu_bounds[0], 0.0])
    upper = np.array([log_mu_bounds[1], 0.98])

    deadline = None
    if time_budget_s is not None:
        deadline = t0 + time_budget_s

    def on_step(_):
        if deadline is not None and time.monotonic() > deadline:
            raise FitError(
                "The fit exceeded its time budget.",
                code="fit_timeout",
                details={"budget_s": time_budget_s},
            )

    try:
        solution = least_squares(
            residual,
            p0,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=1.0,
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=400,
            x_scale="jac",
            callback=on_step,
        )
    except FitError:
        raise
    except physics.ModelError as exc:
        raise FitError(
            "Fitting failed: the curve cannot be represented by the reduced model. " + str(exc),
            code=exc.code,
            details=exc.details,
        ) from exc

    mu_fit = float(np.exp(solution.x[0]))
    alpha_fit = float(solution.x[1])
    c10 = mu_fit / 2.0 * (1.0 - alpha_fit)
    c01 = mu_fit / 2.0 * alpha_fit
    derived = physics.validate_parameters(
        c10, c01, physics.bulk_from_poisson(mu_fit, poisson_ratio)
    )

    # Residuals on every measured point.
    predicted = physics.predict_force(d, radius_m, thickness_m, c10, c01, derived.bulk)
    residual_all = predicted - f
    rmse = float(np.sqrt(np.mean(residual_all**2)))
    f_max = float(np.max(np.abs(f))) or 1.0
    relative_rmse = rmse / f_max
    ss_res = float(np.sum(residual_all**2))
    ss_tot = float(np.sum((f - np.mean(f)) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    residual_max = float(np.max(np.abs(residual_all)))

    # Parameter standard errors from the Gauss-Newton covariance at the solution.
    # ``solution.jac`` is the Jacobian of the *scaled* residuals used by the
    # optimiser, so the noise variance must be estimated from the same scaled
    # residuals and the same work set — otherwise the units do not cancel and
    # the errors are off by the force scale.
    c10_std: float | None = None
    c01_std: float | None = None
    try:
        jac = solution.jac
        fit_residual = (predicted[idx] - f_fit) / scale
        dof = max(len(fit_residual) - 2, 1)
        sigma2 = float(np.dot(fit_residual, fit_residual)) / dof
        if np.all(np.isfinite(jac)):
            jtj = jac.T @ jac
            cov = np.linalg.pinv(jtj, rcond=1e-12) * sigma2
            # Chain rule from (log mu, alpha) to (C10, C01).
            jac_c = np.array(
                [
                    [0.5 * (1.0 - alpha_fit) * mu_fit, -0.5 * mu_fit],  # dC10/d(log mu, alpha)
                    [0.5 * alpha_fit * mu_fit, 0.5 * mu_fit],            # dC01/d(log mu, alpha)
                ]
            )
            cov_c = jac_c @ cov @ jac_c.T
            c10_std = float(np.sqrt(max(cov_c[0, 0], 0.0)))
            c01_std = float(np.sqrt(max(cov_c[1, 1], 0.0)))
    except (np.linalg.LinAlgError, ValueError):  # pragma: no cover - defensive
        c10_std = c01_std = None

    max_depth = float(np.max(d))
    c01_leverage = _c01_leverage(max_depth, radius_m, thickness_m, mu_fit, derived.bulk)
    c01_unresolved = (
        c01_std is not None and c01 > 0.0 and c01_std / c01 > MAX_C01_RELATIVE_STD
    )
    if c01_unresolved and np.isfinite(c01_leverage) and c01_leverage >= MIN_C01_LEVERAGE:
        diagnostics.append(
            FitDiagnostic(
                "c01_unresolved",
                "warning",
                (
                    f"C01 is not resolved by this measurement: its fitted value is "
                    f"{c01 / 1e6:.3g} MPa with a standard error of {c01_std / 1e6:.3g} MPa "
                    f"({c01_std / c01:.0%}). Treat C01 as an upper bound and indent deeper "
                    "or reduce load-cell noise."
                ),
                {
                    "c01_pa": c01,
                    "c01_std_pa": c01_std,
                    "relative_std": c01_std / c01,
                    "threshold": MAX_C01_RELATIVE_STD,
                },
            )
        )
    if np.isfinite(c01_leverage) and c01_leverage < MIN_C01_LEVERAGE:
        diagnostics.append(
            FitDiagnostic(
                "c01_poorly_identifiable",
                "warning",
                (
                    f"The indentation strain is too small to separate C01 from C10: "
                    f"moving the full shear modulus into C01 changes the peak load by "
                    f"only {c01_leverage:.2%}. C01 should be treated as an upper bound; "
                    "indent deeper or use a softer seal to resolve it."
                ),
                {
                    "c01_leverage_at_max_depth": c01_leverage,
                    "threshold": MIN_C01_LEVERAGE,
                    "max_displacement_mm": max_depth * 1e3,
                },
            )
        )
    if alpha_fit <= 1e-4:
        diagnostics.append(
            FitDiagnostic(
                "c01_at_zero",
                "info",
                "C01 reached its lower bound; a Neo-Hookean (C10 only) model describes "
                "this curve equally well.",
                {"c01_pa": c01},
            )
        )
    elif alpha_fit >= 0.97:
        diagnostics.append(
            FitDiagnostic(
                "c01_at_upper_bound",
                "info",
                "C01 reached its upper bound (C10 ~ 0); verify the measurement, this is "
                "at the edge of Mooney-Rivlin stability for some loading paths.",
                {"c01_pa": c01},
            )
        )

    if relative_rmse > 0.15:
        diagnostics.append(
            FitDiagnostic(
                "large_residuals",
                "warning",
                (
                    f"The reduced model leaves a relative RMS residual of "
                    f"{relative_rmse:.1%}; the curve may include plasticity, friction or "
                    "a membrane effect that Mooney-Rivlin indentation does not capture."
                ),
                {"relative_rmse": relative_rmse},
            )
        )
    if not solution.success:
        raise FitError(
            "The optimiser did not converge to a reliable solution.",
            code="fit_not_converged",
            details={"message": str(solution.message), "nfev": int(solution.nfev)},
        )

    return FitResult(
        c10_pa=c10,
        c01_pa=c01,
        mu_pa=mu_fit,
        nu=poisson_ratio,
        bulk_pa=derived.bulk,
        youngs_pa=derived.youngs,
        rmse_n=rmse,
        relative_rmse=relative_rmse,
        r_squared=r_squared,
        residual_max_n=residual_max,
        c01_leverage_at_max=c01_leverage,
        iterations=int(getattr(solution, 'nit', 0)),
        nfev=int(solution.nfev),
        wall_time_s=time.monotonic() - t0,
        points_used=int(d.size),
        c10_std_pa=c10_std,
        c01_std_pa=c01_std,
        diagnostics=diagnostics,
        curve=curve,
        predicted_n=predicted,
    )


def evaluate_curve(
    curve: Curve,
    radius_m: float,
    thickness_m: float,
    c10: float,
    c01: float,
    bulk: float,
) -> np.ndarray:
    """Forward-predict a curve with known parameters (used by tests / UI preview)."""
    return physics.predict_force(curve.displacement_m, radius_m, thickness_m, c10, c01, bulk)
