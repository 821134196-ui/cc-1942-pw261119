"""Reduced-order hyperelastic indentation model (Mooney-Rivlin, nearly incompressible).

Constitutive law
----------------
    W = C10 (I1 - 3) + C01 (I2 - 3) + K/2 (J - 1)^2,     J = det(F)

for principal stretches ``(lambda_z, lambda_r, lambda_r)``:

    I1 = lambda_z^2 + 2 lambda_r^2
    I2 = 2 lambda_z^2 lambda_r^2 + lambda_r^4

The free lateral surface of a uniaxial compression is enforced by solving
``dW/dlambda_r = 0`` for ``lambda_r`` with a damped Newton iteration started
from the incompressible guess ``lambda_z^(-1/2)``.  The iteration is scalar for
each quadrature point and remains well conditioned for finite bulk moduli;
the incompressible limit is approached as ``K -> oo`` and every state is
checked for a positive Jacobian.  Regions where the iteration fails to
converge or the Jacobian collapses are reported as inadmissible states rather
than silently returning numbers - that is the "locking" failure mode this
service must refuse to hide.

Forward model
-------------
A rigid sphere of radius ``R`` is pressed to depth ``d`` into a layer of
thickness ``H`` bonded to a rigid substrate.  The spherical-cap contact radius
is exact:

    a(d) = sqrt(2 R d - d^2),   contact exists only for 0 < d < 2R.

Inside the contact the vertical displacement follows the Hertzian profile

    d(r) = d * (1 - (r/a)^2)^(3/2).

At each radius the representative vertical stretch is

    lambda_z(r) = 1 - max(STRAIN_FACTOR * sqrt(d(r)/R), d/H).

The ``d/H`` term models through-thickness compression of a thin seal; it is
what makes ``d >= H`` an inadmissible (non-positive Jacobian) state.  The
axial Cauchy stress is

    sigma_z = lambda_z * dW/dlambda_z / J,

and the contact force is the area integral of the compressive stress,
calibrated so the small-strain limit is exactly Hertzian:

    F(d) = K_H(nu) * integral[-sigma_z(r) 2 pi r dr]
    K_H(nu) = (2/(3 pi)) * 1/((1-nu^2) * 0.4 * STRAIN_FACTOR)

so for small depth ``F -> (4/3) E* sqrt(R) d^(3/2)`` with ``E* = E/(1-nu^2)``.
Both ``C10`` and ``C01`` shape the large-strain amplification, which makes the
inverse problem identifiable once the curve reaches sufficient strain.

All functions work in SI units (metres, pascals).  The API converts from
millimetres / newtons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

# Representative strain below the contact, relative to the mean Hertzian
# strain scale a/R.
STRAIN_FACTOR = 0.4

# Radial quadrature points inside the contact patch.
RADIAL_SAMPLES = 40
# Newton iterations for the free-surface lateral stretch.
LATERAL_ITERATIONS = 40
# Relative damping of the Newton step (keeps lambda_r positive and bounded).
NEWTON_MAX_STEP = 0.25

# Geometry validity limits of the reduced model.
MAX_DEPTH_RATIO = 0.5          # d / R: spherical-cap / small-strain geometry
MAX_LAYER_RATIO_WARN = 3.0     # a / H: substrate correction starts to matter
MAX_LAYER_RATIO_ERROR = 5.0    # a / H: half-space assumption invalid
MIN_JACOBIAN = 0.05            # below this the deformation is inadmissible
MAX_BULK_OVER_SHEAR = 20000.0  # above this the reduced model locks numerically


class ModelError(ValueError):
    """Raised when the requested geometry or parameters are not admissible."""

    def __init__(self, message: str, code: str = "model_error", details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


class State(NamedTuple):
    """Admissible representative deformation state at one depth."""

    lambda_z: np.ndarray
    lambda_r: np.ndarray
    jacobian: np.ndarray
    sigma_true: np.ndarray  # compressive stress, positive in compression (Pa)
    admissible: bool
    converged: bool


@dataclass(frozen=True)
class Derived:
    """Linear-elastic constants implied by the hyperelastic parameters."""

    mu: float
    nu: float
    youngs: float
    effective_modulus: float  # E / (1 - nu^2)
    bulk: float


# ---------------------------------------------------------------------------
# Parameter conversions and validation
# ---------------------------------------------------------------------------


def bulk_from_poisson(mu: float, nu: float) -> float:
    if not (0.0 <= nu < 0.5):
        raise ModelError("Poisson ratio must be in [0, 0.5).", code="invalid_poisson")
    if mu <= 0.0:
        raise ModelError("Shear modulus must be positive.", code="invalid_parameters")
    return 2.0 * mu * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu))


def poisson_from_bulk(mu: float, bulk: float) -> float:
    if bulk <= 0.0 or mu <= 0.0:
        raise ModelError("Shear and bulk moduli must be positive.", code="invalid_parameters")
    return (3.0 * bulk - 2.0 * mu) / (2.0 * (3.0 * bulk + mu))


def validate_parameters(c10: float, c01: float, bulk: float) -> Derived:
    """Validate a Mooney-Rivlin parameter set and derive linear-elastic constants."""
    if not (np.isfinite(c10) and np.isfinite(c01) and np.isfinite(bulk)):
        raise ModelError("Parameters must be finite.", code="invalid_parameters")
    if c10 < 0.0 or c01 < 0.0:
        raise ModelError(
            "C10 and C01 must be non-negative for a stable Mooney-Rivlin solid.",
            code="invalid_parameters",
            details={"c10": c10, "c01": c01},
        )
    mu = 2.0 * (c10 + c01)
    if mu <= 0.0:
        raise ModelError(
            "C10 + C01 must be positive (positive shear modulus).",
            code="invalid_parameters",
            details={"c10": c10, "c01": c01},
        )
    if bulk <= 0.0:
        raise ModelError("Bulk modulus must be positive.", code="invalid_parameters")
    if bulk / mu > MAX_BULK_OVER_SHEAR:
        nu = poisson_from_bulk(mu, bulk)
        raise ModelError(
            "Near-incompressible locking: K/mu ratio exceeds the range where the "
            "displacement-based reduced model is reliable.",
            code="near_incompressible_locking",
            details={
                "bulk_over_shear": bulk / mu,
                "limit": MAX_BULK_OVER_SHEAR,
                "poisson_ratio": nu,
            },
        )
    nu = poisson_from_bulk(mu, bulk)
    if not (0.0 <= nu < 0.5):
        raise ModelError(
            "Parameters imply a Poisson ratio outside [0, 0.5).",
            code="invalid_poisson",
            details={"poisson_ratio": nu},
        )
    youngs = 9.0 * bulk * mu / (3.0 * bulk + mu)
    return Derived(mu=mu, nu=nu, youngs=youngs, effective_modulus=youngs / (1.0 - nu * nu), bulk=bulk)


# ---------------------------------------------------------------------------
# Isochoric + volumetric Mooney-Rivlin energy
# ---------------------------------------------------------------------------


def energy_density(lambda_z: np.ndarray, lambda_r: np.ndarray, c10: float, c01: float, bulk: float) -> np.ndarray:
    """Mooney-Rivlin strain energy density (Pa) for principal stretches.

    Uses the isochoric split so the ``J = 1`` configuration is the minimiser
    as ``bulk -> oo`` (the un-split form has a spurious low-energy branch at
    ``J < 1`` for finite bulk modulus and locks in displacement form).
    """
    j = lambda_z * lambda_r * lambda_r
    i1 = lambda_z * lambda_z + 2.0 * lambda_r * lambda_r
    i2 = 2.0 * lambda_z * lambda_z * lambda_r * lambda_r + lambda_r**4
    j_iso1 = j ** (-2.0 / 3.0) * i1
    j_iso2 = j ** (-4.0 / 3.0) * i2
    return c10 * (j_iso1 - 3.0) + c01 * (j_iso2 - 3.0) + 0.5 * bulk * (j - 1.0) ** 2


def lateral_stretch(lambda_z: np.ndarray, c10: float, c01: float, bulk: float) -> tuple[np.ndarray, bool]:
    """Lateral stretch solving ``dW/dlambda_r = 0`` (free lateral surface).

    Returns the stretch array and whether the iteration converged for every
    point.  Points that fail come back as NaN.  The Newton iteration works in
    ``log(lambda_r)`` space, where the second derivative stays positive for a
    stable solid.
    """
    lz = np.maximum(np.asarray(lambda_z, dtype=float), 1e-12)
    lr = np.power(lz, -0.5)
    h = 1e-6
    active = np.ones_like(lz, dtype=bool)
    converged = np.ones_like(lz, dtype=bool)
    for _ in range(LATERAL_ITERATIONS):
        if not np.any(active):
            break
        safe = np.maximum(lr, 1e-12)
        wp = energy_density(lz, safe * (1.0 + h), c10, c01, bulk)
        wm = energy_density(lz, safe * (1.0 - h), c10, c01, bulk)
        w0 = energy_density(lz, safe, c10, c01, bulk)
        # dW/dln(lr) and d2W/dln(lr)^2
        g = (wp - wm) / (2.0 * h)
        dg = (wp + wm - 2.0 * w0) / (h * h)
        with np.errstate(invalid="ignore", divide="ignore"):
            step = g / dg
        step = np.where(dg > 0.0, np.clip(step, -NEWTON_MAX_STEP, NEWTON_MAX_STEP), 0.0)
        lr_new = safe * np.exp(-step)
        update = active & np.isfinite(lr_new) & (lr_new > 0.0)
        lr = np.where(update, lr_new, lr)
        bad = active & ~update
        converged = converged & ~bad
        active = active & (np.abs(step) > 1e-10)
    # Points still active after the iteration cap never reached the tolerance;
    # they must be reported as unconverged rather than silently accepted.
    converged = converged & ~active
    lr = np.where(converged & np.isfinite(lr) & (lr > 0.0), lr, np.nan)
    return lr, bool(np.all(converged))


def uniaxial_stress(
    lambda_z: np.ndarray, c10: float, c01: float, bulk: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compressive axial Cauchy stress (Pa, positive in compression).

    Returns ``(stress, lambda_r, J, converged)``.
    """
    lz = np.asarray(lambda_z, dtype=float)
    lr, ok = lateral_stretch(lz, c10, c01, bulk)
    h = 1e-6
    lz_safe = np.maximum(lz, 1e-12)
    wp = energy_density(lz_safe * (1.0 + h), lr, c10, c01, bulk)
    wm = energy_density(lz_safe * (1.0 - h), lr, c10, c01, bulk)
    d_w = (wp - wm) / (2.0 * h * lz_safe)
    j = lz_safe * lr * lr
    with np.errstate(invalid="ignore", divide="ignore"):
        sigma = -lz_safe * d_w / j
    return sigma, lr, j, ok


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def contact_radius(depths: np.ndarray, radius: float) -> np.ndarray:
    d = np.asarray(depths, dtype=float)
    a2 = 2.0 * radius * d - d * d
    return np.sqrt(np.maximum(a2, 0.0))


def _local_depths(depth: float, radius: float, samples: int) -> tuple[np.ndarray, np.ndarray]:
    a = float(contact_radius(depth, radius))
    if a <= 0.0:
        return np.zeros(samples), np.zeros(samples)
    r = np.linspace(0.0, a, samples)
    local = depth * np.power(np.maximum(1.0 - (r / a) ** 2, 0.0), 1.5)
    return r, local


def hertz_calibration(nu: float) -> float:
    """Constant that makes the small-strain limit exactly Hertzian.

    For small depth ``sigma ~ 3 mu (1 - lambda_z)`` and
    ``1 - lambda_z = STRAIN_FACTOR * sqrt(d(r)/R)``.  The area mean of
    ``(1 - u^2)^(3/4)`` over the contact disc is ``4/7``, which fixes the
    calibration so that the stress integral reproduces
    ``(4/3) E* sqrt(R) d^(3/2)``.
    """
    mean_profile = 4.0 / 7.0
    return (2.0 / (3.0 * np.pi)) / ((1.0 - nu * nu) * mean_profile * STRAIN_FACTOR)


def hertz_force(depths: np.ndarray, radius: float, derived: "Derived") -> np.ndarray:
    """Linear-elastic Hertzian force for a spherical indenter on a half-space.

    ``F = (4/3) E* sqrt(R) d^(3/2)`` with ``E* = E/(1-nu^2)``.
    """
    d = np.asarray(depths, dtype=float)
    return (
        (4.0 / 3.0)
        * derived.effective_modulus
        * np.sqrt(radius)
        * np.power(np.maximum(d, 0.0), 1.5)
    )


def validate_geometry(depths: np.ndarray, radius: float, thickness: float) -> list[dict]:
    """Validate the indentation geometry for every depth; return warnings.

    Raises :class:`ModelError` for geometry outside the reduced model's
    validity (depth ratio, penetrated layer, half-space assumption).  Returns
    a de-duplicated list of non-fatal warnings.
    """
    d = np.asarray(depths, dtype=float)
    positive = d[d > 0.0]
    if positive.size == 0:
        return []
    worst = float(np.max(positive))
    a = float(contact_radius(worst, radius))
    if worst >= thickness:
        raise ModelError(
            "Indentation depth reaches or exceeds the layer thickness; the Jacobian "
            "would be non-positive.",
            code="layer_penetrated",
            details={"depth_mm": worst * 1e3, "thickness_mm": thickness * 1e3},
        )
    if worst / radius > MAX_DEPTH_RATIO:
        raise ModelError(
            "Indentation depth exceeds the spherical-cap validity limit (d > 0.5 R).",
            code="depth_ratio_exceeded",
            details={"depth_over_radius": worst / radius, "limit": MAX_DEPTH_RATIO},
        )
    ratio = a / thickness
    if ratio > MAX_LAYER_RATIO_ERROR:
        raise ModelError(
            "Contact radius is too large relative to layer thickness; the half-space "
            "assumption of the reduced model is invalid.",
            code="layer_too_thin",
            details={"a_over_h": ratio, "limit": MAX_LAYER_RATIO_ERROR},
        )
    warnings: list[dict] = []
    if ratio > MAX_LAYER_RATIO_WARN:
        warnings.append(
            {
                "code": "layer_correction_uncertain",
                "severity": "warning",
                "message": (
                    f"Contact radius reaches {ratio:.2f} x the layer thickness; substrate "
                    "stiffening is significant and the fit uncertainty is larger."
                ),
                "details": {"a_over_h": ratio},
            }
        )
    return warnings


def _forward_batch(
    depths: np.ndarray,
    radius: float,
    thickness: float,
    c10: float,
    c01: float,
    bulk: float,
    radial_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised force evaluation over an array of positive depths.

    Returns ``(forces, min_lambda_z, min_jacobian)``.
    """
    d = np.asarray(depths, dtype=float)
    a = contact_radius(d, radius)
    u = np.linspace(0.0, 1.0, radial_samples)
    r = a[:, None] * u[None, :]
    local = d[:, None] * np.power(np.maximum(1.0 - u[None, :] ** 2, 0.0), 1.5)
    lz = 1.0 - np.maximum(
        STRAIN_FACTOR * np.sqrt(np.maximum(local, 0.0) / radius), d[:, None] / thickness
    )
    sigma, lr, jac, converged = uniaxial_stress(lz, c10, c01, bulk)
    if not converged:
        raise ModelError(
            "Near-incompressible locking: the free-surface Newton iteration did not "
            "converge for this parameter set.",
            code="lateral_iteration_failed",
            details={"bulk_over_shear": None},
        )
    k_h = hertz_calibration(poisson_from_bulk(2.0 * (c10 + c01), bulk))
    with np.errstate(invalid="ignore"):
        forces = k_h * np.trapezoid(sigma * 2.0 * np.pi * r, x=r, axis=1)
    return forces, np.min(lz, axis=1), np.min(jac, axis=1)


# Depths evaluated per vectorised batch.  Bounds the peak array footprint for
# very long curves (50k points) so a single run stays well inside its memory
# budget; 4096 depths x 40 radial samples is ~160k doubles per temporary.
FORWARD_CHUNK = 4096


def predict_force(
    depths: np.ndarray,
    radius: float,
    thickness: float,
    c10: float,
    c01: float,
    bulk: float,
    radial_samples: int = RADIAL_SAMPLES,
) -> np.ndarray:
    """Forward model: force (N) for each indentation depth (m).

    Vectorised across depths in bounded chunks, so very long curves are
    evaluated without materialising the full depth x radial grid at once.
    """
    if radius <= 0.0 or thickness <= 0.0:
        raise ModelError("Indenter radius and layer thickness must be positive.", code="invalid_geometry")
    validate_parameters(c10, c01, bulk)
    d = np.asarray(depths, dtype=float)
    if not np.all(np.isfinite(d)):
        raise ModelError("Indentation depths must be finite.", code="invalid_geometry")
    out = np.zeros_like(d)
    pos_indices = np.flatnonzero(d > 0.0)
    if pos_indices.size == 0:
        return out
    dp = d[pos_indices]
    if dp.max() > 2.0 * radius:
        raise ModelError("Indentation depth exceeds the indenter diameter.", code="depth_ratio_exceeded")
    validate_geometry(dp, radius, thickness)
    for start in range(0, dp.size, FORWARD_CHUNK):
        chunk = dp[start : start + FORWARD_CHUNK]
        forces, min_lz, min_jac = _forward_batch(chunk, radius, thickness, c10, c01, bulk, radial_samples)
        if np.any(min_lz <= 0.0) or np.any(min_jac <= MIN_JACOBIAN):
            raise ModelError(
                "Negative or collapsed Jacobian: the deformation state is inadmissible.",
                code="negative_jacobian",
                details={
                    "min_jacobian": float(np.min(min_jac)),
                    "min_lambda_z": float(np.min(min_lz)),
                    "limit": MIN_JACOBIAN,
                },
            )
        if np.any(~np.isfinite(forces)) or np.any(forces <= 0.0):
            raise ModelError(
                "Model produced a non-physical (negative or non-finite) force.",
                code="nonphysical_force",
            )
        out[pos_indices[start : start + FORWARD_CHUNK]] = forces
    return out


def amplification(
    depths: np.ndarray,
    radius: float,
    thickness: float,
    c10: float,
    c01: float,
    bulk: float,
    radial_samples: int = RADIAL_SAMPLES,
) -> np.ndarray:
    """Finite-strain force divided by the linear Hertzian force.

    Values near 1 indicate a linear (small-strain) curve where ``C01`` is
    poorly identifiable.
    """
    d = np.asarray(depths, dtype=float)
    derived = validate_parameters(c10, c01, bulk)
    force = predict_force(d, radius, thickness, c10, c01, bulk, radial_samples)
    hertz = hertz_force(d, radius, derived)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(hertz > 0.0, force / hertz, np.nan)


def indentation_stress(forces: np.ndarray, depths: np.ndarray, radius: float) -> np.ndarray:
    """Mean contact pressure (Pa): F / (pi a^2)."""
    a = contact_radius(depths, radius)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(forces, dtype=float) / (np.pi * a * a)


def stress_series(depths: np.ndarray, forces: np.ndarray, radius: float) -> list[dict[str, float]]:
    """Compact per-point series for the UI / API response."""
    a = contact_radius(depths, radius)
    p = indentation_stress(forces, depths, radius)
    out: list[dict[str, float]] = []
    for d, f, ai, pi in zip(depths, forces, a, p):
        out.append(
            {
                "displacement_mm": float(d) * 1e3,
                "force_n": float(f),
                "contact_radius_mm": float(ai) * 1e3,
                "indentation_stress_mpa": float(pi) / 1e6,
            }
        )
    return out
