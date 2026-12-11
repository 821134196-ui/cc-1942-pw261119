"""Inverse problem: recovery, robustness to noise, explainable rejections."""

from __future__ import annotations

import numpy as np
import pytest

from app import curve as cv
from app import fit, physics


def _curve(d_mm, f_n, policy="average"):
    return cv.Curve(
        displacement_m=d_mm * 1e-3,
        force_n=f_n,
        source="test",
        raw_count=len(d_mm),
        duplicate_count=0,
        duplicate_policy=policy,
        discarded=0,
    )


def test_recovers_clean_parameters(synthetic_curve):
    d, f = synthetic_curve(c10=1.0e6, c01=0.3e6, max_depth_mm=2.2, points=80)
    result = fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert result.c10_pa == pytest.approx(1.0e6, rel=2e-2)
    assert result.c01_pa == pytest.approx(0.3e6, rel=5e-2)
    assert result.r_squared > 0.999
    assert result.relative_rmse < 1e-3


def test_recovers_neo_hookean(synthetic_curve):
    d, f = synthetic_curve(c10=1.2e6, c01=0.0, max_depth_mm=2.2, points=80)
    result = fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert result.c10_pa == pytest.approx(1.2e6, rel=2e-2)
    assert result.c01_pa < 0.05 * result.c10_pa
    assert any(diag.code == "c01_at_zero" for diag in result.diagnostics)


def test_noisy_curve_parameters_within_band(synthetic_curve):
    d, f = synthetic_curve(c10=1.0e6, c01=0.3e6, max_depth_mm=2.2, points=200, noise=0.005, seed=3)
    result = fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert result.c10_pa == pytest.approx(1.0e6, rel=0.15)
    assert result.c01_pa == pytest.approx(0.3e6, rel=0.5)
    assert result.relative_rmse < 0.05


def test_shallow_curve_flags_c01_identifiability(synthetic_curve):
    # d/R = 0.004: curve is essentially linear, C01 leverage barely above the
    # absolute floor but the parameter is not resolved at 1 % noise.
    d, f = synthetic_curve(c10=1.0e6, c01=0.3e6, max_depth_mm=0.02, points=80, noise=0.01)
    result = fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    codes = {diag.code for diag in result.diagnostics}
    assert codes & {"c01_poorly_identifiable", "c01_unresolved"}


def test_ultra_shallow_flags_leverage_floor(synthetic_curve):
    d, f = synthetic_curve(c10=1.0e6, c01=0.3e6, max_depth_mm=0.01, points=60)
    result = fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert any(diag.code == "c01_poorly_identifiable" for diag in result.diagnostics)


def test_rejects_locking_poisson(synthetic_curve):
    d, f = synthetic_curve(max_depth_mm=2.0)
    with pytest.raises(fit.FitError) as exc:
        fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.49995)
    assert exc.value.code == "near_incompressible_locking"


def test_just_touching_no_load_rejected():
    d = np.linspace(0, 1.0, 10)
    f = np.zeros_like(d)
    with pytest.raises(fit.FitError) as exc:
        fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert exc.value.code == "indenter_just_touching"


def test_just_touching_tiny_loads_rejected():
    d = np.linspace(0, 1.0, 20)
    f = np.full_like(d, 1e-9)  # load-cell noise only
    f[0] = 0.0
    with pytest.raises(fit.FitError) as exc:
        fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert exc.value.code == "indenter_just_touching"


def test_layer_penetration_rejected():
    d = np.linspace(0.1, 20.0, 20)  # 20 mm into a 10 mm layer
    f = np.linspace(0.0, 100.0, 20)
    with pytest.raises(fit.FitError) as exc:
        fit.fit_curve(_curve(d, f), 5e-3, 10e-3, 0.495)
    assert exc.value.code in {"layer_penetrated", "negative_jacobian"}


def test_depth_ratio_rejected():
    d = np.linspace(0.1, 3.0, 20)  # 3 mm into a 5 mm-radius indenter
    f = np.linspace(0.0, 100.0, 20)
    with pytest.raises(fit.FitError) as exc:
        fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert exc.value.code == "depth_ratio_exceeded"


def test_invalid_poisson_rejected(synthetic_curve):
    d, f = synthetic_curve(max_depth_mm=1.0)
    for nu in (0.0, 0.5, -0.1):
        with pytest.raises(fit.FitError) as exc:
            fit.fit_curve(_curve(d, f), 5e-3, 30e-3, nu)
        assert exc.value.code == "invalid_poisson"


def test_parameter_uncertainty_present(synthetic_curve):
    d, f = synthetic_curve(max_depth_mm=2.2, points=120, noise=0.002)
    result = fit.fit_curve(_curve(d, f), 5e-3, 30e-3, 0.495)
    assert result.c10_std_pa is not None and result.c10_std_pa > 0
    assert result.c01_std_pa is not None and result.c01_std_pa > 0
