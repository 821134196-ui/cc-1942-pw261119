"""Physics forward model: Hertz limit, monotonicity, C01 sensitivity, failures."""

from __future__ import annotations

import numpy as np
import pytest

from app import physics as ph


def test_hertz_small_strain_limit():
    radius, thickness = 5e-3, 30e-3
    c10, c01 = 1.0e6, 0.3e6
    nu = 0.495
    bulk = ph.bulk_from_poisson(2 * (c10 + c01), nu)
    d = np.array([1e-8, 1e-7, 1e-6])
    derived = ph.validate_parameters(c10, c01, bulk)
    ratio = ph.predict_force(d, radius, thickness, c10, c01, bulk) / ph.hertz_force(d, radius, derived)
    assert np.allclose(ratio, 1.0, rtol=2e-3)


def test_force_scales_with_modulus():
    """Doubling both constants at fixed Poisson ratio must double the force."""
    radius, thickness = 5e-3, 30e-3
    nu = 0.495
    d = np.array([1e-3])
    bulk1 = ph.bulk_from_poisson(2.2e6, nu)
    bulk2 = ph.bulk_from_poisson(4.4e6, nu)
    f1 = ph.predict_force(d, radius, thickness, 1e6, 0.1e6, bulk1)[0]
    f2 = ph.predict_force(d, radius, thickness, 2e6, 0.2e6, bulk2)[0]
    assert f2 == pytest.approx(2 * f1, rel=2e-4)


def test_c01_changes_curve_shape():
    """At fixed shear modulus, C01 must change the finite-strain shape."""
    radius, thickness = 5e-3, 30e-3
    bulk = ph.bulk_from_poisson(2.6e6, 0.495)
    d = np.array([1e-3, 2.2e-3])
    f_c10 = ph.predict_force(d, radius, thickness, 1.3e6, 0.0, bulk)
    f_c01 = ph.predict_force(d, radius, thickness, 0.0, 1.3e6, bulk)
    assert not np.allclose(f_c01 / f_c10, 1.0, rtol=1e-3)


def test_force_is_monotonic():
    radius, thickness = 5e-3, 30e-3
    bulk = ph.bulk_from_poisson(2.6e6, 0.495)
    d = np.linspace(1e-6, 2.5e-3, 300)
    f = ph.predict_force(d, radius, thickness, 1e6, 0.3e6, bulk)
    assert np.all(np.diff(f) > 0.0)


def test_layer_penetration_raises_negative_jacobian():
    with pytest.raises(ph.ModelError) as exc:
        ph.predict_force(
            np.array([3e-3]), 5e-3, 2e-3, 1e6, 0.3e6, ph.bulk_from_poisson(2.6e6, 0.495)
        )
    assert exc.value.code == "layer_penetrated"


def test_geometry_depth_ratio_limit():
    with pytest.raises(ph.ModelError) as exc:
        ph.predict_force(
            np.array([3e-3]), 5e-3, 30e-3, 1e6, 0.3e6, ph.bulk_from_poisson(2.6e6, 0.495)
        )
    assert exc.value.code == "depth_ratio_exceeded"


def test_geometry_thin_layer_warning():
    # a ~ 2.18 mm at d = 0.5 mm; H = 0.6 mm gives a/H ~ 3.6.
    warnings = ph.validate_geometry(np.array([0.5e-3]), 5e-3, 0.6e-3)
    assert any(w["code"] == "layer_correction_uncertain" for w in warnings)


def test_thin_layer_error():
    with pytest.raises(ph.ModelError) as exc:
        ph.validate_geometry(np.array([0.35e-3]), 5e-3, 0.36e-3)
    assert exc.value.code == "layer_too_thin"


def test_near_incompressible_locking_rejected():
    mu = 2.0 * (1e6 + 0.3e6)
    bulk = 1e5 * mu  # K/mu far above the stable range
    with pytest.raises(ph.ModelError) as exc:
        ph.validate_parameters(1e6, 0.3e6, bulk)
    assert exc.value.code == "near_incompressible_locking"


def test_negative_constants_rejected():
    with pytest.raises(ph.ModelError) as exc:
        ph.validate_parameters(-1e5, 1e6, ph.bulk_from_poisson(2e6, 0.495))
    assert exc.value.code == "invalid_parameters"


def test_indentation_stress_definition():
    radius = 5e-3
    d = np.array([1e-3])
    a = float(ph.contact_radius(d, radius)[0])
    f = np.array([10.0])
    p = ph.indentation_stress(f, d, radius)
    assert p[0] == pytest.approx(10.0 / (np.pi * a * a))


def test_contact_radius_geometric():
    radius = 5e-3
    d = 2e-3
    a = float(ph.contact_radius(np.array([d]), radius)[0])
    assert a == pytest.approx(np.sqrt(2 * radius * d - d * d))
