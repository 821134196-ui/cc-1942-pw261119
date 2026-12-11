"""Shared fixtures."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pytest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SEALFIT_DATA_DIR", str(tmp_path))
    return tmp_path


@pytest.fixture()
def synthetic_curve():
    """Return a builder for noise-free synthetic curves (mm, N)."""

    from app import physics

    def build(
        c10: float = 1.0e6,
        c01: float = 0.3e6,
        radius_mm: float = 5.0,
        thickness_mm: float = 30.0,
        poisson: float = 0.495,
        max_depth_mm: float = 2.2,
        points: int = 80,
        noise: float = 0.0,
        seed: int = 0,
    ):
        radius_m = radius_mm * 1e-3
        thickness_m = thickness_mm * 1e-3
        bulk = physics.bulk_from_poisson(2.0 * (c10 + c01), poisson)
        d = np.linspace(0.0, max_depth_mm * 1e-3, points)
        f = physics.predict_force(d, radius_m, thickness_m, c10, c01, bulk)
        if noise:
            rng = np.random.default_rng(seed)
            f = f * (1.0 + noise * rng.standard_normal(f.size))
        return d * 1e3, f

    return build


@pytest.fixture()
def client_factory(data_dir):
    """Build an isolated TestClient (the pool is per-application)."""
    import importlib

    import app.main as main
    from fastapi.testclient import TestClient

    contexts = []

    def factory():
        importlib.reload(main)
        cm = TestClient(main.create_app())
        client = cm.__enter__()
        contexts.append(cm)
        return client

    try:
        yield factory
    finally:
        for cm in contexts:
            cm.__exit__(None, None, None)
