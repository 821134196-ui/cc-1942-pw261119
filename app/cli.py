"""Command-line entry points.

    python -m app.cli serve            # run the HTTP service
    python -m app.cli fit curve.csv --radius-mm 5 --thickness-mm 30
    python -m app.cli sizecurve curve.csv   # dry-run validation, no fit
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _read_curve(path: Path):
    from .curve import parse_bytes

    return parse_bytes(path.read_bytes(), path.name)


def cmd_fit(args: argparse.Namespace) -> int:
    from . import physics
    from .curve import CurveError
    from .fit import FitError, fit_curve

    curve = _read_curve(Path(args.curve))
    try:
        result = fit_curve(
            curve,
            radius_m=args.radius_mm * 1e-3,
            thickness_m=args.thickness_mm * 1e-3,
            poisson_ratio=args.poisson,
            time_budget_s=args.timeout,
        )
    except (CurveError, FitError) as exc:
        code = getattr(exc, "code", "fit_failed")
        details = getattr(exc, "details", {})
        print(json.dumps({"ok": False, "code": code, "message": str(exc), "details": details}, indent=2))
        return 2
    payload = {
        "ok": True,
        "parameters": result.parameter_dict(),
        "fit_quality": {
            "rmse_n": result.rmse_n,
            "relative_rmse": result.relative_rmse,
            "r_squared": result.r_squared,
            "points_used": result.points_used,
            "c01_leverage_at_max_depth": result.c01_leverage_at_max,
        },
        "diagnostics": [d.as_dict() for d in result.diagnostics],
        "wall_time_s": result.wall_time_s,
    }
    print(json.dumps(payload, indent=2))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from .curve import CurveError

    try:
        curve = _read_curve(Path(args.curve))
    except CurveError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": str(exc)}, indent=2))
        return 2
    print(
        json.dumps(
            {
                "ok": True,
                "points": curve.count,
                "duplicates_merged": curve.duplicate_count,
                "max_displacement_mm": float(np.max(curve.displacement_m)) * 1e3,
                "max_force_n": float(np.max(curve.force_n)),
            },
            indent=2,
        )
    )
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .config import settings

    uvicorn.run(
        "app.main:app",
        host=args.host or settings.host,
        port=args.port or settings.port,
        log_level=args.log_level,
    )
    return 0


def cmd_slo(args: argparse.Namespace) -> int:
    from .config import ensure_runtime_dirs, settings
    from .main import AppState, _availability

    ensure_runtime_dirs()
    state = AppState()
    try:
        report = _availability(state, 0.999, 30)
    finally:
        state.pool.shutdown()
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sealfit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(func=cmd_serve)

    fit = sub.add_parser("fit", help="fit a curve file from the command line")
    fit.add_argument("curve")
    fit.add_argument("--radius-mm", type=float, required=True)
    fit.add_argument("--thickness-mm", type=float, required=True)
    fit.add_argument("--poisson", type=float, default=0.495)
    fit.add_argument("--timeout", type=float, default=30.0)
    fit.set_defaults(func=cmd_fit)

    validate = sub.add_parser("validate", help="parse and validate a curve without fitting")
    validate.add_argument("curve")
    validate.set_defaults(func=cmd_validate)

    slo = sub.add_parser("slo", help="print the availability report")
    slo.set_defaults(func=cmd_slo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
