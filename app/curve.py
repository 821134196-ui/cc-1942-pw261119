"""Parsing and validation of uploaded force-displacement curves.

Accepted inputs
---------------
* CSV / whitespace text with (at least) two columns: displacement, force.
  A header row is detected and ignored.  Column order is displacement first
  unless a header names the columns (``displacement``/``force``).
* JSON: either a list of ``[d, f]`` pairs, a list of objects with
  ``displacement_mm`` / ``force_n`` keys, or an object with a ``points`` array.
* Optional namesake keys: ``displacement``/``f``/``d``, ``force``/``f_n``.

Units are millimetres and newtons.  Everything is converted to SI
(metres, newtons) before fitting.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass

import numpy as np

from .config import settings

SUPPORTED_SUFFIXES = {".csv", ".txt", ".tsv", ".dat", ".json", ".curve"}
UNIT_SCALE = {"mm": 1e-3, "m": 1.0, "um": 1e-6, "µm": 1e-6}


class CurveError(ValueError):
    """Raised for a curve that cannot be parsed or is not physically valid."""

    def __init__(self, message: str, code: str = "invalid_curve", details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass
class Curve:
    """Parsed curve in SI units, sorted, with duplicates handling metadata."""

    displacement_m: np.ndarray
    force_n: np.ndarray
    source: str
    raw_count: int
    duplicate_count: int
    duplicate_policy: str
    discarded: int
    pre_contact_force_n: float = 0.0

    @property
    def count(self) -> int:
        return int(self.displacement_m.size)


def _to_float(value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
    else:
        text = str(value).strip().replace(",", ".")
        if text == "":
            return None
        try:
            f = float(text)
        except ValueError:
            return None
    if not math.isfinite(f):
        return None
    return f


def _header_index(header: list[str]) -> tuple[int, int]:
    """Map header names to (displacement, force) column indices."""
    lowered = [h.strip().lower() for h in header]
    d_idx = next(
        (i for i, h in enumerate(lowered) if h in {"displacement", "depth", "displacement_mm", "d_mm", "disp"}),
        None,
    )
    f_idx = next((i for i, h in enumerate(lowered) if h in {"force", "load", "force_n", "load_n", "f_n", "force_kn"}),
                 None)
    if d_idx is not None and f_idx is not None:
        return d_idx, f_idx
    if d_idx is not None and f_idx is None and len(header) >= 2:
        return d_idx, 1 - int(d_idx == 1)  # the other of a two-column file
    return 0, 1


def parse_text(text: str, source: str, duplicate_policy: str = "error") -> Curve:
    """Parse delimited text into a :class:`Curve`.

    Row order is normalised: samples are sorted by displacement, because the
    reduced model is single-valued in depth.  Repeated displacement values are
    *repeated measurement points* and follow ``duplicate_policy``.
    """
    text = text.lstrip("﻿")
    if len(text) > settings.max_upload_bytes:
        raise CurveError("Curve exceeds the maximum allowed size.", code="too_large")
    sample = text[:4096]
    delim = ","
    whitespace = False
    if sample.count("\t") > sample.count(","):
        delim = "\t"
    elif sample.count(",") == 0 and sample.count(";") > 0:
        delim = ";"
    elif sample.count(",") == 0 and sample.count("\t") == 0 and sample.count(";") == 0:
        # Plain whitespace-separated columns (common instrument export).
        whitespace = True

    if whitespace:
        rows = [line.split() for line in text.splitlines()]
    else:
        rows = list(csv.reader(io.StringIO(text), delimiter=delim))
    if not rows:
        raise CurveError("The uploaded curve is empty.", code="empty_curve")

    first = rows[0]
    has_header = any(_to_float(cell) is None for cell in first if str(cell).strip())
    d_idx, f_idx = (0, 1)
    start = 0
    if has_header:
        d_idx, f_idx = _header_index([str(c).strip() for c in first])
        start = 1
        if d_idx >= len(first) or f_idx >= len(first):
            raise CurveError("Header does not contain two data columns.", code="invalid_header")

    depths: list[float] = []
    forces: list[float] = []
    discarded = 0
    for row in rows[start:]:
        if not row or all(not str(c).strip() for c in row):
            continue
        if len(row) <= max(d_idx, f_idx):
            discarded += 1
            continue
        d = _to_float(row[d_idx])
        f = _to_float(row[f_idx])
        if d is None or f is None:
            discarded += 1
            continue
        depths.append(d)
        forces.append(f)

    if len(depths) < settings.min_points:
        raise CurveError(
            f"At least {settings.min_points} valid (displacement, force) points are required; "
            f"found {len(depths)}.",
            code="too_few_points",
            details={"found": len(depths), "required": settings.min_points},
        )
    if len(depths) > settings.max_points:
        raise CurveError(
            f"Curve has {len(depths)} points; the limit is {settings.max_points}.",
            code="too_many_points",
            details={"found": len(depths), "limit": settings.max_points},
        )
    return _build_curve(np.asarray(depths), np.asarray(forces), source, len(rows) - start, duplicate_policy, discarded)


def parse_json(text: str, source: str, duplicate_policy: str = "average") -> Curve:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CurveError(f"Invalid JSON: {exc.msg}.", code="invalid_json") from exc
    points = payload
    if isinstance(payload, dict):
        for key in ("points", "curve", "data"):
            if key in payload:
                points = payload[key]
                break
        else:
            raise CurveError("JSON object must contain a 'points' array.", code="invalid_json")
    if not isinstance(points, list):
        raise CurveError("JSON points must be an array of pairs or objects.", code="invalid_json")
    if len(points) > settings.max_points:
        raise CurveError("Curve exceeds the maximum number of points.", code="too_many_points")

    depths: list[float] = []
    forces: list[float] = []
    discarded = 0
    for item in points:
        if isinstance(item, dict):
            d = _to_float(item.get("displacement_mm", item.get("displacement", item.get("d"))))
            f = _to_float(item.get("force_n", item.get("force", item.get("f"))))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            d = _to_float(item[0])
            f = _to_float(item[1])
        else:
            d, f = None, None
        if d is None or f is None:
            discarded += 1
            continue
        depths.append(d)
        forces.append(f)

    if len(depths) < settings.min_points:
        raise CurveError(
            f"At least {settings.min_points} valid points are required; found {len(depths)}.",
            code="too_few_points",
            details={"found": len(depths), "required": settings.min_points},
        )
    return _build_curve(np.asarray(depths), np.asarray(forces), source, len(points), duplicate_policy, discarded)


def parse_bytes(
    data: bytes,
    filename: str,
    duplicate_policy: str = "average",
) -> Curve:
    if len(data) > settings.max_upload_bytes:
        raise CurveError(
            f"Upload is {len(data)} bytes; the limit is {settings.max_upload_bytes}.",
            code="too_large",
        )
    suffix = ""
    if "." in filename:
        suffix = "." + filename.rsplit(".", 1)[1].lower()
    if suffix and suffix not in SUPPORTED_SUFFIXES:
        raise CurveError(
            f"Unsupported file type '{suffix}'. Use CSV, TSV, TXT or JSON.",
            code="unsupported_type",
            details={"suffix": suffix},
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CurveError("File is not valid UTF-8 text.", code="invalid_encoding") from exc
    if suffix == ".json":
        return parse_json(text, filename, duplicate_policy)
    return parse_text(text, filename, duplicate_policy)


def resolve_duplicates(
    depths_mm: np.ndarray,
    forces_n: np.ndarray,
    policy: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Collapse repeated measurement points.

    ``policy`` is ``error`` (reject), ``average`` (mean force per displacement)
    or ``last`` (keep the last reading).  Returns the collapsed arrays and the
    number of duplicate readings removed.
    """
    if policy not in {"error", "average", "last"}:
        raise CurveError(
            "duplicate_policy must be one of 'error', 'average', 'last'.",
            code="invalid_duplicate_policy",
        )
    order = np.argsort(depths_mm, kind="stable")
    d = depths_mm[order]
    f = forces_n[order]
    # Duplicates are repeated *measurement points*: equal displacement (to
    # measurement resolution) among the sorted samples.
    same = np.isclose(d[1:], d[:-1], rtol=1e-9, atol=1e-12) if d.size > 1 else np.zeros(0, dtype=bool)
    if not np.any(same):
        return d, f, 0
    if policy == "error":
        idx = np.nonzero(same)[0]
        raise CurveError(
            "Repeated measurement points detected. Choose duplicate_policy 'average' "
            "or 'last', or remove the repetition.",
            code="duplicate_measurement_points",
            details={
                "duplicate_count": int(same.sum()),
                "example_displacement_mm": float(d[idx[0]]),
                "displacement_mm": [float(d[i]) for i in idx[:10]],
            },
        )

    out_d: list[float] = []
    out_f: list[float] = []
    i = 0
    removed = 0
    n = int(d.size)
    while i < n:
        j = i + 1
        while j < n and np.isclose(d[j], d[i], rtol=1e-9, atol=1e-12):
            j += 1
        group_f = f[i:j]
        if policy == "average":
            out_f.append(float(np.mean(group_f)))
        else:
            out_f.append(float(group_f[-1]))
        out_d.append(float(d[i]))
        removed += j - i - 1
        i = j
    return np.asarray(out_d), np.asarray(out_f), removed


def _build_curve(
    depths_mm: np.ndarray,
    forces_n: np.ndarray,
    source: str,
    raw_count: int,
    duplicate_policy: str,
    discarded: int,
) -> Curve:
    if not np.all(np.isfinite(depths_mm)) or not np.all(np.isfinite(forces_n)):
        raise CurveError("Curve contains non-finite values.", code="non_finite")
    if np.any(depths_mm < 0.0):
        raise CurveError(
            "Displacement must be non-negative.",
            code="negative_displacement",
            details={"min_displacement_mm": float(np.min(depths_mm))},
        )
    if np.any(forces_n < 0.0):
        raise CurveError(
            "Force must be non-negative (compressive load convention).",
            code="negative_force",
            details={"min_force_n": float(np.min(forces_n))},
        )

    d_mm, f_n, removed = resolve_duplicates(depths_mm, forces_n, duplicate_policy)
    if d_mm.size < settings.min_points:
        raise CurveError(
            f"After removing duplicates only {d_mm.size} points remain; "
            f"at least {settings.min_points} distinct points are required.",
            code="too_few_points",
            details={"found": int(d_mm.size), "required": settings.min_points},
        )

    # Leading zero-displacement points carry no indentation information and the
    # model is singular at d = 0.  Rows with *zero* force are simply dropped.
    # A non-zero force at zero displacement is a real pre-contact preload (the
    # indenter is already touching): keep it as the offset, subtract it from
    # the whole curve and report it, rather than flagging the curve as
    # non-monotonic.  Only *leading* zeros are handled here: a zero *inside*
    # the curve is a repeated touch point and is rejected below.
    at_zero = np.isclose(d_mm, 0.0, atol=1e-12)
    leading = 0
    pre_contact_force = 0.0
    while leading < d_mm.size and at_zero[leading]:
        if np.isclose(f_n[leading], 0.0, atol=1e-12):
            leading += 1
            continue
        if leading == 0:
            # Only the very first reading defines the offset; a second distinct
            # zero-displacement reading is a repeated measurement point and is
            # left for the strict-monotonicity check below.
            pre_contact_force = float(f_n[0])
            leading = 1
            continue
        break
    if leading:
        d_mm = d_mm[leading:]
        f_n = f_n[leading:]
        if pre_contact_force > 0.0:
            f_n = f_n - pre_contact_force
            if np.any(f_n < 0.0):
                raise CurveError(
                    "After subtracting the pre-contact offset, the curve has negative "
                    "force: the load cell reading is not consistent.",
                    code="negative_force",
                    details={"pre_contact_force_n": pre_contact_force,
                             "min_force_n": float(np.min(f_n))},
                )
    if d_mm.size == 0:
        raise CurveError("No points beyond first contact; the curve cannot be fitted.",
                         code="no_indentation")
    if at_zero[leading:].any():
        raise CurveError(
            "The curve returns to zero displacement after contact has started.",
            code="non_monotonic_displacement",
        )
    if d_mm.size < settings.min_points:
        raise CurveError(
            f"Too few points beyond first contact ({d_mm.size}); the fit needs at least "
            f"{settings.min_points}.",
            code="too_few_points",
            details={"found": int(d_mm.size), "required": settings.min_points},
        )

    # Strictly increasing displacement is required for fitting (the reduced
    # model is single-valued in d).
    if np.any(np.diff(d_mm) <= 0.0):
        raise CurveError("Displacement must be strictly increasing along the curve.",
                         code="non_monotonic_displacement")

    # Measurement noise floor: thousands of points are downsampled for speed;
    # the fit residuals use the original points, so subsampling is only for
    # the solver's work set.
    return Curve(
        displacement_m=d_mm * UNIT_SCALE["mm"],
        force_n=f_n,
        source=source,
        raw_count=raw_count,
        duplicate_count=removed,
        duplicate_policy=duplicate_policy,
        discarded=discarded,
        pre_contact_force_n=pre_contact_force,
    )
