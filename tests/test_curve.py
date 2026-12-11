"""Curve parsing / validation: formats, units, duplicates, contact handling."""

from __future__ import annotations

import numpy as np
import pytest

from app import curve as cv


def _csv(points) -> str:
    return "displacement_mm,force_n\n" + "\n".join(f"{d},{f}" for d, f in points) + "\n"


def test_parse_csv_with_header():
    text = _csv([(0, 0), (0.1, 1.2), (0.2, 3.4), (0.3, 6.1), (0.4, 9.5), (0.5, 12.0)])
    c = cv.parse_bytes(text.encode(), "curve.csv")
    assert c.count == 5
    assert c.displacement_m[0] == pytest.approx(1e-4)


def test_parse_headerless_whitespace():
    c = cv.parse_text("0 0\n1 2\n2 4\n3 6\n4 8\n5 11\n", "curve.txt")
    assert c.count == 5
    assert c.force_n[-1] == pytest.approx(11.0)


def test_parse_json_pairs():
    text = '[[0,0],[1,2],[2,4],[3,6],[4,8],[5,11]]'
    c = cv.parse_json(text, "curve.json")
    assert c.count == 5


def test_parse_json_objects():
    pts = [{"displacement_mm": i, "force_n": 2.0 * i} for i in range(6)]
    import json

    c = cv.parse_json(json.dumps(pts), "c.json")
    assert c.count == 5


def test_semicolon_delimiter():
    c = cv.parse_text("0;0\n1;2\n2;4\n3;6\n4;8\n5;11\n", "c.csv")
    assert c.count == 5


def test_rejects_duplicate_measurement_points_by_default():
    text = _csv([(0, 0), (1, 2), (1, 4), (2, 6), (3, 8), (4, 10), (5, 13)])
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_text(text, "c.csv")
    assert exc.value.code == "duplicate_measurement_points"
    assert exc.value.details["duplicate_count"] == 1


def test_duplicates_averaged():
    text = _csv([(0, 0), (1, 2), (1, 4), (2, 6), (3, 8), (4, 10), (5, 13)])
    c = cv.parse_text(text, "c.csv", duplicate_policy="average")
    assert c.duplicate_count == 1
    row = np.flatnonzero(np.isclose(c.displacement_m, 1e-3))
    assert c.force_n[row][0] == pytest.approx(3.0)


def test_duplicates_last():
    text = _csv([(0, 0), (1, 2), (1, 4), (2, 6), (3, 8), (4, 10), (5, 13)])
    c = cv.parse_text(text, "c.csv", duplicate_policy="last")
    row = np.flatnonzero(np.isclose(c.displacement_m, 1e-3))
    assert c.force_n[row][0] == pytest.approx(4.0)


def test_out_of_order_rows_are_sorted():
    text = _csv([(0, 0), (2, 4), (1, 2), (3, 6), (4, 8), (5, 11)])
    c = cv.parse_text(text, "c.csv")
    assert c.count == 5
    assert np.all(np.diff(c.displacement_m) > 0)


def test_rejects_negative_force():
    text = _csv([(0, 0), (1, -2), (2, 4), (3, 6), (4, 8), (5, 11)])
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_text(text, "c.csv")
    assert exc.value.code == "negative_force"


def test_rejects_too_few_points():
    text = _csv([(0, 0), (1, 2), (2, 4)])
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_text(text, "c.csv")
    assert exc.value.code == "too_few_points"


def test_rejects_empty():
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_text("", "c.csv")
    assert exc.value.code in {"empty_curve", "too_few_points"}


def test_rejects_unsupported_type():
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_bytes(b"0,0\n1,1\n", "curve.xlsx")
    assert exc.value.code == "unsupported_type"


def test_rejects_non_utf8():
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_bytes(b"\xff\xfe\x00\x01", "curve.csv")
    assert exc.value.code == "invalid_encoding"


def test_leading_zero_contact_points_trimmed():
    text = _csv([(0, 0), (0, 0), (1, 2), (2, 4), (3, 6), (4, 8), (5, 11)])
    # Two zero-displacement readings are themselves duplicates; the parser
    # either rejects or merges them before trimming the leading contact zeros.
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_text(text, "c.csv")
    assert exc.value.code == "duplicate_measurement_points"
    c = cv.parse_text(text, "c.csv", duplicate_policy="average")
    assert c.count == 5
    assert c.displacement_m[0] > 0.0


def test_return_to_zero_is_a_duplicate_measurement_point():
    text = _csv([(0, 0), (1, 2), (2, 4), (0, 0), (3, 6), (4, 8), (5, 11)])
    with pytest.raises(cv.CurveError) as exc:
        cv.parse_text(text, "c.csv")
    assert exc.value.code == "duplicate_measurement_points"
    c = cv.parse_text(text, "c.csv", duplicate_policy="average")
    assert c.count == 5


def test_single_column_header_uses_other_column():
    text = "displacement_mm,load\n0,0\n0.1,1\n0.2,2\n0.3,3\n0.4,4\n0.5,5\n"
    c = cv.parse_text(text, "c.csv")
    assert c.count == 5


def test_pre_contact_offset_is_removed_and_reported():
    # The indenter is already touching at zero displacement: a non-zero load
    # at d = 0 is a preload offset, not a malformed curve.
    text = _csv([(0, 0.25), (0.1, 0.30), (0.2, 0.9), (0.3, 2.1), (0.4, 3.8), (0.5, 6.0)])
    c = cv.parse_text(text, "c.csv")
    assert c.count == 5
    assert c.pre_contact_force_n == pytest.approx(0.25)
    assert c.force_n[0] == pytest.approx(0.05)


def test_zero_force_points_at_zero_displacement_are_dropped():
    text = _csv([(0, 0), (0.1, 0.4), (0.2, 0.9), (0.3, 2.1), (0.4, 3.8), (0.5, 6.0)])
    c = cv.parse_text(text, "c.csv")
    assert c.pre_contact_force_n == 0.0
    assert c.count == 5
