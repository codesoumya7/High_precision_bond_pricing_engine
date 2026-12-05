"""Tests for zero-curve interpolation and spread calculations."""

from datetime import date

import pytest

from src.curve import CurvePoint, YieldCurve, build_curve, g_spread, z_spread
from src.exceptions import CurveError, SolverError


@pytest.fixture
def curve():
    return build_curve(
        [1.0, 2.0, 5.0],
        [0.03, 0.035, 0.04],
        date(2026, 1, 1),
    )


def test_linear_zero_interpolation(curve):
    assert curve.zero_rate(1.5) == pytest.approx(0.0325)


def test_discount_factor_at_zero(curve):
    assert curve.discount_factor(0.0) == 1.0


def test_discount_factor_is_positive_and_decreasing_for_positive_rates(curve):
    assert 0 < curve.discount_factor(5.0) < curve.discount_factor(1.0) < 1


def test_log_linear_discount_factor_interpolation():
    curve = build_curve(
        [1.0, 3.0], [0.02, 0.04], date(2026, 1, 1), "log_linear_df"
    )
    expected = (0.02 * 1 + 0.04 * 3) / (2 * 2)
    assert curve.zero_rate(2.0) == pytest.approx(expected)


def test_unsorted_curve_rejected():
    with pytest.raises(CurveError):
        YieldCurve(
            (CurvePoint(2.0, 0.03), CurvePoint(1.0, 0.02)),
            date(2026, 1, 1),
        )


def test_duplicate_tenor_rejected():
    with pytest.raises(CurveError):
        YieldCurve(
            (CurvePoint(1.0, 0.02), CurvePoint(1.0, 0.03)),
            date(2026, 1, 1),
        )


def test_g_spread():
    assert g_spread(0.052, 0.041) == pytest.approx(0.011)


def test_z_spread_round_trip(curve):
    flows = [(1.0, 50.0), (2.0, 50.0), (3.0, 1050.0)]
    spread = 0.0125
    market = sum(
        amount * curve.discount_factor(t) * __import__("math").exp(-spread * t)
        for t, amount in flows
    )
    assert z_spread(flows, market, curve) == pytest.approx(spread, abs=1e-10)


def test_z_spread_unbracketable_price_raises(curve):
    with pytest.raises(SolverError):
        z_spread([(1.0, 0.0)], 100.0, curve)
