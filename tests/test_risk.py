"""Unit tests for analytical risk measures."""

from datetime import date
from decimal import Decimal

import pytest

from src.models import BondTerms, CouponFrequency, DayCountConvention
from src.risk import (
    calculate_risk,
    finite_difference_convexity,
    finite_difference_duration,
)


@pytest.fixture
def bond():
    return BondTerms(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.06"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2023, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count=DayCountConvention.THIRTY_360_US,
    )


def test_risk_measures_are_positive(bond):
    risk = calculate_risk(bond, date(2024, 1, 1), 0.055)
    assert risk.macaulay_duration > 0
    assert risk.modified_duration > 0
    assert risk.convexity > 0
    assert risk.dv01 > 0
    assert risk.pvbp == risk.dv01


def test_analytic_duration_matches_finite_difference(bond):
    settlement, y = date(2024, 1, 1), 0.055
    risk = calculate_risk(bond, settlement, y)
    numerical = finite_difference_duration(bond, settlement, y, bump=1e-5)
    assert risk.modified_duration == pytest.approx(numerical, rel=2e-6)


def test_analytic_convexity_matches_finite_difference(bond):
    settlement, y = date(2024, 1, 1), 0.055
    risk = calculate_risk(bond, settlement, y)
    numerical = finite_difference_convexity(bond, settlement, y, bump=1e-4)
    assert risk.convexity == pytest.approx(numerical, rel=2e-5)
