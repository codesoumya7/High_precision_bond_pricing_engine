"""Dependency-free smoke checks for core financial invariants."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from src.models import BondTerms, CouponFrequency, DayCountConvention
from src.daycount import year_fraction
from src.pricing import dirty_price_from_yield, yield_from_price


@pytest.mark.parametrize("convention", [
    DayCountConvention.ACT_360,
    DayCountConvention.ACT_365_FIXED,
    DayCountConvention.ACT_ACT_ISDA,
])
@pytest.mark.parametrize("offset", [0, 120, 700, 1500])
def test_actual_day_count_additivity_smoke(convention, offset):
    a = date(2018, 1, 1) + timedelta(days=offset)
    b = a + timedelta(days=37)
    c = b + timedelta(days=211)
    assert year_fraction(a, c, convention) == pytest.approx(
        year_fraction(a, b, convention) + year_fraction(b, c, convention),
        abs=1e-12,
    )


@pytest.mark.parametrize("yield_rate", [0.001, 0.025, 0.05, 0.0875, 0.15])
def test_price_yield_round_trip_smoke(yield_rate):
    bond = BondTerms(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count=DayCountConvention.ACT_ACT_ISDA,
    )
    settlement = date(2024, 7, 1)
    price = dirty_price_from_yield(bond, settlement, yield_rate)
    recovered = yield_from_price(bond, settlement, price)
    assert recovered == pytest.approx(yield_rate, abs=2e-9)
