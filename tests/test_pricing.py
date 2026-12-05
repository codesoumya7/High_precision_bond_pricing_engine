"""Unit tests for bond pricing and yield solving."""

from datetime import date
from decimal import Decimal

import pytest

from src.exceptions import PricingError, ValidationError
from src.models import BondTerms, CouponFrequency, DayCountConvention
from src.pricing import (
    current_yield,
    dirty_price_from_yield,
    price_from_yield,
    yield_from_price,
)


@pytest.fixture
def semiannual_bond():
    return BondTerms(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2028, 1, 1),
        day_count=DayCountConvention.THIRTY_360_US,
    )


def test_par_bond_on_coupon_date(semiannual_bond):
    result = price_from_yield(semiannual_bond, date(2024, 7, 1), 0.05)
    assert float(result.clean_price) == pytest.approx(1000.0, abs=1e-8)
    assert result.accrued_interest == Decimal("0")


def test_price_decreases_as_yield_increases(semiannual_bond):
    settlement = date(2024, 7, 1)
    low = dirty_price_from_yield(semiannual_bond, settlement, 0.03)
    high = dirty_price_from_yield(semiannual_bond, settlement, 0.07)
    assert low > high


def test_yield_price_round_trip(semiannual_bond):
    settlement = date(2024, 7, 1)
    expected_yield = 0.0675
    price = dirty_price_from_yield(semiannual_bond, settlement, expected_yield)
    actual = yield_from_price(semiannual_bond, settlement, price)
    assert actual == pytest.approx(expected_yield, abs=1e-10)


def test_current_yield(semiannual_bond):
    assert current_yield(semiannual_bond, 1000.0) == pytest.approx(0.05)


def test_invalid_yield_domain_raises(semiannual_bond):
    with pytest.raises(PricingError):
        dirty_price_from_yield(semiannual_bond, date(2024, 7, 1), -2.0)


def test_invalid_market_price_raises(semiannual_bond):
    with pytest.raises(ValidationError):
        yield_from_price(semiannual_bond, date(2024, 7, 1), 0)
