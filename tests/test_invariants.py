"""Property-based tests for financial invariants and numerical parity."""

from datetime import date, timedelta
from decimal import Decimal

import pytest
hypothesis = pytest.importorskip("hypothesis")
given = hypothesis.given
settings = hypothesis.settings
st = hypothesis.strategies

from src.batch import BatchBondInput, price_bonds_scalar, price_bonds_vectorized
from src.daycount import day_count, year_fraction
from src.exceptions import ValidationError
from src.models import (
    BondTerms,
    CouponFrequency,
    DayCountConvention,
)
from src.pricing import dirty_price_from_yield, yield_from_price


def make_bond(
    coupon_rate: float = 0.05,
    maturity_years: int = 5,
    convention: DayCountConvention = DayCountConvention.ACT_ACT_ISDA,
) -> BondTerms:
    return BondTerms(
        face_value=Decimal("1000"),
        coupon_rate=Decimal(str(coupon_rate)),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2024 + maturity_years, 1, 1),
        day_count=convention,
    )


@given(
    start_offset=st.integers(min_value=0, max_value=3000),
    first_days=st.integers(min_value=1, max_value=300),
    second_days=st.integers(min_value=1, max_value=300),
)
@settings(max_examples=80)
def test_actual_day_count_is_additive(start_offset, first_days, second_days):
    start = date(2010, 1, 1) + timedelta(days=start_offset)
    middle = start + timedelta(days=first_days)
    end = middle + timedelta(days=second_days)
    for convention in (
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365_FIXED,
        DayCountConvention.ACT_ACT_ISDA,
    ):
        whole = year_fraction(start, end, convention)
        pieces = year_fraction(start, middle, convention) + year_fraction(
            middle, end, convention
        )
        assert whole == pytest.approx(pieces, abs=1e-12)


@given(
    start_offset=st.integers(min_value=0, max_value=3000),
    days=st.integers(min_value=0, max_value=1500),
)
@settings(max_examples=80)
def test_actual_day_count_is_antisymmetric(start_offset, days):
    start = date(2010, 1, 1) + timedelta(days=start_offset)
    end = start + timedelta(days=days)
    for convention in DayCountConvention:
        forward = day_count(start, end, convention)
        backward = day_count(end, start, convention)
        assert backward == -forward


@given(
    yield_low=st.floats(min_value=-0.01, max_value=0.08, allow_nan=False, allow_infinity=False),
    spread=st.floats(min_value=0.0001, max_value=0.08, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60)
def test_bond_price_is_monotonically_decreasing_in_yield(yield_low, spread):
    bond = make_bond()
    settlement = date(2024, 7, 1)
    low = dirty_price_from_yield(bond, settlement, yield_low)
    high = dirty_price_from_yield(bond, settlement, yield_low + spread)
    assert low > high > 0


@given(y=st.floats(min_value=0.001, max_value=0.15, allow_nan=False, allow_infinity=False))
@settings(max_examples=50)
def test_yield_price_round_trip_property(y):
    bond = make_bond()
    settlement = date(2024, 7, 1)
    price = dirty_price_from_yield(bond, settlement, y)
    recovered = yield_from_price(bond, settlement, price)
    assert recovered == pytest.approx(y, abs=2e-9)


@given(
    y1=st.floats(min_value=0.001, max_value=0.12, allow_nan=False, allow_infinity=False),
    y2=st.floats(min_value=0.001, max_value=0.12, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60)
def test_batch_vectorized_matches_decimal_reference(y1, y2):
    settlement = date(2024, 7, 1)
    requests = (
        BatchBondInput(make_bond(0.03, 3), settlement, y1),
        BatchBondInput(make_bond(0.07, 7), settlement, y2),
        BatchBondInput(make_bond(0.05, 5), settlement, (y1 + y2) / 2),
    )
    scalar = price_bonds_scalar(requests)
    vector = price_bonds_vectorized(requests)
    for expected, actual in zip(scalar, vector):
        assert float(expected) == pytest.approx(float(actual), rel=1e-9, abs=1e-9)


@given(
    face=st.decimals(min_value="1", max_value="1000000", places=2, allow_nan=False, allow_infinity=False),
    coupon=st.decimals(min_value="0", max_value="0.25", places=5, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=60)
def test_bond_model_preserves_validated_decimal_inputs(face, coupon):
    bond = BondTerms(
        face_value=face,
        coupon_rate=coupon,
        coupon_frequency=CouponFrequency.ANNUAL,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
    )
    assert isinstance(bond.face_value, Decimal)
    assert isinstance(bond.coupon_rate, Decimal)
    assert bond.face_value > 0
    assert bond.coupon_rate >= 0


@given(
    invalid_face=st.decimals(max_value="0", places=2, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30)
def test_non_positive_face_value_is_rejected(invalid_face):
    with pytest.raises(ValidationError):
        BondTerms(
            face_value=invalid_face,
            coupon_rate=Decimal("0.05"),
            coupon_frequency=CouponFrequency.ANNUAL,
            issue_date=date(2024, 1, 1),
            maturity_date=date(2029, 1, 1),
        )
