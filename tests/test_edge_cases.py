"""Regression tests for boundary dates, market data and batch edge cases."""

from datetime import date
import math
from decimal import Decimal

import pytest

from src.batch import BatchBondInput, price_bonds_scalar, price_bonds_vectorized
from src.calendar import BusinessCalendar
from src.cashflows import accrued_interest, build_cashflows
from src.curve import build_curve
from src.exceptions import CurveError, PricingError, ValidationError
from src.market_data import load_curve_csv
from src.models import (
    AmortizationPayment, BondTerms, BondType, BusinessDayConvention,
    CouponFrequency, DayCountConvention,
)
from src.pricing import dirty_price_from_yield, yield_from_price


def make_bond(**overrides):
    values = dict(
        face_value=1000, coupon_rate=0.05,
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2020, 1, 31), maturity_date=date(2030, 1, 31),
        day_count=DayCountConvention.ACT_ACT_ISDA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        end_of_month=True,
    )
    values.update(overrides)
    return BondTerms(**values)


def test_settlement_on_coupon_date_has_zero_accrued():
    terms = make_bond()
    assert accrued_interest(terms, date(2025, 7, 31)) == Decimal("0")


def test_settlement_after_maturity_is_rejected():
    terms = make_bond()
    with pytest.raises(ValidationError):
        build_cashflows(terms, date(2030, 2, 1))


def test_zero_yield_price_is_sum_of_future_cashflows():
    from src.cashflows import undiscounted_total
    terms = make_bond()
    flows = build_cashflows(terms, date(2025, 1, 31))
    actual = dirty_price_from_yield(terms, date(2025, 1, 31), 0)
    expected = undiscounted_total(flows)
    assert math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)


def test_negative_yield_in_valid_domain_is_supported():
    terms = make_bond()
    assert dirty_price_from_yield(terms, date(2025, 1, 31), -0.01) > 1000


def test_high_yield_produces_lower_positive_price():
    terms = make_bond()
    price = dirty_price_from_yield(terms, date(2025, 1, 31), 1.0)
    assert price > 0
    assert price < 1000


def test_leap_day_dates_and_end_of_month_terms_are_valid():
    terms = make_bond(
        issue_date=date(2020, 2, 29), maturity_date=date(2024, 2, 29),
        first_coupon_date=date(2020, 8, 31),
    )
    assert terms.maturity_date == date(2024, 2, 29)


def test_holiday_adjustment_uses_injected_calendar():
    holiday = date(2026, 1, 26)
    calendar = BusinessCalendar(frozenset({holiday}))
    adjusted = calendar.adjust(holiday, BusinessDayConvention.FOLLOWING)
    assert adjusted == date(2026, 1, 27)


def test_empty_and_single_bond_batch():
    assert len(price_bonds_vectorized([])) == 0
    request = BatchBondInput(make_bond(), date(2025, 1, 31), 0.04)
    scalar = price_bonds_scalar([request])
    vector = price_bonds_vectorized([request])
    assert len(scalar) == len(vector) == 1
    assert abs(float(scalar[0]) - float(vector[0])) <= 1e-9


def test_failed_yield_bracket_raises_clear_error():
    terms = make_bond()
    with pytest.raises(PricingError):
        yield_from_price(terms, date(2025, 1, 31), 1e100)


def test_curve_loader_rejects_stale_data(tmp_path):
    file_path = tmp_path / "stale.csv"
    file_path.write_text(
        "tenor,rate,as_of_date\\n1,0.03,2025-01-01\\n", encoding="utf-8"
    )
    with pytest.raises(CurveError):
        load_curve_csv(file_path, date(2026, 1, 2), max_age_days=7)


def test_curve_interpolation_returns_positive_discount_factor():
    curve = build_curve([1, 5, 10], [0.03, 0.035, 0.04], date(2026, 1, 2))
    assert 0 < curve.discount_factor(3.0) < 1



def test_amortization_principal_can_fall_between_coupon_dates():
    terms = make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_rate=0.06,
        amortization_schedule=(
            AmortizationPayment(date(2024, 10, 1), Decimal("250")),
            AmortizationPayment(date(2026, 1, 1), Decimal("750")),
        ),
        bond_type=BondType.AMORTIZING,
    )
    flows = build_cashflows(terms, date(2024, 1, 1))
    principal_flows = {
        flow.payment_date: flow.principal for flow in flows if flow.principal
    }
    assert principal_flows[date(2024, 10, 1)] == Decimal("250")
    assert principal_flows[date(2026, 1, 1)] == Decimal("750")
    assert sum(principal_flows.values(), Decimal("0")) == Decimal("1000")


def test_amortization_reduces_accrued_interest_after_repayment():
    terms = make_bond(
        issue_date=date(2024, 1, 1),
        maturity_date=date(2026, 1, 1),
        coupon_rate=0.06,
        amortization_schedule=(
            AmortizationPayment(date(2024, 10, 1), Decimal("250")),
            AmortizationPayment(date(2026, 1, 1), Decimal("750")),
        ),
        bond_type=BondType.AMORTIZING,
    )
    accrued = accrued_interest(terms, date(2025, 4, 1))
    expected = Decimal("750") * Decimal("0.06") * Decimal(str(90 / 365))
    assert accrued == expected
