"""Tests for demand elasticity and bond yield-price sensitivity."""

from datetime import date
from decimal import Decimal

import pytest

from src.elasticity import (
    DemandObservation,
    estimate_demand_elasticity,
    point_demand_elasticity,
    revenue_maximizing_price_direction,
    yield_price_elasticity,
    yield_shock_table,
)
from src.exceptions import ValidationError
from src.models import BondTerms, CouponFrequency, DayCountConvention


def test_exact_constant_elasticity_fit():
    # Q = 10000 * P^-1.5; log-log OLS should recover e=1.5.
    observations = [
        DemandObservation(price, 10000 * price ** -1.5)
        for price in (10, 15, 20, 30, 40, 60)
    ]
    result = estimate_demand_elasticity(observations)
    assert result.elasticity == pytest.approx(1.5, abs=1e-12)
    assert result.standard_error == pytest.approx(0.0, abs=1e-12)
    assert result.r_squared == pytest.approx(1.0)
    assert result.classification == "elastic"
    assert result.confidence_interval_95[0] == pytest.approx(1.5)
    assert result.confidence_interval_95[1] == pytest.approx(1.5)


def test_point_elasticity_is_negative_magnitude():
    result = estimate_demand_elasticity(
        [(10, 100), (20, 50), (40, 25), (80, 12.5)]
    )
    assert point_demand_elasticity(result, 25) == pytest.approx(-1.0)


def test_revenue_direction_for_inelastic_demand():
    result = estimate_demand_elasticity(
        [(10, 100), (20, 75), (30, 60), (40, 50)]
    )
    assert result.classification == "inelastic"
    assert revenue_maximizing_price_direction(result) == "increase"


def test_revenue_direction_for_elastic_demand():
    result = estimate_demand_elasticity(
        [(10, 1000), (20, 250), (40, 62.5), (80, 15.625)]
    )
    assert result.classification == "elastic"
    assert revenue_maximizing_price_direction(result) == "decrease"


def test_insufficient_demand_data_rejected():
    with pytest.raises(ValidationError):
        estimate_demand_elasticity([(10, 100), (20, 50)])


def test_invalid_demand_observation_rejected():
    with pytest.raises(ValidationError):
        DemandObservation(0, 100)


@pytest.fixture
def bond():
    return BondTerms(
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.05"),
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2029, 1, 1),
        day_count=DayCountConvention.THIRTY_360_US,
    )


def test_yield_price_elasticity_is_negative_for_positive_yield(bond):
    elasticity = yield_price_elasticity(bond, date(2024, 7, 1), 0.05)
    assert elasticity < 0


def test_yield_shock_table_contains_requested_scenarios(bond):
    rows = yield_shock_table(bond, date(2024, 7, 1), 0.05)
    assert tuple(row.shock_basis_points for row in rows) == (
        -100, -50, -10, -1, 1, 10, 50, 100
    )
    assert rows[0].price_change > 0
    assert rows[-1].price_change < 0


def test_yield_shock_table_is_deterministic(bond):
    first = yield_shock_table(bond, date(2024, 7, 1), 0.05)
    second = yield_shock_table(bond, date(2024, 7, 1), 0.05)
    assert first == second
