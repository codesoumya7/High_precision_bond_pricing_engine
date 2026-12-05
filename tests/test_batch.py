"""Tests for padded NumPy batch pricing and Decimal parity."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from src.batch import (
    BatchBondInput,
    build_cashflow_matrices,
    price_bonds_scalar,
    price_bonds_vectorized,
)
from src.exceptions import PricingError
from src.models import (
    BondTerms,
    CouponFrequency,
    DayCountConvention,
)


SETTLEMENT = date(2026, 1, 15)


def _bond(
    maturity: date,
    coupon: str,
    frequency: CouponFrequency = CouponFrequency.SEMI_ANNUAL,
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ISDA,
) -> BondTerms:
    return BondTerms(
        face_value=Decimal("1000"),
        coupon_rate=Decimal(coupon),
        coupon_frequency=frequency,
        issue_date=date(2024, 1, 15),
        maturity_date=maturity,
        day_count=day_count,
    )


@pytest.fixture
def requests():
    return (
        BatchBondInput(_bond(date(2028, 1, 15), "0.05"), SETTLEMENT, 0.047),
        BatchBondInput(
            _bond(date(2027, 7, 15), "0.032", CouponFrequency.QUARTERLY,
                  DayCountConvention.ACT_360),
            SETTLEMENT, 0.051,
        ),
        BatchBondInput(
            _bond(date(2029, 1, 15), "0.06", CouponFrequency.ANNUAL,
                  DayCountConvention.ACT_365_FIXED),
            SETTLEMENT, 0.04,
        ),
        BatchBondInput(
            _bond(date(2028, 1, 15), "0", CouponFrequency.ZERO),
            SETTLEMENT, 0.035,
        ),
    )


def test_vectorized_matches_decimal_reference_to_one_e_minus_nine(requests):
    scalar = price_bonds_scalar(requests)
    vectorized = price_bonds_vectorized(requests)
    assert len(scalar) == len(vectorized)
    for expected, actual in zip(scalar, vectorized):
        assert float(expected) == pytest.approx(float(actual), rel=1e-9, abs=1e-9)


def test_padded_matrices_have_correct_shapes_and_masks(requests):
    matrices = build_cashflow_matrices(requests)
    assert matrices.amounts.shape == matrices.exponents.shape
    assert matrices.amounts.shape == matrices.mask.shape
    assert matrices.amounts.shape[0] == len(requests)
    assert matrices.mask.dtype == np.bool_
    assert np.all(matrices.amounts[~matrices.mask] == 0)


def test_empty_batch_returns_empty_results():
    assert price_bonds_scalar(()) == ()
    assert price_bonds_vectorized(()).shape == (0,)
    matrices = build_cashflow_matrices(())
    assert matrices.amounts.shape == (0, 0)


def test_single_bond_batch(requests):
    scalar = price_bonds_scalar(requests[:1])
    vectorized = price_bonds_vectorized(requests[:1])
    assert len(scalar) == 1
    assert float(scalar[0]) == pytest.approx(vectorized[0], rel=1e-9)


def test_invalid_yield_domain_is_rejected(requests):
    invalid = (BatchBondInput(requests[0].terms, SETTLEMENT, -2.0),)
    with pytest.raises(PricingError):
        price_bonds_vectorized(invalid)
    with pytest.raises(PricingError):
        price_bonds_scalar(invalid)


def test_non_finite_yield_is_rejected(requests):
    with pytest.raises(ValueError):
        BatchBondInput(requests[0].terms, SETTLEMENT, float("nan"))


def test_vectorized_results_are_deterministic(requests):
    first = price_bonds_vectorized(requests)
    second = price_bonds_vectorized(requests)
    np.testing.assert_array_equal(first, second)
