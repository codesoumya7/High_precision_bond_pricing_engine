"""Vectorized batch bond pricing with a Decimal scalar reference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.calendar import BusinessCalendar
from src.cashflows import build_cashflows
from src.exceptions import PricingError, ValidationError
from src.models import BondTerms
from src.pricing import _compounding_frequency, _period_exponents


@dataclass(frozen=True, slots=True)
class BatchBondInput:
    """One bond valuation request for the batch pricing engine."""

    terms: BondTerms
    settlement_date: date
    yield_rate: float

    def __post_init__(self) -> None:
        if not isinstance(self.terms, BondTerms):
            raise ValidationError("terms must be a BondTerms instance")
        if not isinstance(self.settlement_date, date):
            raise ValidationError("settlement_date must be a datetime.date")
        if not math.isfinite(self.yield_rate):
            raise ValidationError("yield_rate must be finite")


@dataclass(frozen=True, slots=True)
class CashFlowMatrices:
    """Padded cash-flow arrays; ``mask`` marks valid entries."""

    amounts: NDArray[np.float64]
    exponents: NDArray[np.float64]
    mask: NDArray[np.bool_]


def build_cashflow_matrices(
    requests: Sequence[BatchBondInput],
    business_calendar: BusinessCalendar | None = None,
) -> CashFlowMatrices:
    """Build padded NumPy matrices from contractual cash-flow schedules."""
    rows = tuple(requests)
    if not rows:
        empty = np.zeros((0, 0), dtype=np.float64)
        return CashFlowMatrices(empty, empty.copy(), np.zeros((0, 0), dtype=np.bool_))

    schedules: list[tuple[tuple[float, ...], tuple[float, ...]]] = []
    max_flows = 0
    for request in rows:
        frequency = _compounding_frequency(request.terms)
        if 1.0 + request.yield_rate / frequency <= 0:
            raise PricingError(
                f"yield_rate must be greater than {-frequency} for periodic compounding"
            )
        flows = build_cashflows(request.terms, request.settlement_date, business_calendar)
        if not flows:
            raise PricingError("no future cash flows remain after settlement")
        exponents = _period_exponents(
            request.terms, request.settlement_date, flows, business_calendar
        )
        amounts = tuple(float(flow.total) for flow in flows)
        if not all(math.isfinite(value) for value in amounts):
            raise PricingError("cash-flow schedule contains a non-finite amount")
        schedules.append((amounts, exponents))
        max_flows = max(max_flows, len(flows))

    amount_matrix = np.zeros((len(rows), max_flows), dtype=np.float64)
    exponent_matrix = np.zeros_like(amount_matrix)
    mask = np.zeros((len(rows), max_flows), dtype=np.bool_)
    for row_index, (amounts, exponents) in enumerate(schedules):
        width = len(amounts)
        amount_matrix[row_index, :width] = amounts
        exponent_matrix[row_index, :width] = exponents
        mask[row_index, :width] = True

    return CashFlowMatrices(amount_matrix, exponent_matrix, mask)


def price_bonds_vectorized(
    requests: Sequence[BatchBondInput],
    business_calendar: BusinessCalendar | None = None,
) -> NDArray[np.float64]:
    """Return dirty prices as a float64 NumPy array, one value per request."""
    rows = tuple(requests)
    if not rows:
        return np.zeros(0, dtype=np.float64)

    matrices = build_cashflow_matrices(rows, business_calendar)
    frequencies = np.asarray(
        [_compounding_frequency(request.terms) for request in rows],
        dtype=np.float64,
    )
    yields = np.asarray([request.yield_rate for request in rows], dtype=np.float64)
    bases = 1.0 + yields / frequencies
    discounted = np.zeros_like(matrices.amounts)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        discounted[matrices.mask] = (
            matrices.amounts[matrices.mask]
            / np.power(
                np.broadcast_to(bases[:, None], matrices.amounts.shape)[matrices.mask],
                matrices.exponents[matrices.mask],
            )
        )
    prices = np.sum(discounted, axis=1, dtype=np.float64)
    if not np.all(np.isfinite(prices)):
        raise PricingError("batch pricing produced a non-finite price")
    return prices


def price_bonds_scalar(
    requests: Sequence[BatchBondInput],
    business_calendar: BusinessCalendar | None = None,
    *,
    rounding: bool = False,
) -> tuple[Decimal, ...]:
    """Decimal reference implementation.

    By default returns full-precision Decimal values for parity testing.
    Set ``rounding=True`` to apply monetary ROUND_HALF_EVEN rounding to cents.
    """
    results: list[Decimal] = []
    for request in requests:
        frequency = _compounding_frequency(request.terms)
        base = Decimal("1") + Decimal(str(request.yield_rate)) / Decimal(frequency)
        if base <= 0:
            raise PricingError(
                f"yield_rate must be greater than {-frequency} for periodic compounding"
            )
        flows = build_cashflows(
            request.terms, request.settlement_date, business_calendar
        )
        if not flows:
            raise PricingError("no future cash flows remain after settlement")
        exponents = _period_exponents(
            request.terms, request.settlement_date, flows, business_calendar
        )
        value = Decimal("0")
        for flow, exponent in zip(flows, exponents):
            value += flow.total / (base ** Decimal(str(exponent)))
        if not value.is_finite():
            raise PricingError("scalar pricing produced a non-finite price")
        if rounding:
            value = value.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        results.append(value)
    return tuple(results)
