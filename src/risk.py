"""Analytical fixed-income risk measures under periodic yield compounding."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from src.calendar import BusinessCalendar
from src.cashflows import build_cashflows
from src.exceptions import PricingError, ValidationError
from src.models import BondTerms
from src.pricing import _compounding_frequency, _period_exponents, dirty_price_from_yield


@dataclass(frozen=True, slots=True)
class RiskMeasures:
    """Bond risk statistics, calculated from dirty price and future cash flows."""

    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    pvbp: float


def calculate_risk(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    business_calendar: BusinessCalendar | None = None,
) -> RiskMeasures:
    """Calculate duration, convexity, and one-basis-point price sensitivity.

    Macaulay duration = sum(t_i * PV(CF_i)) / dirty_price, where t_i is in
    years. Modified duration = Macaulay / (1 + y/f). Convexity is the
    second derivative of price with respect to annual yield, divided by price.
    DV01/PVBP is the absolute first-order price change for a 1 bp yield move.
    """
    if not math.isfinite(yield_rate):
        raise ValidationError("yield_rate must be finite")
    frequency = _compounding_frequency(terms)
    base = 1.0 + yield_rate / frequency
    if base <= 0:
        raise PricingError("yield is outside the valid periodic-compounding domain")

    flows = build_cashflows(terms, settlement_date, business_calendar)
    if not flows:
        raise PricingError("no future cash flows remain after settlement")
    exponents = _period_exponents(
        terms, settlement_date, flows, business_calendar
    )
    dirty = float(
        dirty_price_from_yield(
            terms, settlement_date, yield_rate, business_calendar
        )
    )
    if dirty <= 0:
        raise PricingError("risk measures require a positive dirty price")

    pv_values = [
        float(flow.total) / (base ** exponent)
        for flow, exponent in zip(flows, exponents)
    ]
    macaulay = math.fsum(
        (exponent / frequency) * pv
        for exponent, pv in zip(exponents, pv_values)
    ) / dirty
    modified = macaulay / base
    convexity_numerator = math.fsum(
        (
            exponent * (exponent + 1.0)
            / (frequency * frequency)
        )
        * float(flow.total)
        / (base ** (exponent + 2.0))
        for flow, exponent in zip(flows, exponents)
    )
    convexity = convexity_numerator / dirty
    dv01 = dirty * modified * 1e-4
    return RiskMeasures(
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=abs(dv01),
        pvbp=abs(dv01),
    )


def finite_difference_duration(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    bump: float = 1e-4,
    business_calendar: BusinessCalendar | None = None,
) -> float:
    """Estimate modified duration using a central finite-difference bump."""
    if bump <= 0:
        raise ValidationError("bump must be positive")
    up = float(dirty_price_from_yield(
        terms, settlement_date, yield_rate + bump, business_calendar
    ))
    down = float(dirty_price_from_yield(
        terms, settlement_date, yield_rate - bump, business_calendar
    ))
    base = float(dirty_price_from_yield(
        terms, settlement_date, yield_rate, business_calendar
    ))
    return (down - up) / (2.0 * bump * base)


def finite_difference_convexity(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    bump: float = 1e-4,
    business_calendar: BusinessCalendar | None = None,
) -> float:
    """Estimate convexity using a central second finite difference."""
    if bump <= 0:
        raise ValidationError("bump must be positive")
    up = float(dirty_price_from_yield(
        terms, settlement_date, yield_rate + bump, business_calendar
    ))
    down = float(dirty_price_from_yield(
        terms, settlement_date, yield_rate - bump, business_calendar
    ))
    base = float(dirty_price_from_yield(
        terms, settlement_date, yield_rate, business_calendar
    ))
    return (up + down - 2.0 * base) / (bump * bump * base)
