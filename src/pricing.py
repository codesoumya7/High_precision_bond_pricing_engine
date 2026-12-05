"""Bond valuation, yield solving, and discount-curve pricing.

The yield-based valuation uses nominal annual yield compounded at the bond's
coupon frequency. For off-cycle settlement, the first discount exponent is
the remaining fraction of the current coupon period (street/ISMA-style
fractional-period discounting). Accrued interest is calculated separately
from the contractual accrual period.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN
from typing import Callable, Iterable, Protocol

from src.calendar import BusinessCalendar
from src.cashflows import CashFlow, accrued_interest, build_cashflows
from src.exceptions import PricingError, SolverError, ValidationError
from src.models import BondTerms, CouponFrequency
from src.schedule import CouponPeriod, generate_schedule

logger = logging.getLogger(__name__)


class DiscountCurve(Protocol):
    """Minimal interface required by curve-based bond pricing."""

    def discount_factor(self, time_years: float) -> float:
        """Return the discount factor for a non-negative time in years."""


@dataclass(frozen=True, slots=True)
class PriceResult:
    """Dirty/clean price and accrued interest, quoted per bond currency unit."""

    dirty_price: Decimal
    accrued_interest: Decimal
    clean_price: Decimal


def _compounding_frequency(terms: BondTerms) -> int:
    """Return periods per year, using annual compounding for zero coupons."""
    return terms.coupon_frequency.periods_per_year or 1


def _period_exponents(
    terms: BondTerms,
    settlement_date: date,
    cashflows: tuple[CashFlow, ...],
    business_calendar: BusinessCalendar | None,
) -> tuple[float, ...]:
    """Map each cash flow to an ISMA-style fractional coupon-period exponent."""
    periods = generate_schedule(terms, business_calendar)
    if not periods:
        total_years = [
            (flow.payment_date - settlement_date).days / 365.0
            for flow in cashflows
        ]
        return tuple(total_years)

    # Find the contractual accrual period containing settlement. A settlement
    # exactly on a coupon date belongs to the next period.
    current_index = None
    for index, period in enumerate(periods):
        if period.accrual_start <= settlement_date < period.accrual_end:
            current_index = index
            break
    if current_index is None:
        raise PricingError("settlement date is not covered by the coupon schedule")

    current = periods[current_index]
    full_fraction = current.accrual_end - current.accrual_start
    elapsed_fraction = settlement_date - current.accrual_start
    remaining_ratio = (full_fraction - elapsed_fraction).days / full_fraction.days

    # For non-Act conventions, use the same convention fraction as the
    # cash-flow schedule rather than calendar-day ratios.
    from src.daycount import year_fraction

    total_period_fraction = year_fraction(
        current.accrual_start, current.accrual_end, terms.day_count
    )
    remaining_year_fraction = year_fraction(
        settlement_date, current.accrual_end, terms.day_count
    )
    if total_period_fraction > 0:
        remaining_ratio = remaining_year_fraction / total_period_fraction

    payment_to_period = {p.payment_date: i for i, p in enumerate(periods)}
    exponents: list[float] = []
    for flow in cashflows:
        period_index = payment_to_period.get(flow.payment_date)
        if period_index is None:
            # A shifted payment date may not match if a custom calendar was
            # omitted; match against the contractual period by maturity order.
            candidates = [
                i for i, p in enumerate(periods)
                if p.payment_date >= flow.payment_date
            ]
            if not candidates:
                raise PricingError("cash flow cannot be mapped to a coupon period")
            period_index = candidates[0]
        exponent = (period_index - current_index) + remaining_ratio
        if exponent <= 0:
            raise PricingError("future cash flow has a non-positive discount exponent")
        exponents.append(exponent)
    return tuple(exponents)


def dirty_price_from_yield(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    business_calendar: BusinessCalendar | None = None,
    *,
    rounding: bool = False,
) -> Decimal:
    """Calculate dirty price as sum(CF_i / (1 + y/f) ** t_i).

    Here f is coupon frequency (annual for zero-coupon bonds) and t_i is the
    fractional number of coupon periods from settlement to cash-flow date.
    The optional monetary rounding uses ROUND_HALF_EVEN to two decimals.
    """
    if not math.isfinite(yield_rate):
        raise ValidationError("yield_rate must be finite")
    frequency = _compounding_frequency(terms)
    if 1.0 + yield_rate / frequency <= 0:
        raise PricingError(
            f"yield_rate must be greater than {-frequency} for periodic compounding"
        )

    flows = build_cashflows(terms, settlement_date, business_calendar)
    if not flows:
        raise PricingError("no future cash flows remain after settlement")
    exponents = _period_exponents(
        terms, settlement_date, flows, business_calendar
    )
    base = 1.0 + yield_rate / frequency
    value = math.fsum(
        float(flow.total) / (base ** exponent)
        for flow, exponent in zip(flows, exponents)
    )
    if not math.isfinite(value):
        raise PricingError("price calculation produced a non-finite result")
    result = Decimal(str(value))
    return result.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN) if rounding else result


def price_from_yield(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    business_calendar: BusinessCalendar | None = None,
    *,
    rounding: bool = False,
) -> PriceResult:
    """Return dirty, accrued, and clean prices for a bond and yield."""
    dirty = dirty_price_from_yield(
        terms, settlement_date, yield_rate, business_calendar, rounding=rounding
    )
    accrued = accrued_interest(terms, settlement_date, business_calendar)
    clean = dirty - accrued
    if rounding:
        accrued = accrued.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        clean = dirty - accrued
    return PriceResult(dirty, accrued, clean)


def _price_float(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    business_calendar: BusinessCalendar | None,
) -> float:
    return float(
        dirty_price_from_yield(
            terms, settlement_date, yield_rate, business_calendar
        )
    )


def yield_from_price(
    terms: BondTerms,
    settlement_date: date,
    market_dirty_price: Decimal | float | str,
    business_calendar: BusinessCalendar | None = None,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> float:
    """Solve yield to maturity from dirty market price.

    Newton's method is attempted first with a numerical derivative. If it
    leaves the valid domain, fails to converge, or encounters a poor slope,
    a monotonic bracketed bisection fallback is used. Raises SolverError when
    no valid root can be bracketed.
    """
    try:
        target = float(market_dirty_price)
    except (TypeError, ValueError) as exc:
        raise ValidationError("market_dirty_price must be numeric") from exc
    if not math.isfinite(target) or target <= 0:
        raise ValidationError("market_dirty_price must be finite and positive")
    if tolerance <= 0 or max_iterations <= 0:
        raise ValidationError("tolerance and max_iterations must be positive")

    frequency = _compounding_frequency(terms)
    lower_domain = -float(frequency) + 1e-10

    def objective(y: float) -> float:
        return _price_float(terms, settlement_date, y, business_calendar) - target

    # Obtain a robust positive-yield bracket, expanding as necessary.
    low = max(lower_domain, -0.95 * frequency)
    high = 0.10
    try:
        f_low = objective(low)
        f_high = objective(high)
        for _ in range(80):
            if f_low == 0:
                return low
            if f_high == 0:
                return high
            if f_low * f_high < 0:
                break
            high = high * 2.0 + 0.10
            f_high = objective(high)
        else:
            raise SolverError("could not bracket a yield for the supplied price")
    except PricingError as exc:
        raise SolverError(f"unable to evaluate yield bracket: {exc}") from exc

    # Newton iteration from a conservative initial guess.
    guess = min(max(0.05, low + 1e-8), high - 1e-8)
    for _ in range(min(max_iterations, 30)):
        value = objective(guess)
        if abs(value) <= tolerance * max(1.0, target):
            return guess
        bump = max(1e-6, abs(guess) * 1e-5)
        left = max(lower_domain + 1e-9, guess - bump)
        right = guess + bump
        derivative = (objective(right) - objective(left)) / (right - left)
        if not math.isfinite(derivative) or abs(derivative) < 1e-14:
            break
        candidate = guess - value / derivative
        if not low < candidate < high:
            break
        guess = candidate

    # Bisection is globally safe for positive cash flows and periodic yields.
    for _ in range(max_iterations):
        midpoint = (low + high) / 2.0
        f_mid = objective(midpoint)
        if abs(f_mid) <= tolerance * max(1.0, target):
            return midpoint
        if f_low * f_mid > 0:
            low, f_low = midpoint, f_mid
        else:
            high, f_high = midpoint, f_mid
        if high - low <= tolerance * max(1.0, abs(midpoint)):
            return (low + high) / 2.0
    raise SolverError("yield solver did not converge within max_iterations")


def current_yield(terms: BondTerms, clean_price: Decimal | float) -> float:
    """Calculate current yield = annual coupon amount / clean market price."""
    price = float(clean_price)
    if not math.isfinite(price) or price <= 0:
        raise ValidationError("clean_price must be finite and positive")
    annual_coupon = float(terms.face_value * terms.coupon_rate)
    return annual_coupon / price


def dirty_price_from_curve(
    terms: BondTerms,
    settlement_date: date,
    curve: DiscountCurve,
    business_calendar: BusinessCalendar | None = None,
) -> Decimal:
    """Price future cash flows using externally supplied zero-rate discount factors."""
    flows = build_cashflows(terms, settlement_date, business_calendar)
    if not flows:
        raise PricingError("no future cash flows remain after settlement")
    value = 0.0
    for flow in flows:
        time_years = (flow.payment_date - settlement_date).days / 365.0
        discount = curve.discount_factor(time_years)
        if not math.isfinite(discount) or discount <= 0:
            raise PricingError("curve returned an invalid discount factor")
        value += float(flow.total) * discount
    return Decimal(str(value))


def price_from_curve(
    terms: BondTerms,
    settlement_date: date,
    curve: DiscountCurve,
    business_calendar: BusinessCalendar | None = None,
) -> PriceResult:
    """Return clean and dirty prices using a discount curve."""
    dirty = dirty_price_from_curve(
        terms, settlement_date, curve, business_calendar
    )
    accrued = accrued_interest(terms, settlement_date, business_calendar)
    return PriceResult(dirty, accrued, dirty - accrued)
