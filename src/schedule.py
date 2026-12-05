"""Coupon schedule generation with backward date rolling and stub support."""

from __future__ import annotations

import calendar as month_calendar
from dataclasses import dataclass
from datetime import date
from typing import Iterable

from src.calendar import BusinessCalendar
from src.exceptions import DateConventionError, ValidationError
from src.models import BondTerms, BusinessDayConvention, CouponFrequency


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    """An accrual period and its adjusted payment date."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    is_stub: bool = False

    def __post_init__(self) -> None:
        if self.accrual_end <= self.accrual_start:
            raise ValidationError("coupon period end must follow its start")
        # A Preceding business-day convention can legitimately move the
        # payment date before the unadjusted accrual end. Accrual boundaries
        # remain contractual; payment dates are independently adjusted.


def _add_months(value: date, months: int, end_of_month: bool) -> date:
    """Add calendar months, optionally preserving an end-of-month schedule."""
    absolute_month = value.year * 12 + (value.month - 1) + months
    year, month_zero = divmod(absolute_month, 12)
    month = month_zero + 1
    last_day = month_calendar.monthrange(year, month)[1]
    if end_of_month and value.day == month_calendar.monthrange(
        value.year, value.month
    )[1]:
        day = last_day
    else:
        day = min(value.day, last_day)
    return date(year, month, day)


def _is_month_end(value: date) -> bool:
    """Return True if value is the final day of its month."""
    return value.day == month_calendar.monthrange(value.year, value.month)[1]


def generate_schedule(
    terms: BondTerms,
    business_calendar: BusinessCalendar | None = None,
    *,
    long_first_stub: bool = False,
    long_last_stub: bool = False,
) -> tuple[CouponPeriod, ...]:
    """Generate coupon periods backward from maturity.

    Regular dates are rolled backward by 12/frequency months. An explicit
    first_coupon_date creates a first stub when it is not on the regular
    backward schedule. Long-first-stub merges that initial stub with the
    following regular period; long-last-stub merges the final short period
    into its predecessor. Accrual dates remain unadjusted; only payment dates
    receive the selected business-day adjustment.
    """
    if terms.coupon_frequency is CouponFrequency.ZERO:
        return ()
    months = terms.coupon_frequency.months_per_period
    if months <= 0:
        raise ValidationError("coupon frequency must have a positive period")

    cal = business_calendar or BusinessCalendar()
    maturity = terms.maturity_date
    anchor = terms.first_coupon_date or maturity
    dates = [maturity]
    cursor = maturity

    # Build regular dates backward from maturity. The explicit first coupon
    # date is used as a hard boundary for the first period.
    while True:
        candidate = _add_months(cursor, -months, terms.end_of_month)
        if candidate <= terms.issue_date:
            break
        if terms.first_coupon_date and candidate < terms.first_coupon_date:
            break
        dates.append(candidate)
        cursor = candidate

    dates.sort()
    if terms.first_coupon_date:
        if terms.first_coupon_date not in dates:
            dates.insert(0, terms.first_coupon_date)
        elif terms.first_coupon_date < dates[0]:
            dates.insert(0, terms.first_coupon_date)

    # Ensure the first date is after issue and the final date is maturity.
    dates = [d for d in dates if terms.issue_date < d <= maturity]
    if not dates or dates[-1] != maturity:
        dates.append(maturity)

    # Deduplicate while preserving chronological order.
    dates = list(dict.fromkeys(dates))

    boundaries = [terms.issue_date] + dates
    periods: list[CouponPeriod] = []
    for start, end in zip(boundaries, boundaries[1:]):
        payment = cal.adjust(end, terms.business_day_convention)
        expected_end = _add_months(start, months, terms.end_of_month)
        is_stub = (end != expected_end) and not (
            terms.end_of_month and _is_month_end(start) and _is_month_end(end)
        )
        periods.append(CouponPeriod(start, end, payment, is_stub))

    if long_first_stub and len(periods) >= 2 and periods[0].is_stub:
        first, second = periods[0], periods[1]
        periods[:2] = [
            CouponPeriod(
                first.accrual_start,
                second.accrual_end,
                second.payment_date,
                True,
            )
        ]
    if long_last_stub and len(periods) >= 2 and periods[-1].is_stub:
        previous, last = periods[-2], periods[-1]
        periods[-2:] = [
            CouponPeriod(
                previous.accrual_start,
                last.accrual_end,
                last.payment_date,
                True,
            )
        ]

    if any(periods[i].accrual_end > periods[i + 1].accrual_start
           for i in range(len(periods) - 1)):
        raise DateConventionError("generated coupon periods overlap")
    return tuple(periods)


def coupon_dates(
    terms: BondTerms,
    business_calendar: BusinessCalendar | None = None,
) -> tuple[date, ...]:
    """Return adjusted coupon payment dates for a bond."""
    return tuple(
        period.payment_date
        for period in generate_schedule(terms, business_calendar)
    )
