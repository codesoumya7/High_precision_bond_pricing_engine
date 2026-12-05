"""Financial day-count conventions used by the pricing engine."""

from __future__ import annotations

import calendar as month_calendar
from datetime import date

from src.exceptions import DateConventionError
from src.models import DayCountConvention


def _is_last_day_of_february(value: date) -> bool:
    """Return whether a date is the final calendar day of February."""
    return value.month == 2 and value.day == month_calendar.monthrange(
        value.year, value.month
    )[1]


def day_count(
    d1: date, d2: date, convention: DayCountConvention
) -> int:
    """Return the convention-adjusted day numerator from d1 to d2.

    For ACT conventions this is the actual calendar-day difference. For
    30/360 US and 30E/360 it is the conventional 30-day-month numerator.
    The sign is reversed when dates are supplied in reverse order.
    """
    if not isinstance(d1, date) or not isinstance(d2, date):
        raise DateConventionError("day-count inputs must be datetime.date values")
    if not isinstance(convention, DayCountConvention):
        raise DateConventionError("unsupported day-count convention")

    if d1 > d2:
        return -day_count(d2, d1, convention)

    if convention in (
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365_FIXED,
        DayCountConvention.ACT_ACT_ISDA,
    ):
        return (d2 - d1).days

    y1, m1, d1_day = d1.year, d1.month, d1.day
    y2, m2, d2_day = d2.year, d2.month, d2.day

    if convention is DayCountConvention.THIRTY_E_360:
        d1_day = min(d1_day, 30)
        d2_day = min(d2_day, 30)
    elif convention is DayCountConvention.THIRTY_360_US:
        if _is_last_day_of_february(d1):
            d1_day = 30
        if _is_last_day_of_february(d2) and _is_last_day_of_february(d1):
            d2_day = 30
        if d1_day == 31:
            d1_day = 30
        if d2_day == 31 and d1_day == 30:
            d2_day = 30
    else:
        raise DateConventionError(f"unsupported convention: {convention}")

    return 360 * (y2 - y1) + 30 * (m2 - m1) + d2_day - d1_day


def year_fraction(
    d1: date, d2: date, convention: DayCountConvention
) -> float:
    """Return the year fraction under the selected convention.

    ACT/ACT ISDA splits the interval at calendar-year boundaries and divides
    each segment by 365 or 366 according to the year containing that segment.
    """
    if d1 > d2:
        return -year_fraction(d2, d1, convention)

    numerator = day_count(d1, d2, convention)
    if convention is DayCountConvention.THIRTY_360_US:
        return numerator / 360.0
    if convention is DayCountConvention.THIRTY_E_360:
        return numerator / 360.0
    if convention is DayCountConvention.ACT_360:
        return numerator / 360.0
    if convention is DayCountConvention.ACT_365_FIXED:
        return numerator / 365.0
    if convention is DayCountConvention.ACT_ACT_ISDA:
        if d1 == d2:
            return 0.0
        total = 0.0
        cursor = d1
        while cursor < d2:
            year_end = date(cursor.year + 1, 1, 1)
            segment_end = min(d2, year_end)
            denominator = 366.0 if month_calendar.isleap(cursor.year) else 365.0
            total += (segment_end - cursor).days / denominator
            cursor = segment_end
        return total
    raise DateConventionError(f"unsupported convention: {convention}")
