"""Weekend/holiday calendars and business-day date adjustment."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable

from src.exceptions import DateConventionError
from src.models import BusinessDayConvention


@dataclass(frozen=True, slots=True)
class BusinessCalendar:
    """Calendar with Saturday/Sunday weekends and injectable holidays."""

    holidays: frozenset[date] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        normalized = frozenset(self.holidays)
        if any(not isinstance(day, date) for day in normalized):
            raise DateConventionError("holidays must contain datetime.date values")
        object.__setattr__(self, "holidays", normalized)

    def is_business_day(self, value: date) -> bool:
        """Return True when value is neither a weekend nor a holiday."""
        return value.weekday() < 5 and value not in self.holidays

    def following(self, value: date) -> date:
        """Move forward to the first business day on or after value."""
        result = value
        while not self.is_business_day(result):
            result += timedelta(days=1)
        return result

    def preceding(self, value: date) -> date:
        """Move backward to the first business day on or before value."""
        result = value
        while not self.is_business_day(result):
            result -= timedelta(days=1)
        return result

    def adjust(
        self,
        value: date,
        convention: BusinessDayConvention,
    ) -> date:
        """Apply a business-day convention, preserving month for Modified Following."""
        if not isinstance(value, date):
            raise DateConventionError("value must be a datetime.date")
        if not isinstance(convention, BusinessDayConvention):
            raise DateConventionError("unsupported business-day convention")
        if convention is BusinessDayConvention.UNADJUSTED:
            return value
        if convention is BusinessDayConvention.FOLLOWING:
            return self.following(value)
        if convention is BusinessDayConvention.PRECEDING:
            return self.preceding(value)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING:
            forward = self.following(value)
            if forward.month != value.month:
                return self.preceding(value)
            return forward
        raise DateConventionError(f"unsupported convention: {convention}")


def adjust_business_day(
    value: date,
    convention: BusinessDayConvention,
    holidays: Iterable[date] = (),
) -> date:
    """Convenience wrapper for adjusting one date with a holiday iterable."""
    return BusinessCalendar(frozenset(holidays)).adjust(value, convention)
