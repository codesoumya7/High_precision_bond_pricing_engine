"""Regression tests for financial day-count conventions."""

from datetime import date

import pytest

from src.daycount import day_count, year_fraction
from src.models import DayCountConvention


@pytest.mark.parametrize(
    ("convention", "expected"),
    [
        (DayCountConvention.ACT_360, 365 / 360),
        (DayCountConvention.ACT_365_FIXED, 1.0),
        (DayCountConvention.ACT_ACT_ISDA, 1.0),
    ],
)
def test_full_non_leap_calendar_year(convention, expected):
    assert year_fraction(date(2023, 1, 1), date(2024, 1, 1), convention) == pytest.approx(expected)


def test_act_act_leap_year_is_one():
    assert year_fraction(
        date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA
    ) == pytest.approx(1.0)


def test_thirty_e_360_month_end():
    assert day_count(
        date(2024, 1, 31), date(2024, 2, 29), DayCountConvention.THIRTY_E_360
    ) == 29


def test_day_count_is_antisymmetric():
    convention = DayCountConvention.ACT_365_FIXED
    start, end = date(2024, 2, 1), date(2024, 8, 1)
    assert day_count(end, start, convention) == -day_count(start, end, convention)


def test_act_act_is_additive_across_year_boundary():
    convention = DayCountConvention.ACT_ACT_ISDA
    a, b, c = date(2023, 10, 1), date(2024, 2, 1), date(2024, 9, 1)
    assert year_fraction(a, c, convention) == pytest.approx(
        year_fraction(a, b, convention) + year_fraction(b, c, convention)
    )
