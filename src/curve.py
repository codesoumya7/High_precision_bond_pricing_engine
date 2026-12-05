"""Validated zero curves, discount factors, and spread calculations.

Curve rates are continuously compounded zero rates expressed as decimals.
Discount factors are DF(t) = exp(-z(t) * t). Interpolation is selectable:
linear interpolation on zero rates, or log-linear interpolation on discount
factors. Flat zero-rate extrapolation is used outside the quoted tenor range.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Literal

from src.exceptions import CurveError, SolverError, ValidationError


InterpolationMethod = Literal["linear_zero", "log_linear_df"]


@dataclass(frozen=True, slots=True)
class CurvePoint:
    """One continuously compounded zero-rate quote."""

    tenor: float
    rate: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.tenor) or self.tenor <= 0:
            raise CurveError("curve tenor must be finite and positive")
        if not math.isfinite(self.rate) or not -0.99 <= self.rate <= 2.0:
            raise CurveError("curve rate must be finite and between -99% and 200%")


@dataclass(frozen=True, slots=True)
class YieldCurve:
    """Immutable zero curve with deterministic interpolation."""

    points: tuple[CurvePoint, ...]
    valuation_date: date
    interpolation: InterpolationMethod = "linear_zero"

    def __post_init__(self) -> None:
        points = tuple(self.points)
        if not points:
            raise CurveError("yield curve must contain at least one point")
        if any(not isinstance(point, CurvePoint) for point in points):
            raise CurveError("points must contain CurvePoint instances")
        tenors = [point.tenor for point in points]
        if tenors != sorted(tenors):
            raise CurveError("curve tenors must be sorted in ascending order")
        if len(set(tenors)) != len(tenors):
            raise CurveError("curve tenors must not contain duplicates")
        if not isinstance(self.valuation_date, date):
            raise CurveError("valuation_date must be a datetime.date")
        if self.interpolation not in ("linear_zero", "log_linear_df"):
            raise CurveError(
                "interpolation must be 'linear_zero' or 'log_linear_df'"
            )
        object.__setattr__(self, "points", points)

    @property
    def tenors(self) -> tuple[float, ...]:
        """Return quoted tenors as a tuple."""
        return tuple(point.tenor for point in self.points)

    @property
    def zero_rates(self) -> tuple[float, ...]:
        """Return quoted zero rates as a tuple."""
        return tuple(point.rate for point in self.points)

    def zero_rate(self, time_years: float) -> float:
        """Interpolate the continuously compounded zero rate at time t."""
        if not math.isfinite(time_years) or time_years < 0:
            raise CurveError("time_years must be finite and non-negative")
        if time_years == 0:
            return self.points[0].rate
        tenors = self.tenors
        rates = self.zero_rates
        if len(tenors) == 1 or time_years <= tenors[0]:
            return rates[0]
        if time_years >= tenors[-1]:
            return rates[-1]
        right = bisect_right(tenors, time_years)
        left = right - 1
        weight = (time_years - tenors[left]) / (tenors[right] - tenors[left])
        if self.interpolation == "linear_zero":
            return rates[left] + weight * (rates[right] - rates[left])

        # Log-linear discount-factor interpolation implies a linear
        # interpolation of log(DF), then converts back to an equivalent zero.
        left_log_df = -rates[left] * tenors[left]
        right_log_df = -rates[right] * tenors[right]
        log_df = left_log_df + weight * (right_log_df - left_log_df)
        return -log_df / time_years

    def discount_factor(self, time_years: float) -> float:
        """Return DF(t) = exp(-z(t) * t), with DF(0) = 1."""
        if not math.isfinite(time_years) or time_years < 0:
            raise CurveError("time_years must be finite and non-negative")
        if time_years == 0:
            return 1.0
        result = math.exp(-self.zero_rate(time_years) * time_years)
        if not math.isfinite(result) or result <= 0:
            raise CurveError("discount factor is not finite and positive")
        return result

    def shifted(self, spread: float) -> "YieldCurve":
        """Return a parallel-shifted curve, retaining tenors and metadata."""
        if not math.isfinite(spread):
            raise CurveError("spread must be finite")
        return YieldCurve(
            tuple(CurvePoint(p.tenor, p.rate + spread) for p in self.points),
            self.valuation_date,
            self.interpolation,
        )


def build_curve(
    tenors: Iterable[float],
    rates: Iterable[float],
    valuation_date: date,
    interpolation: InterpolationMethod = "linear_zero",
) -> YieldCurve:
    """Build a curve from paired tenor and continuously compounded rate inputs."""
    tenor_values = tuple(float(value) for value in tenors)
    rate_values = tuple(float(value) for value in rates)
    if len(tenor_values) != len(rate_values):
        raise CurveError("tenors and rates must have the same length")
    return YieldCurve(
        tuple(CurvePoint(t, r) for t, r in zip(tenor_values, rate_values)),
        valuation_date,
        interpolation,
    )


def z_spread(
    cashflows: Iterable[tuple[float, float]],
    market_dirty_price: float,
    curve: YieldCurve,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> float:
    """Solve constant continuously compounded Z-spread in PV units.

    Each cash flow is (time_years, amount). The spread s solves
    market_price = sum(CF_i * DF_curve(t_i) * exp(-s * t_i)).
    """
    flows = tuple((float(t), float(amount)) for t, amount in cashflows)
    if not flows or any(
        not math.isfinite(t) or t < 0 or not math.isfinite(amount) or amount < 0
        for t, amount in flows
    ):
        raise ValidationError("cashflows must be non-empty, finite and non-negative")
    if not math.isfinite(market_dirty_price) or market_dirty_price <= 0:
        raise ValidationError("market_dirty_price must be finite and positive")
    if tolerance <= 0 or max_iterations <= 0:
        raise ValidationError("tolerance and max_iterations must be positive")

    def pv(spread: float) -> float:
        values: list[float] = []
        for time, amount in flows:
            if amount == 0.0:
                values.append(0.0)
                continue
            exponent = -spread * time
            if exponent > 709.0:
                return math.inf
            if exponent < -745.0:
                values.append(0.0)
                continue
            values.append(
                amount * curve.discount_factor(time) * math.exp(exponent)
            )
        return math.fsum(values)

    low, high = -5.0, 5.0
    f_low, f_high = pv(low) - market_dirty_price, pv(high) - market_dirty_price
    for _ in range(20):
        if f_low == 0:
            return low
        if f_high == 0:
            return high
        if f_low * f_high < 0:
            break
        low *= 2.0
        high *= 2.0
        f_low, f_high = pv(low) - market_dirty_price, pv(high) - market_dirty_price
    else:
        raise SolverError("could not bracket a Z-spread for the supplied price")

    for _ in range(max_iterations):
        midpoint = (low + high) / 2.0
        f_mid = pv(midpoint) - market_dirty_price
        if abs(f_mid) <= tolerance * max(1.0, market_dirty_price):
            return midpoint
        if f_low * f_mid > 0:
            low, f_low = midpoint, f_mid
        else:
            high, f_high = midpoint, f_mid
        if high - low <= tolerance * max(1.0, abs(midpoint)):
            return (low + high) / 2.0
    raise SolverError("Z-spread solver did not converge")


def g_spread(bond_yield: float, interpolated_benchmark_yield: float) -> float:
    """Return G-spread = bond YTM minus benchmark government yield."""
    if not math.isfinite(bond_yield) or not math.isfinite(interpolated_benchmark_yield):
        raise ValidationError("yields must be finite")
    return bond_yield - interpolated_benchmark_yield
