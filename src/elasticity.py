"""Demand elasticity and bond-price sensitivity analysis.

Demand model:
    ln(Q_i) = alpha - e * ln(P_i) + epsilon_i
where e is the constant price-elasticity magnitude. OLS is applied to the
log-transformed observations. The reported confidence interval is the
large-sample 95% normal/Wald interval for e; users should prefer a t critical
value when working with very small samples.

Bond-price/yield elasticity:
    E_(P,y) = (dP/dy) * (y/P) = -D_modified * y
where y is the annual yield in decimal form. This is a local first-order
elasticity; finite yield shocks are separately repriced for a nonlinear
scenario table.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Literal

import numpy as np

from src.calendar import BusinessCalendar
from src.exceptions import ValidationError
from src.models import BondTerms
from src.pricing import dirty_price_from_yield
from src.risk import calculate_risk


@dataclass(frozen=True, slots=True)
class DemandObservation:
    """Observed positive price and quantity pair."""

    price: float
    quantity: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.price)
            or not math.isfinite(self.quantity)
            or self.price <= 0
            or self.quantity <= 0
        ):
            raise ValidationError("demand prices and quantities must be finite and positive")


@dataclass(frozen=True, slots=True)
class DemandElasticityResult:
    """OLS estimate for the constant-elasticity demand model."""

    intercept: float
    elasticity: float
    standard_error: float
    confidence_interval_95: tuple[float, float]
    r_squared: float
    observations: int
    classification: Literal["elastic", "inelastic", "unit"]
    revenue_price_direction: Literal["decrease", "increase", "neutral"]


@dataclass(frozen=True, slots=True)
class YieldShockResult:
    """Repriced bond value after a parallel yield shock."""

    shock_basis_points: int
    shocked_yield: float
    dirty_price: float
    price_change: float
    price_change_percent: float


def _classify_elasticity(elasticity: float) -> Literal["elastic", "inelastic", "unit"]:
    """Classify elasticity magnitude relative to one."""
    if math.isclose(elasticity, 1.0, rel_tol=0.0, abs_tol=1e-8):
        return "unit"
    return "elastic" if elasticity > 1.0 else "inelastic"


def _revenue_direction(
    elasticity: float,
) -> Literal["decrease", "increase", "neutral"]:
    """Return the local price direction that increases revenue in Q=A*P^-e."""
    if math.isclose(elasticity, 1.0, rel_tol=0.0, abs_tol=1e-8):
        return "neutral"
    # Revenue = A * P**(1-e). If e>1, lower prices raise revenue.
    return "decrease" if elasticity > 1.0 else "increase"


def estimate_demand_elasticity(
    observations: Iterable[DemandObservation | tuple[float, float]],
) -> DemandElasticityResult:
    """Fit ln(quantity) = intercept - elasticity * ln(price) using OLS.

    The standard error is computed from the residual variance and the
    centered log-price sum of squares. R-squared is computed in log-quantity
    space. At least three observations and variation in price are required
    to estimate residual variance.
    """
    normalized: list[DemandObservation] = []
    for item in observations:
        if isinstance(item, DemandObservation):
            normalized.append(item)
        else:
            try:
                price, quantity = item
            except (TypeError, ValueError) as exc:
                raise ValidationError(
                    "each demand observation must be a (price, quantity) pair"
                ) from exc
            normalized.append(DemandObservation(float(price), float(quantity)))

    if len(normalized) < 3:
        raise ValidationError("at least three demand observations are required")

    prices = np.asarray([item.price for item in normalized], dtype=np.float64)
    quantities = np.asarray([item.quantity for item in normalized], dtype=np.float64)
    x = np.log(prices)
    y = np.log(quantities)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    sxx = float(np.sum((x - x_mean) ** 2))
    if not math.isfinite(sxx) or sxx <= 1e-15:
        raise ValidationError("demand prices must contain meaningful variation")

    slope = float(np.sum((x - x_mean) * (y - y_mean)) / sxx)
    intercept = y_mean - slope * x_mean
    elasticity = -slope
    fitted = intercept + slope * x
    residuals = y - fitted
    sse = float(np.sum(residuals**2))
    sst = float(np.sum((y - y_mean) ** 2))
    degrees_of_freedom = len(normalized) - 2
    if degrees_of_freedom <= 0:
        raise ValidationError("insufficient degrees of freedom for standard error")
    residual_variance = sse / degrees_of_freedom
    standard_error_slope = math.sqrt(max(0.0, residual_variance / sxx))
    # The elasticity is the negative of the fitted slope; sign does not
    # change its standard error.
    standard_error = standard_error_slope
    lower = elasticity - 1.96 * standard_error
    upper = elasticity + 1.96 * standard_error
    r_squared = 1.0 if sst <= 1e-15 and sse <= 1e-15 else (
        1.0 - sse / sst if sst > 1e-15 else 0.0
    )

    if not all(
        math.isfinite(value)
        for value in (intercept, elasticity, standard_error, lower, upper, r_squared)
    ):
        raise ValidationError("elasticity regression produced non-finite statistics")

    return DemandElasticityResult(
        intercept=intercept,
        elasticity=elasticity,
        standard_error=standard_error,
        confidence_interval_95=(lower, upper),
        r_squared=r_squared,
        observations=len(normalized),
        classification=_classify_elasticity(abs(elasticity)),
        revenue_price_direction=_revenue_direction(abs(elasticity)),
    )


def point_demand_elasticity(result: DemandElasticityResult, price: float) -> float:
    """Return point elasticity at price P; constant-elasticity model gives -e."""
    if not math.isfinite(price) or price <= 0:
        raise ValidationError("price must be finite and positive")
    return -result.elasticity


def revenue_maximizing_price_direction(
    result: DemandElasticityResult,
) -> Literal["decrease", "increase", "neutral"]:
    """Return the revenue-improving price direction implied by estimated e.

    This is a directional implication of the fitted constant-elasticity
    model, not a finite global optimum: the model has no finite interior
    revenue maximum unless additional cost or capacity constraints are added.
    """
    return result.revenue_price_direction


def yield_price_elasticity(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    business_calendar: BusinessCalendar | None = None,
) -> float:
    """Calculate local bond-price elasticity with respect to annual yield.

    E_(P,y) = -modified_duration * y, with yield entered as a decimal.
    """
    if not math.isfinite(yield_rate):
        raise ValidationError("yield_rate must be finite")
    risk = calculate_risk(terms, settlement_date, yield_rate, business_calendar)
    return -risk.modified_duration * yield_rate


def yield_shock_table(
    terms: BondTerms,
    settlement_date: date,
    yield_rate: float,
    business_calendar: BusinessCalendar | None = None,
    shocks_basis_points: tuple[int, ...] = (-100, -50, -10, -1, 1, 10, 50, 100),
) -> tuple[YieldShockResult, ...]:
    """Reprice the bond for yield shocks and return absolute/percentage changes."""
    if not math.isfinite(yield_rate):
        raise ValidationError("yield_rate must be finite")
    if not shocks_basis_points:
        raise ValidationError("at least one yield shock is required")
    base_price = float(
        dirty_price_from_yield(terms, settlement_date, yield_rate, business_calendar)
    )
    if base_price <= 0:
        raise ValidationError("base bond price must be positive")

    results: list[YieldShockResult] = []
    for shock in shocks_basis_points:
        if not isinstance(shock, int):
            raise ValidationError("yield shocks must be integer basis-point values")
        shocked_yield = yield_rate + shock / 10_000.0
        shocked_price = float(
            dirty_price_from_yield(
                terms, settlement_date, shocked_yield, business_calendar
            )
        )
        change = shocked_price - base_price
        results.append(
            YieldShockResult(
                shock_basis_points=shock,
                shocked_yield=shocked_yield,
                dirty_price=shocked_price,
                price_change=change,
                price_change_percent=change / base_price * 100.0,
            )
        )
    return tuple(results)
