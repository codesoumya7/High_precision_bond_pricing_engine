"""FastAPI service exposing the bond pricing engine."""

from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.batch import BatchBondInput, price_bonds_vectorized
from src.elasticity import DemandObservation, estimate_demand_elasticity
from src.exceptions import BondEngineError
from src.models import (
    AmortizationPayment, BondTerms, CouponFrequency, DayCountConvention,
    BusinessDayConvention, BondType,
)
from src.pricing import price_from_yield, yield_from_price
from src.risk import calculate_risk

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="1.0.0",
    description="Bond valuation, yield solving, risk analytics, batch pricing and demand elasticity.",
)


class AmortizationRequest(BaseModel):
    payment_date: date
    principal_amount: float = Field(gt=0)


class BondRequest(BaseModel):
    face_value: float = Field(gt=0)
    coupon_rate: float = Field(ge=0)
    coupon_frequency: CouponFrequency
    issue_date: date
    maturity_date: date
    settlement_date: date
    yield_rate: float
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ISDA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    bond_type: BondType = BondType.FIXED_COUPON
    issuer: str = "API Bond"
    first_coupon_date: date | None = None
    end_of_month: bool = False
    redemption_value: float | None = Field(default=None, ge=0)
    amortization_schedule: list[AmortizationRequest] = Field(default_factory=list)


class YieldRequest(BondRequest):
    market_dirty_price: float = Field(gt=0)


class BatchRequest(BaseModel):
    bonds: list[BondRequest] = Field(min_length=1, max_length=10000)


class ElasticityRequest(BaseModel):
    observations: list[tuple[float, float]] = Field(min_length=3)


def _terms(payload: BondRequest) -> BondTerms:
    return BondTerms(
        face_value=payload.face_value,
        coupon_rate=payload.coupon_rate,
        coupon_frequency=payload.coupon_frequency,
        issue_date=payload.issue_date,
        maturity_date=payload.maturity_date,
        day_count=payload.day_count,
        business_day_convention=payload.business_day_convention,
        bond_type=payload.bond_type,
        issuer=payload.issuer,
        first_coupon_date=payload.first_coupon_date,
        end_of_month=payload.end_of_month,
        redemption_value=payload.redemption_value,
        amortization_schedule=tuple(
            AmortizationPayment(item.payment_date, item.principal_amount)
            for item in payload.amortization_schedule
        ),
    )


def _guard(callable_: Any) -> Any:
    try:
        return callable_()
    except BondEngineError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "bond-pricing-engine"}


@app.post("/price")
def price(payload: BondRequest) -> dict[str, float]:
    terms = _guard(lambda: _terms(payload))
    result = _guard(lambda: price_from_yield(
        terms, payload.settlement_date, payload.yield_rate
    ))
    return {
        "dirty_price": float(result.dirty_price),
        "accrued_interest": float(result.accrued_interest),
        "clean_price": float(result.clean_price),
    }


@app.post("/yield")
def solve_yield(payload: YieldRequest) -> dict[str, float]:
    terms = _guard(lambda: _terms(payload))
    value = _guard(lambda: yield_from_price(
        terms, payload.settlement_date, payload.market_dirty_price
    ))
    return {"yield_to_maturity": float(value)}


@app.post("/risk")
def risk(payload: BondRequest) -> dict[str, float]:
    terms = _guard(lambda: _terms(payload))
    result = _guard(lambda: calculate_risk(
        terms, payload.settlement_date, payload.yield_rate
    ))
    return {
        "macaulay_duration": result.macaulay_duration,
        "modified_duration": result.modified_duration,
        "convexity": result.convexity,
        "dv01": result.dv01,
        "pvbp": result.pvbp,
    }


@app.post("/batch")
def batch(payload: BatchRequest) -> dict[str, list[float]]:
    requests = [
        BatchBondInput(_guard(lambda item=item: _terms(item)), item.settlement_date, item.yield_rate)
        for item in payload.bonds
    ]
    values = _guard(lambda: price_bonds_vectorized(requests))
    return {"dirty_prices": values.tolist()}


@app.post("/elasticity")
def elasticity(payload: ElasticityRequest) -> dict[str, Any]:
    result = _guard(lambda: estimate_demand_elasticity(
        [DemandObservation(price, quantity) for price, quantity in payload.observations]
    ))
    return {
        "intercept": result.intercept,
        "elasticity": result.elasticity,
        "standard_error": result.standard_error,
        "confidence_interval_95": list(result.confidence_interval_95),
        "r_squared": result.r_squared,
        "observations": result.observations,
        "classification": result.classification,
        "revenue_price_direction": result.revenue_price_direction,
    }
