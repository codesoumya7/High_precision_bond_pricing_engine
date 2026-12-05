"""End-to-end sample-data demonstration for the bond pricing engine."""

from __future__ import annotations

import csv
import json
import logging
import os
from datetime import date
from pathlib import Path

from src.batch import BatchBondInput, price_bonds_scalar, price_bonds_vectorized
from src.benchmark import run_benchmarks
from src.calendar import BusinessCalendar
from src.cashflows import accrued_interest, build_cashflows
from src.curve import z_spread
from src.elasticity import DemandObservation, estimate_demand_elasticity
from src.market_data import load_curve_csv
from src.models import (
    BondTerms, BondType, BusinessDayConvention, CouponFrequency, DayCountConvention,
)
from src.pricing import dirty_price_from_yield, price_from_yield
from src.risk import calculate_risk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = Path(os.environ.get("YUBI_OUTPUT_DIR", str(ROOT / "output")))
VALUATION_DATE = date(2026, 1, 2)


def _load_bonds(path: Path) -> list[tuple[BondTerms, float]]:
    """Read fictional term sheets and yields from the supplied CSV."""
    result: list[tuple[BondTerms, float]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            terms = BondTerms(
                issuer=row["issuer"],
                face_value=row["face_value"],
                coupon_rate=row["coupon_rate"],
                coupon_frequency=CouponFrequency(row["coupon_frequency"]),
                issue_date=date.fromisoformat(row["issue_date"]),
                maturity_date=date.fromisoformat(row["maturity_date"]),
                day_count=DayCountConvention(row["day_count"]),
                business_day_convention=BusinessDayConvention(
                    row["business_day_convention"]
                ),
                end_of_month=row["end_of_month"].strip().lower() == "true",
                redemption_value=row["redemption_value"],
                bond_type=BondType(row["bond_type"]),
            )
            result.append((terms, float(row["yield_rate"])))
    if not result:
        raise ValueError(f"No bond term sheets found in {path}")
    return result


def _load_demand(path: Path) -> list[DemandObservation]:
    """Read price/quantity observations from CSV."""
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [
            DemandObservation(float(row["price"]), float(row["quantity"]))
            for row in csv.DictReader(handle)
        ]


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    OUTPUT.mkdir(exist_ok=True)
    bonds = _load_bonds(DATA / "sample_bonds.csv")
    calendar = BusinessCalendar(frozenset(
        date.fromisoformat(row["date"])
        for row in csv.DictReader((DATA / "holidays.csv").open(encoding="utf-8"))
    ))
    market = load_curve_csv(
        DATA / "sample_curve.csv", VALUATION_DATE, max_age_days=7
    )
    requests = [
        BatchBondInput(terms, VALUATION_DATE, ytm)
        for terms, ytm in bonds
    ]
    scalar = price_bonds_scalar(requests, calendar)
    vector = price_bonds_vectorized(requests, calendar)
    if any(abs(float(a) - float(b)) > 1e-9 for a, b in zip(scalar, vector)):
        raise RuntimeError("scalar/vectorized parity self-check failed")

    # Small deterministic financial invariant check on the first sample bond.
    check_terms, check_yield = bonds[0]
    check_price = price_from_yield(
        check_terms, VALUATION_DATE, check_yield, calendar
    )
    if check_price.clean_price + check_price.accrued_interest != check_price.dirty_price:
        raise RuntimeError("dirty = clean + accrued invariant failed")
    bumped_price = dirty_price_from_yield(
        check_terms, VALUATION_DATE, check_yield + 1e-4, calendar
    )
    if bumped_price >= check_price.dirty_price:
        raise RuntimeError("price/yield monotonicity invariant failed")
    check_risk = calculate_risk(
        check_terms, VALUATION_DATE, check_yield, calendar
    )
    if check_risk.convexity <= 0:
        raise RuntimeError("positive convexity invariant failed")
    print(
        "Invariant self-check: PASS "
        "(dirty=clean+accrued, price/yield monotonicity, positive convexity)"
    )

    output_rows = []
    print("YUBI BOND ENGINE — SAMPLE DATA DEMO")
    print(
        f"{'Issuer':<24} {'Dirty':>12} {'Clean':>12} {'Accrued':>10} "
        f"{'YTM':>8} {'ModDur':>9} {'Convexity':>11} {'DV01':>9} {'Z-spread':>10}"
    )
    for (terms, ytm), dirty_float in zip(bonds, vector):
        risk = calculate_risk(terms, VALUATION_DATE, ytm, calendar)
        flows = build_cashflows(terms, VALUATION_DATE, calendar)
        # Accrued interest is independently calculated from the current
        # contractual accrual period, not inferred from rounded prices.
        accrued = accrued_interest(terms, VALUATION_DATE, calendar)
        dirty = float(dirty_float)
        clean = dirty - float(accrued)
        curve_flows = [
            ((flow.payment_date - VALUATION_DATE).days / 365.0, float(flow.total))
            for flow in flows
        ]
        zvalue = z_spread(curve_flows, dirty, market.curve) if curve_flows else 0.0
        record = {
            "issuer": terms.issuer,
            "dirty_price": dirty,
            "clean_price": clean,
            "accrued_interest": float(accrued),
            "yield_to_maturity": ytm,
            "modified_duration": risk.modified_duration,
            "convexity": risk.convexity,
            "dv01": risk.dv01,
            "z_spread": zvalue,
        }
        output_rows.append(record)
        print(
            f"{terms.issuer:<24} {dirty:>12.4f} {clean:>12.4f} "
            f"{float(accrued):>10.4f} {ytm:>8.4%} {risk.modified_duration:>9.4f} "
            f"{risk.convexity:>11.4f} {risk.dv01:>9.5f} {zvalue:>10.2%}"
        )

    demand = estimate_demand_elasticity(_load_demand(DATA / "sample_demand.csv"))
    print(
        f"Demand elasticity: {demand.elasticity:.6f} ({demand.classification}); "
        f"R²={demand.r_squared:.6f}"
    )
    print("Scalar/vectorized parity: PASS (absolute tolerance 1e-9)")
    with (OUTPUT / "bond_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    (OUTPUT / "bond_results.json").write_text(
        json.dumps(output_rows, indent=2), encoding="utf-8"
    )
    (OUTPUT / "demand_elasticity.json").write_text(
        json.dumps({
            "elasticity": demand.elasticity,
            "standard_error": demand.standard_error,
            "confidence_interval_95": demand.confidence_interval_95,
            "r_squared": demand.r_squared,
            "classification": demand.classification,
            "revenue_price_direction": demand.revenue_price_direction,
        }, indent=2),
        encoding="utf-8",
    )
    quick_benchmark = run_benchmarks((1_000,), repeats=2)
    (OUTPUT / "quick_benchmark.json").write_text(
        json.dumps(quick_benchmark, indent=2), encoding="utf-8"
    )
    print(f"Outputs written to {OUTPUT}")


if __name__ == "__main__":
    main()
