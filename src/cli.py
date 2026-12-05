"""Command-line interface for the bond pricing engine."""

from __future__ import annotations

from datetime import date
from dataclasses import asdict
from decimal import Decimal
import csv
from pathlib import Path

import typer

from src.elasticity import DemandObservation, estimate_demand_elasticity
from src.models import BondTerms, CouponFrequency, DayCountConvention
from src.pricing import dirty_price_from_yield, price_from_yield, yield_from_price
from src.cashflows import accrued_interest
from src.batch import BatchBondInput, price_bonds_vectorized
from src.calendar import BusinessCalendar
from src.risk import calculate_risk

app = typer.Typer(help="High-precision bond pricing and risk analytics.")


def _bond(
    face: float, coupon: float, frequency: CouponFrequency,
    issue: date, maturity: date,
) -> BondTerms:
    return BondTerms(
        face_value=Decimal(str(face)),
        coupon_rate=Decimal(str(coupon)),
        coupon_frequency=frequency,
        issue_date=issue,
        maturity_date=maturity,
        day_count=DayCountConvention.ACT_ACT_ISDA,
        issuer="CLI Bond",
    )


@app.command()
def price(
    settlement: str = typer.Option(..., help="Settlement date YYYY-MM-DD"),
    maturity: str = typer.Option(..., help="Maturity date YYYY-MM-DD"),
    yield_rate: float = typer.Option(..., help="Annual yield as decimal, e.g. 0.05"),
    coupon: float = typer.Option(0.05, help="Annual coupon as decimal"),
    face: float = typer.Option(1000.0),
    frequency: CouponFrequency = typer.Option(CouponFrequency.SEMI_ANNUAL),
    issue: str = typer.Option("2020-01-01"),
) -> None:
    """Calculate dirty price from a bond's yield."""
    terms = _bond(face, coupon, frequency, date.fromisoformat(issue), date.fromisoformat(maturity))
    value = dirty_price_from_yield(terms, date.fromisoformat(settlement), yield_rate)
    typer.echo(f"Dirty price: {value:.10f}")


@app.command("solve-yield")
def solve_yield(
    settlement: str = typer.Option(...),
    maturity: str = typer.Option(...),
    market_price: float = typer.Option(..., min=0.000001),
    coupon: float = typer.Option(0.05),
    face: float = typer.Option(1000.0),
    frequency: CouponFrequency = typer.Option(CouponFrequency.SEMI_ANNUAL),
    issue: str = typer.Option("2020-01-01"),
) -> None:
    """Solve yield to maturity from a dirty market price."""
    terms = _bond(face, coupon, frequency, date.fromisoformat(issue), date.fromisoformat(maturity))
    value = yield_from_price(terms, date.fromisoformat(settlement), market_price)
    typer.echo(f"Yield to maturity: {value:.10%}")


@app.command()
def risk(
    settlement: str = typer.Option(...),
    maturity: str = typer.Option(...),
    yield_rate: float = typer.Option(...),
    coupon: float = typer.Option(0.05),
    face: float = typer.Option(1000.0),
    frequency: CouponFrequency = typer.Option(CouponFrequency.SEMI_ANNUAL),
    issue: str = typer.Option("2020-01-01"),
) -> None:
    """Calculate duration, convexity, DV01 and PVBP."""
    terms = _bond(face, coupon, frequency, date.fromisoformat(issue), date.fromisoformat(maturity))
    result = calculate_risk(terms, date.fromisoformat(settlement), yield_rate)
    for key, value in asdict(result).items():
        typer.echo(f"{key}: {value:.10f}")


@app.command()
def elasticity(
    observations: str = typer.Option(
        "100:1000,105:950,110:900,115:860,120:820",
        help="Comma-separated price:quantity pairs",
    ),
) -> None:
    """Estimate constant-elasticity demand from price:quantity pairs."""
    pairs = []
    for item in observations.split(","):
        price_text, quantity_text = item.split(":", maxsplit=1)
        pairs.append(DemandObservation(float(price_text), float(quantity_text)))
    result = estimate_demand_elasticity(pairs)
    typer.echo(
        f"Elasticity: {result.elasticity:.6f}; "
        f"R²: {result.r_squared:.6f}; "
        f"classification: {result.classification}"
    )


@app.command()
def demo() -> None:
    """Run a compact end-to-end valuation and risk demonstration."""
    terms = _bond(
        1000.0, 0.0475, CouponFrequency.SEMI_ANNUAL,
        date(2024, 1, 1), date(2030, 1, 1),
    )
    settlement = date(2026, 1, 1)
    market_yield = 0.052
    dirty = dirty_price_from_yield(terms, settlement, market_yield)
    measures = calculate_risk(terms, settlement, market_yield)
    typer.echo("YUBI BOND ENGINE DEMO")
    typer.echo(f"Dirty price: {dirty:.8f}")
    typer.echo(f"Modified duration: {measures.modified_duration:.8f}")
    typer.echo(f"Convexity: {measures.convexity:.8f}")
    typer.echo(f"DV01: {measures.dv01:.8f}")


@app.command("price-csv")
def price_csv(
    input_file: Path = typer.Argument(..., exists=True, readable=True),
    settlement: str = typer.Option(..., help="Explicit valuation/settlement date YYYY-MM-DD"),
    output_file: Path = typer.Option(
        Path("output/cli_bond_prices.csv"), help="CSV result path"
    ),
) -> None:
    """Price every bond in a sample-bond CSV using the NumPy batch engine."""
    from src.demo import _load_bonds

    valuation_date = date.fromisoformat(settlement)
    bond_rows = _load_bonds(input_file)
    requests = [
        BatchBondInput(terms, valuation_date, yield_rate)
        for terms, yield_rate in bond_rows
    ]
    dirty_prices = price_bonds_vectorized(requests)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "issuer", "dirty_price", "accrued_interest", "clean_price", "yield_rate"
    ]
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (terms, yield_rate), dirty in zip(bond_rows, dirty_prices):
            accrued = accrued_interest(terms, valuation_date)
            writer.writerow({
                "issuer": terms.issuer,
                "dirty_price": f"{dirty:.10f}",
                "accrued_interest": f"{accrued:.10f}",
                "clean_price": f"{dirty - float(accrued):.10f}",
                "yield_rate": f"{yield_rate:.10f}",
            })
    typer.echo(f"Priced {len(bond_rows)} bonds; results: {output_file}")


@app.command("benchmark")
def benchmark(
    sizes: str = typer.Option(
        "1000,10000,100000,1000000",
        help="Comma-separated bond counts",
    ),
    repeats: int = typer.Option(3, min=1, max=100),
    seed: int = typer.Option(2026),
    output_file: Path = typer.Option(Path("output/benchmark.json")),
) -> None:
    """Run the deterministic scalar-sample and NumPy batch benchmark."""
    from src.benchmark import write_benchmark_report

    parsed_sizes = tuple(int(value.strip()) for value in sizes.split(","))
    if not parsed_sizes or any(value <= 0 for value in parsed_sizes):
        raise typer.BadParameter("sizes must contain positive integers")
    report = write_benchmark_report(
        parsed_sizes, repeats=repeats, seed=seed, output_path=output_file
    )
    typer.echo(report)
