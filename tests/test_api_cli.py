"""Smoke tests for the HTTP API and CLI entry points."""

from fastapi.testclient import TestClient

from src.api import app
from src.cli import app as cli_app
from typer.testing import CliRunner
import json
from decimal import Decimal

client = TestClient(app)
runner = CliRunner()


def payload() -> dict:
    return {
        "face_value": 1000,
        "coupon_rate": 0.05,
        "coupon_frequency": "semi-annual",
        "issue_date": "2024-01-01",
        "maturity_date": "2030-01-01",
        "settlement_date": "2026-01-01",
        "yield_rate": 0.04,
    }


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_price_endpoint() -> None:
    response = client.post("/price", json=payload())
    assert response.status_code == 200
    assert response.json()["dirty_price"] > 0


def test_risk_endpoint() -> None:
    response = client.post("/risk", json=payload())
    assert response.status_code == 200
    assert response.json()["modified_duration"] > 0
    assert response.json()["dv01"] > 0


def test_yield_endpoint_round_trip() -> None:
    original = payload()
    price = client.post("/price", json=original).json()["dirty_price"]
    request = {**original, "market_dirty_price": price}
    response = client.post("/yield", json=request)
    assert response.status_code == 200
    assert abs(response.json()["yield_to_maturity"] - original["yield_rate"]) < 1e-8


def test_batch_endpoint() -> None:
    response = client.post("/batch", json={"bonds": [payload(), payload()]})
    assert response.status_code == 200
    values = response.json()["dirty_prices"]
    assert len(values) == 2
    assert values[0] == values[1]


def test_elasticity_endpoint() -> None:
    response = client.post(
        "/elasticity",
        json={"observations": [[100, 1000], [105, 950], [110, 900], [115, 860]]},
    )
    assert response.status_code == 200
    assert response.json()["observations"] == 4


def test_invalid_bond_is_a_client_error() -> None:
    invalid = {**payload(), "maturity_date": "2023-01-01"}
    response = client.post("/price", json=invalid)
    assert response.status_code == 422


def test_cli_help() -> None:
    result = runner.invoke(cli_app, ["--help"])
    assert result.exit_code == 0
    assert "price" in result.stdout
    assert "risk" in result.stdout


def test_cli_demo() -> None:
    result = runner.invoke(cli_app, ["demo"])
    assert result.exit_code == 0
    assert "YUBI BOND ENGINE DEMO" in result.stdout



def test_price_endpoint_returns_dirty_clean_and_accrued():
    response = client.post("/price", json=payload())
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"dirty_price", "clean_price", "accrued_interest"}
    assert abs(
        result["dirty_price"]
        - result["clean_price"]
        - result["accrued_interest"]
    ) < 1e-9


def test_cli_price_csv_prices_sample_file(tmp_path):
    output = tmp_path / "prices.csv"
    result = runner.invoke(
        cli_app,
        [
            "price-csv",
            "data/sample_bonds.csv",
            "--settlement",
            "2026-01-02",
            "--output-file",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    assert len(output.read_text(encoding="utf-8").splitlines()) == 21


def test_cli_benchmark_writes_report(tmp_path):
    output = tmp_path / "benchmark.json"
    result = runner.invoke(
        cli_app,
        [
            "benchmark",
            "--sizes",
            "10",
            "--repeats",
            "1",
            "--output-file",
            str(output),
        ],
    )
    assert result.exit_code == 0, result.output
    assert output.exists()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["results"][0]["bonds"] == 10
    assert "methodology" in report


def test_decimal_scalar_rounds_half_even_when_requested():
    from datetime import date
    from src.batch import BatchBondInput, price_bonds_scalar
    from src.models import BondTerms, CouponFrequency

    terms = BondTerms(
        face_value=1000,
        coupon_rate=0.05,
        coupon_frequency=CouponFrequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 1),
        maturity_date=date(2030, 1, 1),
    )
    request = BatchBondInput(terms, date(2026, 1, 1), 0.04)
    rounded = price_bonds_scalar([request], rounding=True)
    unrounded = price_bonds_scalar([request], rounding=False)
    assert rounded[0].as_tuple().exponent == -2
    assert abs(rounded[0] - unrounded[0]) <= Decimal("0.005")
