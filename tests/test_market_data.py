"""Tests for market-data CSV/JSON validation and freshness checks."""

import json
from datetime import date

import pytest

from src.exceptions import CurveError
from src.market_data import load_curve_csv, load_curve_json


def test_load_csv(tmp_path):
    path = tmp_path / "curve.csv"
    path.write_text(
        "tenor,rate,as_of_date\n1,0.03,2026-01-01\n2,0.035,2026-01-01\n",
        encoding="utf-8",
    )
    market = load_curve_csv(path, date(2026, 1, 3), max_age_days=7)
    assert market.curve.zero_rate(1.0) == pytest.approx(0.03)
    assert market.as_of_date == date(2026, 1, 1)


def test_stale_csv_rejected(tmp_path):
    path = tmp_path / "stale.csv"
    path.write_text(
        "tenor,rate,as_of_date\n1,0.03,2025-12-01\n",
        encoding="utf-8",
    )
    with pytest.raises(CurveError, match="stale"):
        load_curve_csv(path, date(2026, 1, 1), max_age_days=7)


def test_nan_rate_rejected(tmp_path):
    path = tmp_path / "nan.csv"
    path.write_text("tenor,rate\n1,nan\n", encoding="utf-8")
    with pytest.raises(CurveError, match="NaN"):
        load_curve_csv(path, date(2026, 1, 1), max_age_days=None)


def test_load_json(tmp_path):
    path = tmp_path / "curve.json"
    path.write_text(
        json.dumps({
            "as_of_date": "2026-01-01",
            "points": [{"tenor": 1, "rate": 0.03}, {"tenor": 5, "rate": 0.04}],
        }),
        encoding="utf-8",
    )
    market = load_curve_json(path, date(2026, 1, 2), max_age_days=7)
    assert market.curve.discount_factor(1.0) > 0


def test_json_invalid_shape_rejected(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"rates": []}', encoding="utf-8")
    with pytest.raises(CurveError):
        load_curve_json(path, date(2026, 1, 1))
