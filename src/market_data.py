"""CSV/JSON market-data loading with explicit valuation-date freshness checks."""

from __future__ import annotations

import csv
import json
import logging
import math
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.curve import InterpolationMethod, YieldCurve, build_curve
from src.exceptions import CurveError, ValidationError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class MarketData:
    """A yield curve plus source metadata."""

    curve: YieldCurve
    source: str
    as_of_date: date

    def __post_init__(self) -> None:
        if not isinstance(self.as_of_date, date):
            raise CurveError("as_of_date must be a datetime.date")


def _parse_date(value: Any) -> date:
    """Parse an ISO-8601 calendar date from supported input forms."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise CurveError("valuation_date must be an ISO date string")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise CurveError(f"invalid valuation_date: {value!r}") from exc


def _validate_rows(
    rows: list[dict[str, Any]],
    valuation_date: date,
    *,
    max_age_days: int | None,
    source: str,
    interpolation: InterpolationMethod,
) -> MarketData:
    if not rows:
        raise CurveError("market-data file contains no curve rows")
    tenors: list[float] = []
    rates: list[float] = []
    for index, row in enumerate(rows, start=1):
        if "tenor" not in row or "rate" not in row:
            raise CurveError(f"row {index} must contain tenor and rate")
        try:
            tenor, rate = float(row["tenor"]), float(row["rate"])
        except (TypeError, ValueError) as exc:
            raise CurveError(f"row {index} has non-numeric tenor or rate") from exc
        if not math.isfinite(tenor) or not math.isfinite(rate):
            raise CurveError(f"row {index} contains NaN or infinity")
        tenors.append(tenor)
        rates.append(rate)

    curve = build_curve(tenors, rates, valuation_date, interpolation)
    # Freshness is evaluated against the explicit valuation date, never
    # the machine clock, keeping the entire workflow deterministic.
    file_date_values = {
        str(row["as_of_date"]) for row in rows if row.get("as_of_date")
    }
    source_date = valuation_date
    if file_date_values:
        if len(file_date_values) != 1:
            raise CurveError("inconsistent as_of_date values in curve rows")
        source_date = _parse_date(next(iter(file_date_values)))
    else:
        logger.warning(
            "No as_of_date metadata found in %s; stale-data check cannot be applied",
            source,
        )

    if max_age_days is not None:
        if max_age_days < 0:
            raise ValidationError("max_age_days cannot be negative")
        age = (valuation_date - source_date).days
        if age < 0:
            raise CurveError("market data date cannot be after valuation date")
        if age > max_age_days:
            raise CurveError(
                f"market data is stale by {age} days (maximum {max_age_days})"
            )
    return MarketData(curve, source, source_date)


def load_curve_csv(
    path: str | Path,
    valuation_date: date,
    *,
    max_age_days: int | None = 7,
    interpolation: InterpolationMethod = "linear_zero",
) -> MarketData:
    """Load a CSV with tenor, rate and optional as_of_date columns."""
    file_path = Path(path)
    try:
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
    except OSError as exc:
        raise CurveError(f"unable to read curve CSV: {file_path}") from exc
    return _validate_rows(
        rows,
        valuation_date,
        max_age_days=max_age_days,
        source=str(file_path),
        interpolation=interpolation,
    )


def load_curve_json(
    path: str | Path,
    valuation_date: date,
    *,
    max_age_days: int | None = 7,
    interpolation: InterpolationMethod = "linear_zero",
) -> MarketData:
    """Load JSON as {'as_of_date': 'YYYY-MM-DD', 'points': [...]} or a point list."""
    file_path = Path(path)
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CurveError(f"unable to read curve JSON: {file_path}") from exc

    if isinstance(payload, dict):
        rows = payload.get("points")
        top_date = payload.get("as_of_date")
        if not isinstance(rows, list):
            raise CurveError("JSON curve object must contain a points list")
        if top_date:
            rows = [dict(row, as_of_date=top_date) for row in rows]
    elif isinstance(payload, list):
        rows = payload
    else:
        raise CurveError("JSON curve must be an object or a list")

    return _validate_rows(
        rows,
        valuation_date,
        max_age_days=max_age_days,
        source=str(file_path),
        interpolation=interpolation,
    )
