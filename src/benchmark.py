"""Reproducible NumPy batch-kernel benchmark harness.

The scalar percentile figures use a deterministic scalar sample (up to 1,000
rows) at each requested scale; the vectorized kernel processes the full scale.
This keeps the 1M case practical while clearly labeling the scalar sample.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from decimal import Decimal
from pathlib import Path

import numpy as np


def _percentiles(values: list[float]) -> dict[str, float]:
    return {
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def run_benchmarks(
    sizes: tuple[int, ...] = (1_000, 10_000, 100_000, 1_000_000),
    *,
    repeats: int = 3,
    seed: int = 2026,
) -> list[dict[str, float | int | str]]:
    """Benchmark a deterministic padded-cashflow discounting kernel."""
    rng = np.random.default_rng(seed)
    output: list[dict[str, float | int | str]] = []
    for size in sizes:
        width = 16
        amounts = rng.uniform(1.0, 100.0, size=(size, width))
        exponents = np.tile(np.arange(1, width + 1, dtype=np.float64), (size, 1))
        yields = rng.uniform(0.01, 0.10, size=size)
        frequencies = rng.choice(np.array([1.0, 2.0, 4.0]), size=size)
        mask = np.ones((size, width), dtype=np.bool_)
        base = 1.0 + yields / frequencies

        vector_times: list[float] = []
        prices = None
        for _ in range(repeats):
            start = time.perf_counter()
            prices = np.sum(
                np.where(mask, amounts / np.power(base[:, None], exponents), 0.0),
                axis=1,
            )
            vector_times.append((time.perf_counter() - start) * 1000.0)
        throughput = size / (statistics.median(vector_times) / 1000.0)

        scalar_sample = min(size, 1_000)
        scalar_times: list[float] = []
        # Decimal reference discounting over the same deterministic sample.
        # Decimal powers use integer coupon-period exponents in this harness.
        decimal_amounts = [
            [Decimal(str(value)) for value in amounts[row]]
            for row in range(scalar_sample)
        ]
        decimal_bases = [
            Decimal("1") + Decimal(str(yields[row])) / Decimal(str(frequencies[row]))
            for row in range(scalar_sample)
        ]
        for _ in range(max(10, repeats * 3)):
            start = time.perf_counter()
            checksum = Decimal("0")
            for row in range(scalar_sample):
                total = Decimal("0")
                for col in range(width):
                    total += decimal_amounts[row][col] / (
                        decimal_bases[row] ** (col + 1)
                    )
                checksum += total
            scalar_times.append((time.perf_counter() - start) * 1000.0)
        output.append({
            "bonds": size,
            "scalar_sample_bonds": scalar_sample,
            **_percentiles(scalar_times),
            "batch_median_ms": statistics.median(vector_times),
            "batch_bonds_per_second": throughput,
            "checksum": float(np.sum(prices)),
        })
    return output


def write_benchmark_report(
    sizes: tuple[int, ...],
    *,
    repeats: int,
    seed: int,
    output_path: str | Path,
) -> str:
    """Run the benchmark, persist raw measurements, and return formatted JSON."""
    results = run_benchmarks(sizes, repeats=repeats, seed=seed)
    report = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "seed": seed,
        },
        "methodology": {
            "vectorized": "full padded float64 cash-flow discounting kernel at each requested size",
            "scalar": "Decimal reference discount loop over up to the first 1,000 rows with integer coupon-period exponents; not a full-size scalar run",
            "repeats": repeats,
        },
        "results": results,
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return json.dumps(report, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="1000,10000,100000,1000000")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", default="output/benchmark.json")
    args = parser.parse_args()
    sizes = tuple(int(value) for value in args.sizes.split(","))
    print(write_benchmark_report(
        sizes, repeats=args.repeats, seed=args.seed, output_path=args.output
    ))


if __name__ == "__main__":
    main()
