# Yubi Engineering Campus Challenge — Problem 1
## High-Precision Bond Pricing Engine

A deterministic Python 3.11 bond-pricing engine with explicit term-sheet conventions, cash-flow scheduling, yield solving, risk, yield curves, demand elasticity, and a NumPy batch-pricing path.

> All issuers and sample market observations in `data/` are fictional demonstration data. Rates are decimals: `0.05` means 5%.

## Architecture

| Module | Responsibility |
|---|---|
| `src/models.py` | Immutable validated bond term sheets and enums |
| `src/daycount.py` | 30/360 US, 30E/360, ACT/360, ACT/365 Fixed, ACT/ACT ISDA |
| `src/calendar.py` | Weekend/holiday calendar and business-day adjustment |
| `src/schedule.py` | Backward coupon schedule construction and stub handling |
| `src/cashflows.py` | Coupon, principal, amortization, and accrued-interest calculations |
| `src/pricing.py` | Dirty/clean price, accrued interest, YTM solver, curve price |
| `src/risk.py` | Macaulay/modified duration, convexity, DV01/PVBP |
| `src/curve.py` | Zero curve, discount factors, interpolation, Z/G spread |
| `src/market_data.py` | CSV/JSON curve loading and explicit-date freshness validation |
| `src/elasticity.py` | Log-log demand regression and bond price/yield sensitivity |
| `src/batch.py` | Decimal scalar reference and padded/masked NumPy engine |
| `src/cli.py`, `src/api.py` | Command-line and FastAPI interfaces |
| `src/demo.py` | Sample-data end-to-end workflow and output generation |
| `src/benchmark.py` | Measured scalar latency and vectorized throughput |

## Execution flow

1. Parse and validate the bond term sheet.
2. Generate coupon dates backward from maturity and adjust payment dates using the injected business calendar.
3. Generate future coupon/principal cash flows using the selected day-count convention.
4. Discount cash flows using periodic yield compounding or a supplied zero curve.
5. Calculate accrued interest, clean price, YTM, and risk measures.
6. For multiple bonds, construct padded cash-flow matrices and masks, then price with NumPy.
7. Run the demand log-log regression independently from bond valuation.
8. Save the sample run's measured results under `output/`.

## Quick start

Requirements: Docker with Compose not required, or Python 3.11 for local development.

### Docker end-to-end run

```bash
make run
```

This builds the pinned image and executes the sample workflow. The demo reads `data/sample_bonds.csv`, `data/sample_curve.csv`, `data/sample_demand.csv`, and `data/holidays.csv`; it writes CSV/JSON results to `output/`.

### Local setup

```bash
python3.11 -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip==25.1.1
python -m pip install -r requirements.txt
```

### Run and verify

```bash
python -m src --help
python -m src demo
python -m src price-csv data/sample_bonds.csv --settlement 2026-01-02
python -m src benchmark
python -m pytest tests/ -v
python -m ruff check src/ tests/
make bench
```

### REST API

```bash
python -m uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000/docs`. Available routes: `GET /health`, `POST /price`, `POST /yield`, `POST /risk`, `POST /batch`, and `POST /elasticity`.

## Pricing and numerical conventions

- Coupon rates and yields are annual decimals; face and redemption amounts are monetary units.
- Curve rates are continuously compounded zero rates; `DF(t) = exp(-z(t) * t)`.
- Yield pricing uses periodic compounding at the bond's coupon frequency.
- Clean price is dirty price less accrued interest.
- Demand regression fits `ln(Q) = alpha - e ln(P) + error`; its reported 95% interval is a normal/Wald interval.
- Bond price/yield elasticity is local: `E(P,y) = -modified_duration * y`. Yield-shock scenarios are repriced rather than extrapolated linearly.
- The batch engine uses float64 for throughput; the Decimal scalar path is the reference. Use `price_bonds_scalar(..., rounding=True)` for ROUND_HALF_EVEN cent rounding and leave rounding disabled for numerical parity comparisons.

## Determinism and market-data dates

The demo valuation date is explicitly fixed at `2026-01-02`; it does not read the system clock. Curve staleness is checked relative to that explicit valuation date. Benchmark workloads use a fixed seed and report actual measurements from the machine running the command.

## Benchmarking

```bash
make bench
```

The harness measures 1,000, 10,000, 100,000 and 1,000,000 rows, reports Decimal scalar-sample p50/p95/p99 latency and full-size NumPy-kernel throughput, and records environment details. The measured snapshot below is specific to the recorded environment; rerun the command on the target machine before relying on its figures.

## Tests

```bash
make test
```

The suite includes unit tests, edge cases, financial invariants, and Hypothesis-based properties. Hypothesis is pinned in `requirements.txt`. Optional QuantLib parity tests may be added in development environments with QuantLib installed; the core engine does not require it.

## Repository hygiene

Generated `output/` files are runtime artifacts and should not be committed unless the submission explicitly requests measured outputs. Never commit virtual environments, Python bytecode, test caches, secrets, or local benchmark artifacts.

## Known implementation boundaries

The engine's documented pricing convention is periodic-yield discounting; curve discounting uses continuously compounded zero rates. For production deployment, confirm market-specific ex-coupon, settlement-lag, payment-calendar, and stub conventions with the relevant instrument documentation before using the engine for live trading or accounting.

## Measured benchmark snapshot

Measured with seed `2026`, 3 repeats, on the environment below. Results are observations, not performance guarantees.

- Python: `3.13.5`
- NumPy: `2.3.5`
- OS/platform: `Linux-6.18.64-x86_64-with-glibc2.41`
- Reported CPU count: `5`

| Bonds | Decimal scalar sample p50 (ms) | p95 (ms) | p99 (ms) | NumPy kernel (ms) | Throughput (bonds/s) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 10.630 | 11.331 | 11.462 | 0.114 | 8,745,693 |
| 10,000 | 10.747 | 12.044 | 12.502 | 3.071 | 3,256,009 |
| 100,000 | 10.542 | 10.917 | 10.937 | 12.766 | 7,833,364 |
| 1,000,000 | 10.547 | 10.978 | 11.179 | 124.665 | 8,021,512 |

**Methodology:** Scalar p50/p95/p99 are Decimal discount-loop measurements over the first 1,000 deterministic rows at every requested scale; they are not full-size scalar runs or full term-sheet schedule construction. NumPy batch timings cover the full padded float64 discounting kernel at the row count shown. These are kernel measurements, not end-to-end application speedups. Raw measurements and methodology are in `output/benchmark.json`.


The project focuses on developing a high-precision, deterministic bond pricing engine capable of handling complex bond structures, market data, day-count conventions, business-day adjustments, and cash-flow schedules. It calculates bond prices, yields, accrued interest, duration, convexity, and other risk measures. The engine also incorporates yield-curve analysis, demand price elasticity, and a high-throughput NumPy-based batch pricing system. It provides CLI and REST API interfaces, with automated tests and benchmarking to ensure accuracy, reliability, and performance.
