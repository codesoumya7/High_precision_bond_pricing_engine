# Technical Submission — High-Precision Bond Pricing Engine

## 1. Overview

This repository implements a deterministic bond valuation engine for fixed-coupon, zero-coupon and amortizing instruments. It separates contractual term-sheet data, date conventions, cash-flow generation, valuation, risk, market curves, demand elasticity and interfaces into independently testable modules. All valuation dates are explicit inputs; the sample demo uses a fixed date and fictional market data.

## 2. Architecture and execution flow

`models.py` validates immutable bond terms and amortization schedules. `daycount.py` implements 30/360 US, 30E/360, ACT/360, ACT/365 Fixed and ACT/ACT ISDA. `calendar.py` applies weekend/holiday calendars and Following, Modified Following, Preceding or Unadjusted rules. `schedule.py` rolls coupon dates backward from maturity and supports stub periods. `cashflows.py` produces future coupon and principal flows.

`pricing.py` calculates dirty price, accrued interest, clean price, yield-to-maturity and curve-based value. Yield solving uses Newton iteration with a bracketed bisection fallback. `risk.py` calculates Macaulay and modified duration, convexity, DV01 and PVBP. `curve.py` and `market_data.py` validate market data, construct discount factors, interpolate zero rates or discount factors, and calculate spreads. `elasticity.py` estimates log-log demand elasticity and bond price/yield sensitivity.

For batch pricing, `batch.py` builds padded cash-flow matrices and masks, then discounts them using NumPy float64. A Decimal scalar reference is provided; optional `ROUND_HALF_EVEN` cent rounding is available for monetary output. The CLI supports single-bond pricing, CSV batch pricing, yield solving, risk, elasticity and benchmarking. FastAPI exposes `/price`, `/yield`, `/risk`, `/batch`, `/elasticity` and `/health`, with Swagger documentation at `/docs`.

## 3. Numerical conventions and trade-offs

Yield-based pricing uses nominal annual yield compounded at coupon frequency. Off-cycle settlement uses a fractional coupon-period exponent; accrued interest is calculated separately from contractual accrual boundaries. Curve pricing uses continuously compounded zero rates and discount factors. Clean price is dirty price less accrued interest.

The scalar Decimal path prioritizes decimal arithmetic and optional cent rounding. The vectorized path prioritizes throughput with float64 arrays. Numerical parity tests compare unrounded values; monetary rounding is applied only when requested. Demand elasticity is estimated by OLS on log price and log quantity, with a standard error and 95% Wald interval.

## 4. Verification

The current available environment ran **89 tests successfully, with 1 skipped**. The skipped module requires Hypothesis, which could not be installed because package-index network access was unavailable in this environment. CLI help, sample CSV pricing, API tests, demo execution (including its invariant self-check), and the full four-size benchmark succeeded. Ruff and the Docker build were not executable here because Ruff and Docker are unavailable. The target Docker image is pinned to `python:3.11.13-slim-bookworm`; this runtime validation was performed on Python `3.13.5`, not Python 3.11. Run the full verification commands below in the target environment before final evaluation.

## 5. Measured benchmark

The benchmark used seed `2026`, 3 repeats, Python `3.13.5`, NumPy `2.3.5`, platform `Linux-6.18.64-x86_64-with-glibc2.41`, and reported CPU count `5`.

| Bonds | Decimal scalar sample p50 (ms) | p95 (ms) | p99 (ms) | NumPy kernel (ms) | Throughput (bonds/s) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 10.630 | 11.331 | 11.462 | 0.114 | 8,745,693 |
| 10,000 | 10.747 | 12.044 | 12.502 | 3.071 | 3,256,009 |
| 100,000 | 10.542 | 10.917 | 10.937 | 12.766 | 7,833,364 |
| 1,000,000 | 10.547 | 10.978 | 11.179 | 124.665 | 8,021,512 |

Scalar percentiles measure a Decimal discount loop over up to 1,000 deterministic rows at each scale; they are not million-row scalar measurements or full term-sheet pricing. NumPy times cover the full padded float64 discounting kernel. These are kernel measurements and should not be represented as end-to-end application speedups. Full raw measurements and checksums are stored in `output/benchmark.json`.

## 6. Reproduction

```bash
python -m pip install -r requirements.txt
make test
make lint
make bench
make run
```

The `make run` target builds the pinned Docker image and runs the sample-data demo, writing CSV and JSON outputs to `output/`. All sample issuers and market observations are fictional.
