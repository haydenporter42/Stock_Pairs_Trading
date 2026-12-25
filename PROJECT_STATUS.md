# Project Status – Stock Pairs Trading

## Purpose & Scope
The **Stock Pairs Trading** project implements a systematic pairs‑trading pipeline in Python.  It covers data acquisition, pair discovery, statistical spread modelling, and signal generation.  The current focus is on the core engine (M0‑M4) with a full test suite ensuring statistical correctness.

## Completed Milestones
- **M0 – Foundations**: Project skeleton, package layout, basic utilities.
- **M1 – Data layer**: Providers for Yahoo finance, storage abstraction, validation.
- **M2 – Pair discovery**: Cointegration, correlation, multiple‑testing workflow.
- **M3 – Spread modeling**: Alignment, OLS regression (`price_a = intercept + hedge_ratio * price_b`), spread statistics, half‑life estimation.
- **M4 – Trading signals**: Standardized z‑score engine with:
  - Regression‑adjusted residuals `price_a - (intercept + hedge_ratio * price_b)`.
  - Sample standard deviation (`ddof=1`).
  - Symmetric entry thresholds (`z ≥ entry_z → short_spread`, `z ≤ -entry_z → long_spread`).
  - Exit zone (`|z| ≤ exit_z`).
  - Zero‑variance handling returning `signal="none"`, `z_score=None`, `reason="zero spread variance"`.
  - Strict exclusion of the evaluation date from training.
  - Full input validation, immutability, and batch interface.

## Important Implementation Details
- **Regression** is performed in `stock_pairs_trading/spread/regression.py` using NumPy `lstsq` with an explicit intercept.
- **Alignment** (`align_pair_prices`) guarantees look‑ahead‑free training windows.
- **Signal Engine** (`stock_pairs_trading/signals/__init__.py`) now detects perfectly collinear training data via exact rational arithmetic (`fractions.Fraction`) to avoid floating‑point noise.
- **Testing Baseline**: `pytest -q` reports **235 passed**, **0 failed**, **41 warnings** (unrelated to M4).

## Outstanding Warnings
- `CollinearityWarning` from `statsmodels` in the cointegration tests.
- Deprecation warning for `datetime.datetime.utcnow()` in `stock_pairs_trading/data/storage.py`.
These are informational and do not affect current functionality.

## Roadmap (M5‑M7)
- **M5 – Backtesting**: Simulate strategy performance over historical data.
- **M6 – Monitoring / Paper Trading**: Real‑time execution, risk controls, logging.
- **M7 – Analysis Reports**: Performance analytics, visualisations, reporting.

> **Note:** Work on M5 has **not started**; the repository is frozen at the M0‑M4 checkpoint.

## Entry Points & Test Commands
```bash
# Activate virtual environment (already set up)
source venv/bin/activate

# Run the full test suite
.venv/bin/python -m pytest -q
```

## Known Limitations & Deferred Work
- No live‑data streaming integration yet.
- No persistence layer for backtest results (to be added in M5).
- No configuration management for threshold parameters beyond function arguments.

---
*Checkpoint created on $(date)*
