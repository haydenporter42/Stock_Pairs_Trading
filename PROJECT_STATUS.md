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

## M1 Compatibility Fix (2026-12-25)
- **Root cause**: `YahooDownloader._fetch` used `pd.Series([pd.NA] * n, dtype=float)` for fallback columns, which is incompatible with pandas 2.x (`float()` cannot be applied to `pd.NA`). Additionally, `raw.stack(level=0)` stacked the Price level instead of the Ticker level, producing incorrect output with real yfinance `(Price, Ticker)` MultiIndex columns.
- **Fix applied**:
  1. Changed fallback column creation to `pd.Series(np.nan, index=df.index, dtype=dtype)` (standard float NaN representation).
  2. Added logic to detect yfinance's actual column ordering `(Price, Ticker)` and stack the correct level (`level=1` for Ticker).
- **Verification**:
  - All 239 tests pass (0 failures).
  - Real Yahoo Finance download of 30 tickers succeeded: 22,530 rows stored, 0 rows removed by validator, 0 NULL adj_close values, date range 2023-12-26 to 2026-12-22.
  - Database schema verified: `prices` table with composite key `(ticker, date)`, all required columns present.
- **Files changed**: `stock_pairs_trading/data/yahoo.py`, `tests/test_yahoo_nan_fix.py` (new regression test).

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
