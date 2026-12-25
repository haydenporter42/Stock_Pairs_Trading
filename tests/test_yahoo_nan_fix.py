"""Regression test for the M1 pandas compatibility fix.

Before the fix, ``YahooDownloader._fetch`` built the fallback column with
``pd.Series([pd.NA] * n, dtype=float)`` which raises

    TypeError: float() argument must be a string or a real number, not 'NAType'

under pandas >= 2.x.  This test drives ``_fetch`` with a stubbed ``yf.download``
so that the normalisation code path is exercised without network access.
"""

import itertools

import numpy as np
import pandas as pd

from stock_pairs_trading.data import yahoo as yahoo_mod
from stock_pairs_trading.data.yahoo import YahooDownloader


def _make_raw_multiindex(missing_dividends: bool = True) -> pd.DataFrame:
    """Build a yfinance-style MultiIndex (Price, Ticker) frame with two tickers."""
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    data = {
        ("Adj Close", "AAPL"): [99.5, 100.5, 101.5],
        ("Adj Close", "MSFT"): [299.0, 304.0, 309.0],
        ("Close", "AAPL"): [100.0, 101.0, 102.0],
        ("Close", "MSFT"): [300.0, 305.0, 310.0],
        ("Volume", "AAPL"): [1000.0, 2000.0, 3000.0],
        ("Volume", "MSFT"): [4000.0, 5000.0, 6000.0],
    }
    if not missing_dividends:
        data[("Dividends", "AAPL")] = [0.5, 0.0, 0.0]
        data[("Dividends", "MSFT")] = [0.0, 0.0, 0.2]
        data[("Stock Splits", "AAPL")] = [0.0, 0.0, 0.0]
        data[("Stock Splits", "MSFT")] = [0.0, 0.0, 0.0]
    raw = pd.DataFrame(data, index=dates)
    raw.columns = pd.MultiIndex.from_tuples(raw.columns, names=["Price", "Ticker"])
    return raw


def _make_raw_single_ticker() -> pd.DataFrame:
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    return pd.DataFrame(
        {
            "Close": [100.0, 101.0, 102.0],
            "Adj Close": [99.5, 100.5, 101.5],
            "Volume": [1000.0, 2000.0, 3000.0],
        },
        index=dates,
    )


def test_fetch_multi_ticker_with_missing_dividends(monkeypatch):
    """Regression: pd.NA fallback must not raise under pandas 2.x."""
    raw = _make_raw_multiindex(missing_dividends=True)
    monkeypatch.setattr(yahoo_mod.yf, "download", lambda **kwargs: raw)
    dl = YahooDownloader()
    result = dl._fetch(["AAPL", "MSFT"], "2024-01-02", "2024-01-05")

    # Expected flat schema preserved.
    assert list(result.columns) == [
        "ticker", "date", "adj_close", "raw_close", "volume", "dividend", "split_factor",
    ]
    assert len(result) == 6
    # Numeric price columns are numeric and finite.
    assert result["adj_close"].dtype == float
    assert result["raw_close"].dtype == float
    assert np.isfinite(result["adj_close"]).all()
    # Missing dividends default to 0.0.
    assert (result["dividend"] == 0.0).all()
    # Missing split factors default to 1.0.
    assert (result["split_factor"] == 1.0).all()


def test_fetch_multi_ticker_preserves_dividends_and_splits(monkeypatch):
    raw = _make_raw_multiindex(missing_dividends=False)
    monkeypatch.setattr(yahoo_mod.yf, "download", lambda **kwargs: raw)
    dl = YahooDownloader()
    result = dl._fetch(["AAPL", "MSFT"], "2024-01-02", "2024-01-05")

    assert len(result) == 6
    aapl_rows = result[result["ticker"] == "AAPL"].sort_values("date").reset_index(drop=True)
    assert aapl_rows["dividend"].iloc[0] == 0.5
    assert aapl_rows["dividend"].iloc[1] == 0.0
    assert (aapl_rows["split_factor"] == 1.0).all()
    assert (aapl_rows["adj_close"].values == [99.5, 100.5, 101.5]).all()


def test_fetch_single_ticker_fallback(monkeypatch):
    """Single-ticker path where dividend/split columns are absent."""
    raw = _make_raw_single_ticker()
    monkeypatch.setattr(yahoo_mod.yf, "download", lambda **kwargs: raw)
    dl = YahooDownloader()
    result = dl._fetch(["AAPL"], "2024-01-02", "2024-01-05")

    assert list(result.columns) == [
        "ticker", "date", "adj_close", "raw_close", "volume", "dividend", "split_factor",
    ]
    assert len(result) == 3
    assert result["ticker"].eq("AAPL").all()
    assert result["adj_close"].dtype == float
    assert np.isfinite(result["adj_close"]).all()
    assert (result["dividend"] == 0.0).all()
    assert (result["split_factor"] == 1.0).all()


def test_validator_behavior_unchanged_with_fix(monkeypatch):
    """Rows with NaN adj_close/raw_close are still dropped by the validator."""
    from stock_pairs_trading.data.validator import validate_prices

    raw = _make_raw_multiindex(missing_dividends=True)
    # Introduce a NaN into one row's adj_close.
    raw[("Adj Close", "AAPL")] = [99.5, float("nan"), 101.5]
    monkeypatch.setattr(yahoo_mod.yf, "download", lambda **kwargs: raw)
    dl = YahooDownloader()
    result = dl._fetch(["AAPL", "MSFT"], "2024-01-02", "2024-01-05")

    cleaned, report = validate_prices(result, policy="drop")
    assert report["missing_rows"] == 1
    assert len(cleaned) == 5
    assert cleaned["adj_close"].notna().all()