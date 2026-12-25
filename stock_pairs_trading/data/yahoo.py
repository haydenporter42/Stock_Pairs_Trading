"""YahooFinance data downloader.

This provider implements :class:`~stock_pairs_trading.data.provider.DataProvider` and
retrieves historical price data using ``yfinance.download``.  The downloader is
configured with ``auto_adjust=False`` and ``actions=True`` so that both the raw
``Close`` price and the adjusted ``Adj Close`` price are available, as well as
the dividend and stock‑split series.

The public ``fetch`` method (inherited from :class:`DataProvider`) validates the
input tickers and date range and then delegates to the protected ``_fetch``
implementation provided here.

Returned DataFrame
-------------------
The ``_fetch`` method always returns a **flat** ``pandas.DataFrame`` with the
following columns:

* ``ticker`` – the ticker symbol (string)
* ``date``   – the observation date (``datetime64[ns]``)
* ``adj_close`` – adjusted closing price (float)
* ``raw_close`` – unadjusted closing price (float)
* ``volume``    – trading volume (float)
* ``dividend``  – dividend amount for the day (float, ``0.0`` when no dividend)
* ``split_factor`` – split ratio applied on the day (float, ``1.0`` when no split)

The implementation normalises both the single‑ticker and multi‑ticker return
structures from ``yfinance`` to this flat format without forward‑filling any
missing values.  If the download yields an empty DataFrame or fails, a
``RuntimeError`` with a clear explanatory message is raised.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import yfinance as yf

from .provider import DataProvider


class YahooDownloader(DataProvider):
    """Concrete data provider that fetches historical data from Yahoo Finance.

    The class inherits the public :meth:`fetch` method from :class:`DataProvider`
    which performs argument validation.  Sub‑classes only need to implement the
    protected ``_fetch`` method which returns a ``pandas.DataFrame`` in the
    canonical flat format described in the module docstring.
    """

    def _fetch(self, tickers: List[str], start: str, end: str) -> pd.DataFrame:
        """Download data for *tickers* between *start* and *end*.

        Parameters
        ----------
        tickers: List[str]
            List of ticker symbols.
        start: str
            Start date ``YYYY‑MM‑DD``.
        end: str
            End date ``YYYY‑MM‑DD``.

        Returns
        -------
        pandas.DataFrame
            Flat DataFrame with columns ``ticker, date, adj_close, raw_close,
            volume, dividend, split_factor``.
        """
        # Use yfinance to download raw data. ``actions=True`` includes dividends
        # and stock splits; ``auto_adjust=False`` preserves raw close prices.
        try:
            raw = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                auto_adjust=False,
                actions=True,
                progress=False,
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to download data from Yahoo Finance: {exc}") from exc

        if raw.empty:
            raise RuntimeError("YahooFinance download returned an empty DataFrame.")

        # Normalise the DataFrame structure.
        # If columns are a MultiIndex we have multiple tickers, otherwise a single ticker.
        if isinstance(raw.columns, pd.MultiIndex):
            # Determine which level holds the ticker symbols.
            # Real yfinance returns (Price, Ticker); some older code/tests use (Ticker, Price).
            known_prices = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"}
            first_level_values = set(raw.columns.get_level_values(0))
            if first_level_values & known_prices:
                # Columns are (Price, Ticker) – unstack the Ticker level (level=1).
                ticker_level = 1
            else:
                # Columns are (Ticker, Price) – unstack the Ticker level (level=0).
                ticker_level = 0
            df = (
                raw.stack(level=ticker_level, future_stack=True)
                .rename_axis(["date", "ticker"])
                .reset_index()
            )
        else:
            # Single ticker – replicate the ticker value for every row.
            df = raw.copy()
            df = df.rename_axis("date").reset_index()
            df["ticker"] = tickers[0]

        # Ensure expected column names exist – yfinance may omit dividend or split
        # columns when there is no data.  Use ``fillna`` later.
        # The column names we care about are exactly as returned by yfinance.
        # For safety, we use ``get`` with default series of appropriate dtype.
        close_col = "Close"
        adj_close_col = "Adj Close"
        volume_col = "Volume"
        dividend_col = "Dividends"
        split_col = "Stock Splits"

        # Helper to fetch a column or a series of NaNs of correct length.
        def _col(series_name: str, dtype: type = float):
            if series_name in df.columns:
                return df[series_name]
            return pd.Series(np.nan, index=df.index, dtype=dtype)

        raw_close = _col(close_col)
        adj_close = _col(adj_close_col)
        volume = _col(volume_col)
        dividend = _col(dividend_col).fillna(0.0).astype(float)
        # Stock splits: yfinance uses NaN for no split, otherwise the split ratio.
        split_factor = (
            _col(split_col)
            .fillna(1.0)
            .replace({0: 1.0})
            .astype(float)
        )

        result = pd.DataFrame(
            {
                "ticker": df["ticker"],
                "date": df["date"],
                "adj_close": adj_close,
                "raw_close": raw_close,
                "volume": volume,
                "dividend": dividend,
                "split_factor": split_factor,
            }
        )

        return result
