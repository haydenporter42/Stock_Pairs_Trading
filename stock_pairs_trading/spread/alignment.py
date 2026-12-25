"""Price alignment utilities for the M3 spread pipeline.

This module provides :func:`align_pair_prices`, which aligns the
``adj_close`` price series of two tickers for a strict historical window.

The alignment rules are:

* Both requested tickers must be present in the input DataFrame; otherwise
  a ``ValueError`` is raised.
* A strict historical cutoff is applied: only rows with ``date`` strictly
  before ``as_of_date`` are kept, so the resulting window is free of
  look‑ahead bias.
* Duplicate ``(ticker, date)`` observations are rejected with ``ValueError``.
* The two series are inner‑joined on ``date`` so only dates observed for
  *both* tickers remain, sorted chronologically ascending.
* Only the most recent ``window`` rows are kept; if fewer than ``window``
  aligned observations are available a ``ValueError`` is raised.

The original DataFrame is never mutated.

Usage
-----
::

    from stock_pairs_trading.spread.alignment import align_pair_prices

    prices = align_pair_prices(pair_df, "KO", "PEP",
                              as_of_date="2024-06-01", window=30)
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

__all__ = ["align_pair_prices"]

_REQUIRED_COLUMNS = ("ticker", "date", "adj_close")


def _validate_ticker(ticker: Any, name: str) -> str:
    """Validate that ``ticker`` is a non‑empty string and return it."""

    if not isinstance(ticker, str):
        raise ValueError(f"{name} must be a string, got {type(ticker).__name__}.")
    if not ticker.strip():
        raise ValueError(f"{name} must be a non‑empty ticker symbol.")
    return ticker


def _validate_window(window: Any) -> int:
    """Validate that ``window`` is a positive integer (bools rejected)."""

    if isinstance(window, bool) or not isinstance(window, int):
        raise ValueError(f"window must be a positive integer, got {type(window).__name__}.")
    if window < 1:
        raise ValueError(f"window must be a positive integer, got {window}.")
    return window


def _validate_as_of_date(as_of_date: Any) -> pd.Timestamp:
    """Validate that ``as_of_date`` is an ISO‑8601 date string parsable by ``pd.Timestamp``."""

    if not isinstance(as_of_date, str):
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {type(as_of_date).__name__}."
        )
    try:
        cutoff = pd.Timestamp(as_of_date)
    except Exception as exc:
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {as_of_date!r}."
        ) from exc
    return cutoff


def align_pair_prices(
    pair_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    as_of_date: str,
    window: int,
) -> pd.DataFrame:
    """Align the ``adj_close`` series of two tickers for a strict historical window.

    Parameters
    ----------
    pair_df:
        Input price DataFrame containing at least the columns ``ticker``,
        ``date`` (datetime‑like) and ``adj_close``.  The DataFrame is never
        mutated by this function.
    ticker_a, ticker_b:
        Non‑empty ticker symbols to align.  Both must be present in ``pair_df``.
    as_of_date:
        ISO‑8601 cutoff date (``YYYY-MM-DD``).  Only rows with ``date``
        strictly before this value are used (look‑ahead free).
    window:
        Positive integer; the number of most recent aligned observations to
        keep.

    Returns
    -------
    pd.DataFrame
        DataFrame with exactly three columns:

        * ``date`` – ``datetime64[ns]`` sorted ascending.
        * ``price_a`` – ``float`` adjusted close of ``ticker_a``.
        * ``price_b`` – ``float`` adjusted close of ``ticker_b``.

    Raises
    ------
    ValueError
        With a clear message when inputs are invalid, when a requested ticker
        is missing, when duplicate ``(ticker, date)`` rows exist, when ``adj_close``
        values are not finite or not positive, or when fewer than ``window``
        aligned observations are available.
    """

    # 1. Validate pair_df.
    if not isinstance(pair_df, pd.DataFrame):
        raise ValueError(f"pair_df must be a pandas DataFrame, got {type(pair_df).__name__}.")
    missing_columns = [c for c in _REQUIRED_COLUMNS if c not in pair_df.columns]
    if missing_columns:
        raise ValueError(
            f"pair_df is missing required column(s): {', '.join(missing_columns)}."
        )

    # 2. Validate tickers.
    ticker_a = _validate_ticker(ticker_a, "ticker_a")
    ticker_b = _validate_ticker(ticker_b, "ticker_b")

    # 3. Validate as_of_date.
    cutoff = _validate_as_of_date(as_of_date)

    # 4. Validate window.
    window = _validate_window(window)

    # 5./6. Work on a copy; filter rows to the two requested tickers.
    prices = pair_df.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    selected = prices[prices["ticker"].isin([ticker_a, ticker_b])]

    # 15. Each requested ticker must be present.
    available = set(selected["ticker"].unique())
    if ticker_a not in available:
        raise ValueError(f"ticker_a '{ticker_a}' is not present in pair_df.")
    if ticker_b not in available:
        raise ValueError(f"ticker_b '{ticker_b}' is not present in pair_df.")

    # 8. Duplicate (ticker, date) pairs are not allowed.
    duplicates = selected[selected.duplicated(subset=["ticker", "date"], keep=False)]
    if not duplicates.empty:
        dup_keys = duplicates[["ticker", "date"]].drop_duplicates()
        formatted = ", ".join(
            f"{row['ticker']} @ {row['date'].date()!s}" for _, row in dup_keys.iterrows()
        )
        raise ValueError(
            f"duplicate (ticker, date) observation(s) found: {formatted}."
        )

    # 7. Strict historical cutoff: exclude every row on or after the as-of date.
    selected = selected[selected["date"] < cutoff]

    # 9. All adj_close values for the selected rows must be finite and > 0.
    adj_close = pd.to_numeric(selected["adj_close"], errors="coerce")
    if adj_close.isna().any():
        bad = selected.loc[adj_close.isna(), "ticker"].unique()
        raise ValueError(
            f"adj_close values are not valid numbers for ticker(s): {', '.join(map(str, bad))}."
        )
    if (adj_close <= 0).any() or not all(math.isfinite(v) for v in adj_close):
        raise ValueError(
            "adj_close values must be finite and strictly greater than 0."
        )
    selected = selected.assign(adj_close=adj_close.astype(float))

    # 10. Inner join on date so only dates present for both tickers remain.
    series_a = selected[selected["ticker"] == ticker_a].set_index("date")["adj_close"]
    series_b = selected[selected["ticker"] == ticker_b].set_index("date")["adj_close"]
    joint = pd.concat([series_a, series_b], axis=1, join="inner")
    joint.columns = ["price_a", "price_b"]

    if joint.empty:
        raise ValueError(
            "no overlapping dates found between the two tickers after the cutoff;"
            f" expected at least {window} aligned observation(s)."
        )

    # 11. Sort by date ascending.
    joint = joint.sort_index()

    # 12./14. Keep only the most recent ``window`` rows.
    if len(joint) < window:
        raise ValueError(
            f"only {len(joint)} aligned observation(s) available after the"
            f" cutoff; expected at least {window}."
        )
    joint = joint.tail(window)

    # 13. Return exactly date, price_a, price_b with the specified dtypes.
    result = joint.reset_index()
    result["date"] = result["date"].astype("datetime64[ns]")
    result["price_a"] = result["price_a"].astype(float)
    result["price_b"] = result["price_b"].astype(float)
    return result