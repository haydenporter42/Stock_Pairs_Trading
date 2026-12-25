"""Correlation screening for the M2 pair-screening pipeline.

This module computes Pearson correlations on daily percentage returns of
``adj_close`` between ticker pairs.  It enforces a strict historical cutoff
(only rows with ``date`` strictly before ``as_of_date`` are used) so that the
screen is free of look‑ahead bias.

Screening rules:

* Daily returns are computed per ticker with ``adj_close.pct_change()`` (the
  first NaN is dropped).
* For each unordered pair, the two return series are aligned on the
  intersection of their dates, the most recent ``window`` observations are
  kept, and the Pearson correlation is computed.
* Pairs with fewer than ``window`` aligned returns or with a constant return
  series (zero variance) are skipped, because their correlation would be NaN.
* For each ticker the highest‑correlated partners are ranked by correlation
  descending and the top ``top_n`` are kept.  Unordered pairs are deduplicated
  so each pair appears at most once, with ``ticker_a`` <= ``ticker_b``
  alphabetically.

Usage
-----
::

    from stock_pairs_trading.pairs.correlation import correlation_screen

    pairs = correlation_screen(["KO", "PEP", "PG"], df, window=30, top_n=5,
                              as_of_date="2024-06-01")
"""

from __future__ import annotations

from itertools import combinations
from typing import List

import pandas as pd


def _validate_inputs(
    tickers: List[str],
    df: pd.DataFrame,
    window: int,
    top_n: int,
    as_of_date: str,
) -> pd.Timestamp:
    """Validate all inputs and return the parsed ``as_of_date`` cutoff.

    Raises
    ------
    ValueError
        With a clear message describing the offending argument when any input is
        of an invalid type, a non‑empty list is expected but missing, an integer
        is not positive, or ``as_of_date`` is not a valid ``YYYY-MM-DD`` date.
    """

    if not isinstance(tickers, list):
        raise ValueError(f"tickers must be a list, got {type(tickers).__name__}.")
    if len(tickers) == 0:
        raise ValueError("tickers list is empty; provide at least one ticker symbol.")
    for i, ticker in enumerate(tickers):
        if not isinstance(ticker, str):
            raise ValueError(f"tickers[{i}] must be a string, got {type(ticker).__name__}.")
        if ticker == "":
            raise ValueError("tickers[{}] is an empty string; provide a valid ticker symbol.".format(i))

    for name, value in (("window", window), ("top_n", top_n)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
        if value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value}.")

    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")
    missing_columns = [c for c in ("ticker", "date", "adj_close") if c not in df.columns]
    if missing_columns:
        raise ValueError(
            f"df is missing required column(s): {', '.join(missing_columns)}."
        )

    try:
        cutoff = pd.Timestamp(as_of_date)
    except Exception as exc:
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {as_of_date!r}."
        ) from exc

    return cutoff


def correlation_screen(
    tickers: List[str],
    df: pd.DataFrame,
    window: int,
    top_n: int,
    as_of_date: str,
) -> pd.DataFrame:
    """Return a DataFrame of highly correlated ticker pairs.

    Parameters
    ----------
    tickers: List[str]
        List of ticker symbols to consider. Must be a non‑empty list of strings.
    df: pd.DataFrame
        Validated price DataFrame containing at least the columns
        ``ticker``, ``date`` (datetime‑like) and ``adj_close`` (float).
    window: int
        Number of most recent return observations to use for each pair (>=1).
    top_n: int
        How many highest‑correlated partners to keep for each ticker (>=1).
    as_of_date: str
        ISO‑8601 cutoff date (YYYY‑MM‑DD). All rows with ``date`` >= this value
        are excluded from calculations.

    Returns
    -------
    pd.DataFrame
        Columns ``ticker_a``, ``ticker_b``, ``correlation``. Each unordered
        pair appears once, with ``ticker_a`` <= ``ticker_b`` alphabetically,
        and rows are sorted descending by ``correlation``.
    """

    cutoff = _validate_inputs(tickers, df, window, top_n, as_of_date)

    # Strict historical cutoff: exclude every row on or after the as-of date.
    prices = df[df["date"] < cutoff]

    # Daily percentage returns per ticker, indexed by date.
    returns_by_ticker = {}
    for ticker in set(tickers):
        series = (
            prices.loc[prices["ticker"] == ticker]
            .sort_values("date")
            .set_index("date")["adj_close"]
            .pct_change()
            .dropna()
        )
        returns_by_ticker[ticker] = series

    # Pearson correlation per unordered pair, computed on the intersection of
    # dates using the most recent ``window`` aligned observations.
    rows = []
    for ticker_a, ticker_b in combinations(sorted(set(tickers)), 2):
        joint = pd.concat(
            [returns_by_ticker[ticker_a], returns_by_ticker[ticker_b]],
            axis=1,
            join="inner",
        )
        if len(joint) < window:
            continue  # Not enough aligned observations for this pair.
        joint = joint.tail(window)
        correlation = joint.iloc[:, 0].corr(joint.iloc[:, 1])
        if pd.isna(correlation):
            # Constant return series (zero variance) yields NaN; skip the pair.
            continue
        rows.append(
            {"ticker_a": ticker_a, "ticker_b": ticker_b, "correlation": float(correlation)}
        )

    pair_df = pd.DataFrame(rows, columns=["ticker_a", "ticker_b", "correlation"])

    # Per‑ticker ranking: keep the top ``top_n`` partners for each ticker, then
    # combine and deduplicate unordered pairs.
    selected = []
    seen = set()
    for ticker in sorted(set(tickers)):
        candidate_rows = pair_df[
            (pair_df["ticker_a"] == ticker) | (pair_df["ticker_b"] == ticker)
        ]
        if candidate_rows.empty:
            continue

        def _partner(row):
            return row["ticker_b"] if row["ticker_a"] == ticker else row["ticker_a"]

        top_rows = candidate_rows.sort_values(
            by=["correlation", "ticker_a", "ticker_b"],
            ascending=[False, True, True],
        ).head(top_n)
        for _, row in top_rows.iterrows():
            pair_key = tuple(sorted((row["ticker_a"], row["ticker_b"])))
            if pair_key in seen:
                continue
            seen.add(pair_key)
            selected.append(
                {"ticker_a": row["ticker_a"], "ticker_b": row["ticker_b"], "correlation": row["correlation"]}
            )

    if not selected:
        return pd.DataFrame(columns=["ticker_a", "ticker_b", "correlation"])

    result = pd.DataFrame(selected)
    return result.sort_values(
        by=["correlation", "ticker_a", "ticker_b"],
        ascending=[False, True, True],
    ).reset_index(drop=True)