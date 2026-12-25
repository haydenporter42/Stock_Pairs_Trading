"""Historical window wrapper for the high-level spread model API.

This module provides :func:`historical_window_spread`, a thin wrapper
around :func:`stock_pairs_trading.spread.model.fit_pair_spread` (T8)
that evaluates a pair's spread characteristics over a specific
historical window instead of "all rows strictly before a cutoff date".

The window semantics are ``start <= date < end``: the row exactly on
``start`` is kept, and the row exactly on ``end`` is excluded (the
same strict-cutoff convention as ``align_pair_prices`` in T2, so the
result is look-ahead free and consistent with the M2/M3 conventions).

Because ``fit_pair_spread`` (via T2 alignment) only uses rows strictly
before ``as_of_date``, the window is passed through with
``as_of_date=end`` and ``window`` equal to the number of aligned
observations available in ``[start, end)``.

The original input DataFrame is never mutated, and the resulting
one-row DataFrame is returned exactly as ``fit_pair_spread`` produces
it (same columns, order, native scalar types, and warnings list), so
repeated calls with the same inputs are deterministic.

Usage
-----
::

    from stock_pairs_trading.spread.historical import historical_window_spread

    result = historical_window_spread(pair_df, "KO", "PEP",
                                     start="2024-01-01", end="2024-06-01")
    print(result)
"""

from __future__ import annotations

import pandas as pd

from stock_pairs_trading.spread.model import fit_pair_spread

__all__ = ["historical_window_spread"]

_REQUIRED_COLUMNS = ("ticker", "date", "adj_close")


def _validate_date_arg(value: object, name: str) -> pd.Timestamp:
    """Validate that ``value`` is an ISO-8601 date string parsable by ``pd.Timestamp``."""

    if not isinstance(value, str):
        raise ValueError(
            f"{name} must be a valid date string in 'YYYY-MM-DD' format,"
            f" got {type(value).__name__}."
        )
    try:
        return pd.Timestamp(value)
    except Exception as exc:
        raise ValueError(
            f"{name} must be a valid date string in 'YYYY-MM-DD' format,"
            f" got {value!r}."
        ) from exc


def _validate_pair_df(pair_df: object) -> None:
    """Validate that ``pair_df`` is a DataFrame with the required columns."""

    if not isinstance(pair_df, pd.DataFrame):
        raise ValueError(
            f"pair_df must be a pandas DataFrame, got {type(pair_df).__name__}."
        )
    missing_columns = [c for c in _REQUIRED_COLUMNS if c not in pair_df.columns]
    if missing_columns:
        raise ValueError(
            f"pair_df is missing required column(s): {', '.join(missing_columns)}."
        )


def _validate_ticker(ticker: object, name: str) -> str:
    """Validate that ``ticker`` is a non-empty string and return it."""

    if not isinstance(ticker, str):
        raise ValueError(f"{name} must be a string, got {type(ticker).__name__}.")
    if not ticker.strip():
        raise ValueError(f"{name} must be a non-empty ticker symbol.")
    return ticker


def _count_aligned_observations(window_df: pd.DataFrame, ticker_a: str, ticker_b: str) -> int:
    """Count the aligned observations for the two tickers within ``window_df``.

    Uses the same inner-join-on-date convention as the T2 alignment
    utility, so only dates present for *both* tickers are counted.
    The function never raises for an empty window (it returns 0);
    downstream utilities then raise the appropriate ``ValueError``.
    """

    series_a = window_df[window_df["ticker"] == ticker_a].set_index("date")["adj_close"]
    series_b = window_df[window_df["ticker"] == ticker_b].set_index("date")["adj_close"]
    joint = pd.concat([series_a, series_b], axis=1, join="inner")
    return len(joint)


def historical_window_spread(
    pair_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """Fit the pair spread model over the historical window ``start <= date < end``.

    The function wraps :func:`fit_pair_spread` (T8) for a specific
    historical window.  The window is inclusive of ``start`` and
    exclusive of ``end``: the row exactly on ``start`` is kept and
    the row exactly on ``end`` is excluded, matching the strict
    cutoff convention of the M2 cointegration module and T2
    alignment, so the result is look-ahead free.

    The effective ``window`` passed to ``fit_pair_spread`` is the number
    of aligned observations for the two tickers within ``[start,
    end)``, computed by the T2 alignment utility on the same
    ``(pair_df, as_of_date=end)`` pair.

    Parameters
    ----------
    pair_df:
        Input price DataFrame containing at least the columns
        ``ticker``, ``date`` (datetime-like) and ``adj_close``.  The
        DataFrame is never mutated.
    ticker_a, ticker_b:
        Non-empty ticker symbols to analyse.  Both must be present in
        ``pair_df``.
    start:
        ISO-8601 start date (``YYYY-MM-DD``).  The first window day;
        the row exactly on this date is kept.
    end:
        ISO-8601 end date (``YYYY-MM-DD``).  The window cutoff
        (exclusive); the row exactly on this date is excluded.

    Returns
    -------
    pd.DataFrame
        The one-row DataFrame produced by ``fit_pair_spread``, with
        exactly the columns ``ticker_a``, ``ticker_b``, ``intercept``,
        ``hedge_ratio``, ``mean``, ``std``, ``half_life``,
        ``cointegration_p``, ``stationary`` and ``warnings``, in that
        order.  All values are native Python scalars (``half_life``
        may be ``None``) and ``warnings`` is a single list object, so
        repeated calls with the same inputs are deterministic.

    Raises
    ------
    ValueError
        With a clear message when inputs are invalid (non-DataFrame
        ``pair_df``, missing required columns, empty or non-string
        tickers, non-ISO-8601 ``start`` or ``end``) or when ``start`` is
        not before ``end``.  Data-condition errors (missing tickers,
        duplicate observations, non-positive prices, insufficient
        aligned observations) propagate from the T2-T8 utilities as
        ``ValueError``.
    """

    # 1. Validate pair_df.
    _validate_pair_df(pair_df)

    # 2. Validate tickers.
    ticker_a = _validate_ticker(ticker_a, "ticker_a")
    ticker_b = _validate_ticker(ticker_b, "ticker_b")

    # 3. Validate the window bounds and require start < end.
    start_ts = _validate_date_arg(start, "start")
    end_ts = _validate_date_arg(end, "end")
    if not start_ts < end_ts:
        raise ValueError(
            f"start must be strictly before end; got start={start!r}, end={end!r}."
        )

    # 4. Filter pair_df to the window start <= date < end.  The number
    #    of aligned observations within the window is computed from
    #    the inner join of the two ticker series on date (the same
    #    convention as T2 alignment), and exactly that count is passed as
    #    ``window`` to ``fit_pair_spread``, which applies the same
    #    strict cutoff convention (date < end).
    window_df = pair_df[(pair_df["date"] >= start_ts) & (pair_df["date"] < end_ts)]
    window = _count_aligned_observations(window_df, ticker_a, ticker_b)

    # 5. Delegate to fit_pair_spread with the effective window size.
    return fit_pair_spread(window_df, ticker_a, ticker_b, as_of_date=end, window=window)
