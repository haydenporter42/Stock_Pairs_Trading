"""Engle-Granger two-step cointegration test for the M2 pair-screening pipeline.

This module tests whether two price series share a common stochastic trend.

The Engle-Granger procedure has two steps:

1. **Estimation step.**  ``price_a`` is regressed on ``price_b`` (with
   intercept) by ordinary least squares.  The slope is the hedge ratio
   and the residuals are stored.
2. **Testing step.**  The Engle-Granger cointegration test is performed
   on the aligned price series via ``statsmodels.tsa.stattools.coint``
   (the statsmodels implementation of the Engle-Granger ADF test on the
   residuals).  The returned t-statistic is the unit-root test statistic
   and the p-value is the MacKinnon-approximated p-value; the three
   critical values (1%, 5%, 10%) are those produced by statsmodels for
   the same test.

This module enforces a strict historical cutoff (only rows with
``date`` strictly before ``as_of_date`` are used) so that the test
is free of look-ahead bias.

Usage
-----
::

    from stock_pairs_trading.pairs.cointegration import engle_granger_test

    result = engle_granger_test(df, "KO", "PEP", as_of_date="2024-06-01",
                                window=30)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


def engle_granger_test(
    pair_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    as_of_date: str,
    window: int,
) -> pd.DataFrame:
    """Perform Engle-Granger two-step cointegration test.

    Parameters
    ----------
    pair_df: pd.DataFrame
        Price DataFrame containing at least columns ``ticker``, ``date``,
        ``adj_close`` for both tickers.
    ticker_a, ticker_b: str
        Ticker symbols to test (order matters -- the hedge ratio will
        be the slope of ``price_a`` on ``price_b``).
    as_of_date: str
        ISO-8601 cutoff date (YYYY-MM-DD). Only rows with ``date`` <
        this value are used.
    window: int
        Number of most recent *price* observations (not returns) to
        include after alignment.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame with columns:
        - ticker_a, ticker_b (as provided)
        - hedge_ratio (float, slope from OLS regression of ``price_a`` on
          ``price_b`` including intercept)
        - cointegration_p (MacKinnon-approximated p-value of the
          Engle-Granger cointegration test)
        - test_statistic (t-statistic of the Engle-Granger ADF test)
        - critical_value_1pct, critical_value_5pct, critical_value_10pct
          (critical values for the Engle-Granger cointegration test)
        - observations (int, number of aligned price points actually used)
        - date_start, date_end (ISO strings of the first/last observation used)

    Raises
    ------
    ValueError
        For non-DataFrame ``pair_df``, missing required columns, tickers not
        present in ``pair_df``, empty or non-positive ``window``, malformed
        ``as_of_date``, or insufficient aligned observations (< ``window``
        after cutoff).
    """

    if not isinstance(pair_df, pd.DataFrame):
        raise ValueError(f"pair_df must be a pandas DataFrame, got {type(pair_df).__name__}.")

    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window <= 0):
        raise ValueError(f"window must be a positive integer, got {window!r}.")

    for column in ("ticker", "date", "adj_close"):
        if column not in pair_df.columns:
            raise ValueError(f"pair_df is missing required column: {column!r}.")

    if ticker_a not in pair_df["ticker"].values or ticker_b not in pair_df["ticker"].values:
        present = sorted(set(pair_df["ticker"].astype(str)))
        raise ValueError(f"one or both tickers not present in pair_df; available: {present!r}.")

    try:
        cutoff = pd.Timestamp(as_of_date)
    except Exception as exc:
        raise ValueError(f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {as_of_date!r}.") from exc

    # Apply strict historical cutoff: exclude every row on or after the cutoff.
    prices = pair_df[pair_df["date"] < cutoff]

    # Extract and align the two price series on the intersection of dates.
    series_a = prices.loc[prices["ticker"] == ticker_a, ["date", "adj_close"]]
    series_b = prices.loc[prices["ticker"] == ticker_b, ["date", "adj_close"]]

    # Use the intersection of dates; the inner join drops any date that
    # is not present for both tickers (e.g. holidays or missing data).
    aligned = pd.merge(
        series_a.rename(columns={"adj_close": "price_a"}),
        series_b.rename(columns={"adj_close": "price_b"}),
        on="date",
        how="inner",
    ).sort_values("date")

    if len(aligned) < window:
        raise ValueError(
            f"insufficient aligned observations: need {window}, got {len(aligned)}."
        )

    # Keep only the most recent ``window`` aligned price observations.
    aligned = aligned.tail(window)

    price_a = aligned["price_a"].to_numpy(dtype=float)
    price_b = aligned["price_b"].to_numpy(dtype=float)

    # A constant price series would make the OLS hedge ratio meaningless.
    if np.var(price_a) == 0.0 or np.var(price_b) == 0.0:
        raise ValueError("constant price series (zero variance) makes the OLS hedge ratio undefined.")

    # Step 1: OLS regression of price_a on price_b with intercept.
    # We use the same design matrix [1, price_b] and fit by least squares.
    X = np.column_stack((np.ones(len(price_b)), price_b))
    try:
        coefficients, _, _, _ = np.linalg.lstsq(X, price_a, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"OLS regression failed: {exc}.") from exc

    intercept, hedge_ratio = coefficients
    hedge_ratio = float(hedge_ratio)

    # Step 2: Engle-Granger cointegration test via statsmodels.
    # coint() performs the ADF test on the residuals of the regression of
    # price_a on price_b (with intercept) and returns the t-statistic,
    # the MacKinnon-approximated p-value, and critical values for the
    # 1%, 5%, and 10% levels.  maxlag=0 and autolag=None make the result
    # fully deterministic (no data-driven lag selection).
    try:
        coint_t, pvalue, crit_vals = coint(price_a, price_b, trend="c", maxlag=0, autolag=None)
    except Exception as exc:
        raise ValueError(f"cointegration test failed: {exc}.") from exc

    cointegration_stat = float(coint_t)
    cointegration_p = float(pvalue)
    critical_value_1pct = float(crit_vals[0])
    critical_value_5pct = float(crit_vals[1])
    critical_value_10pct = float(crit_vals[2])

    result = pd.DataFrame(
        [
            {
                "ticker_a": ticker_a,
                "ticker_b": ticker_b,
                "hedge_ratio": hedge_ratio,
                "cointegration_p": cointegration_p,
                "test_statistic": cointegration_stat,
                "critical_value_1pct": critical_value_1pct,
                "critical_value_5pct": critical_value_5pct,
                "critical_value_10pct": critical_value_10pct,
                "observations": len(aligned),
                "date_start": aligned["date"].iloc[0],
                "date_end": aligned["date"].iloc[-1],
            }
        ]
    )

    # Sort columns by name and return.
    result = result[sorted(result.columns)]
    return result