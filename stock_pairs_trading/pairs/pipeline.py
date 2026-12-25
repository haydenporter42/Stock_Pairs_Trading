"""Final candidate-pair output pipeline for the M2 pair-screening system.

This module integrates the existing M2 components -- universe validation
(``universe.select_current_universe``), correlation screening
(``correlation.correlation_screen``), Engle-Granger cointegration
(``cointegration.engle_granger_test``), and Benjamini-Yekutieli FDR
correction (``multiple_testing.benjamini_yekutieli_correction``) -- into a
single deterministic pipeline.

Pipeline steps
---------------

1. Validate all inputs (tickers, price DataFrame, windows, FDR level).
2. Validate the ticker universe with ``select_current_universe``.
3. Screen candidate pairs by correlation (``correlation_screen``), keeping the
   most recent ``corr_window`` return observations strictly before ``as_of_date``
   so the screen is free of look-ahead bias.
4. Run the Engle-Granger cointegration test on every screened pair;
   successful single-row results are collected, and any ``ValueError`` raised
   per pair is recorded so that all pairs are attempted even when some fail.
5. If any Engle-Granger call failed, raise a single ``RuntimeError`` listing
   every failing pair and its exception message (after all pairs have been
   attempted).
6. Concatenate successful cointegration rows.
7. Apply the Benjamini-Yekutieli correction (``benjamini_yekutieli_correction``)
   to the collected cointegration p-values.
8. Filter to rows whose q-value is within the requested FDR threshold.
9. Merge the original correlation values onto the filtered cointegration rows.
10. Sort deterministically by q-value, raw p-value, ticker_a, ticker_b.
11. Return the final DataFrame with the full column set (alphabetically ordered).

Usage
-----
::

    from stock_pairs_trading.pairs.pipeline import candidate_pair_pipeline

    final_pairs = candidate_pair_pipeline(
        tickers=["KO", "PEP", "PG"],
        price_df=df,
        corr_window=30,
        corr_top_n=5,
        coint_window=30,
        as_of_date="2024-06-01",
        fdr=0.10,
    )
"""

from __future__ import annotations

from typing import List

import pandas as pd

from stock_pairs_trading.pairs.cointegration import engle_granger_test
from stock_pairs_trading.pairs.correlation import correlation_screen
from stock_pairs_trading.pairs.multiple_testing import benjamini_yekutieli_correction
from stock_pairs_trading.pairs.universe import select_current_universe

# Canonical, alphabetically ordered output columns of the pipeline.
OUTPUT_COLUMNS = [
    "cointegration_p",
    "correlation",
    "critical_value_10pct",
    "critical_value_1pct",
    "critical_value_5pct",
    "date_end",
    "date_start",
    "hedge_ratio",
    "hypotheses",
    "observations",
    "q_value",
    "test_statistic",
    "ticker_a",
    "ticker_b",
]


def _validate_inputs(
    tickers: List[str],
    price_df: pd.DataFrame,
    corr_window: int,
    corr_top_n: int,
    coint_window: int,
    as_of_date: str,
    fdr: float,
) -> None:
    """Validate all pipeline inputs, raising ``ValueError`` with clear messages.

    Parameters
    ----------
    tickers:
        Candidate ticker list.
    price_df:
        Price DataFrame with at least ``ticker``, ``date``, ``adj_close`` columns.
    corr_window, corr_top_n, coint_window:
        Positive integer window parameters.
    as_of_date:
        ISO-8601 date string used as the strict historical cutoff.
    fdr:
        False-discovery-rate level; must be a float in the open interval (0, 1).

    Raises
    ------
    ValueError
        For any invalid input, with a message describing the offending argument.
    """

    if not isinstance(tickers, list):
        raise ValueError(f"tickers must be a list, got {type(tickers).__name__}.")

    if not isinstance(price_df, pd.DataFrame):
        raise ValueError(f"price_df must be a pandas DataFrame, got {type(price_df).__name__}.")

    if price_df.empty:
        raise ValueError("price_df is empty; provide price data for at least one ticker.")

    for name, value in (
        ("corr_window", corr_window),
        ("corr_top_n", corr_top_n),
        ("coint_window", coint_window),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
        if value < 1:
            raise ValueError(f"{name} must be a positive integer, got {value}.")

    if not isinstance(as_of_date, str):
        raise ValueError(f"as_of_date must be a string in 'YYYY-MM-DD' format, got {type(as_of_date).__name__}.")
    try:
        pd.Timestamp(as_of_date)
    except Exception as exc:
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {as_of_date!r}."
        ) from exc

    if isinstance(fdr, bool) or not isinstance(fdr, float):
        raise ValueError(f"fdr must be a float in the interval (0, 1), got {type(fdr).__name__}.")
    if fdr <= 0.0 or fdr >= 1.0:
        raise ValueError(f"fdr must be in the open interval (0, 1); got {fdr!r}.")


def candidate_pair_pipeline(
    tickers: List[str],
    price_df: pd.DataFrame,
    corr_window: int,
    corr_top_n: int,
    coint_window: int,
    as_of_date: str,
    fdr: float = 0.10,
) -> pd.DataFrame:
    """Run the full M2 pipeline and return the final ranked candidate-pair DataFrame.

    Steps:
    1. Validate inputs (tickers list, price_df columns, positive ints, date string, fdr range).
    2. Use ``select_current_universe`` to validate the ticker list.
    3. Run ``correlation_screen`` with ``corr_window``, ``corr_top_n``, ``as_of_date``.
    4. For each pair returned, call ``engle_granger_test(price_df, a, b, as_of_date, coint_window)``.
       - Collect successful single-row results; record any ``ValueError``
         (e.g., insufficient data, constant series).
    5. If any Engle-Granger call failed, after processing all pairs raise a
       ``RuntimeError`` with a message listing each failing pair and its exception.
    6. Concatenate successful cointegration rows.
    7. Apply BY correction:
       ``benjamini_yekutieli_correction(df_concat, pcol="cointegration_p", fdr=fdr)``.
    8. Filter rows where ``q_value`` <= ``fdr``.
    9. Merge the correlation DataFrame (ticker_a, ticker_b, correlation) onto the
       filtered cointegration DataFrame.
   10. Deterministically sort by ``q_value`` (asc), ``cointegration_p`` (asc),
       ``ticker_a`` (asc), ``ticker_b`` (asc).
   11. Return a DataFrame with columns (alphabetically ordered):
       ticker_a, ticker_b, correlation, hedge_ratio, cointegration_p, q_value,
       test_statistic, critical_value_1pct, critical_value_5pct, critical_value_10pct,
       observations, date_start, date_end, hypotheses.
   12. If no pairs survive, return an empty DataFrame with the full column set.

    Parameters
    ----------
    tickers:
        Candidate ticker symbols. Must be a non-empty list of non-empty strings.
    price_df:
        Price DataFrame containing at least the columns ``ticker``, ``date``
        (datetime-like) and ``adj_close`` (float).
    corr_window:
        Number of most recent daily return observations used for the correlation
        screen (>= 1).
    corr_top_n:
        Number of highest-correlated partners to keep for each ticker (>= 1).
    coint_window:
        Number of most recent aligned price observations used for the
        Engle-Granger cointegration test (>= 1).
    as_of_date:
        ISO-8601 cutoff date (YYYY-MM-DD). All rows with ``date`` >= this value
        are excluded, so the pipeline is free of look-ahead bias.
    fdr:
        Desired false-discovery-rate level for the Benjamini-Yekutieli
        correction; must be a float in the open interval (0, 1).

    Returns
    -------
    pd.DataFrame
        Final ranked candidate pairs. Rows are those whose BY-adjusted
        q-value is <= ``fdr``, sorted by ``q_value``, ``cointegration_p``,
        ``ticker_a``, ``ticker_b`` (all ascending). Columns are ordered
        alphabetically and always include the full set:
        ``critical_value_10pct``, ``critical_value_1pct``,
        ``critical_value_5pct``, ``cointegration_p``, ``correlation``,
        ``date_end``, ``date_start``, ``hedge_ratio``, ``hypotheses``,
        ``observations``, ``q_value``, ``test_statistic``, ``ticker_a``,
        ``ticker_b``.

    Raises
    ------
    ValueError
        For invalid inputs (bad types, empty universe, invalid windows, invalid
        FDR level, or dates outside the historical range).
    RuntimeError
        If any Engle-Granger call fails; the message lists every failing
        pair and its exception. All pairs are attempted before raising.
    """

    # Step 1: validate all inputs.
    _validate_inputs(tickers, price_df, corr_window, corr_top_n, coint_window, as_of_date, fdr)

    # Step 2: validate the ticker universe (non-empty list of non-empty strings).
    universe = select_current_universe(tickers)

    # Step 3: correlation screening (uses strict historical cutoff, no look-ahead).
    screened = correlation_screen(universe, price_df, corr_window, corr_top_n, as_of_date)

    if screened.empty:
        # No candidate pairs survived screening; return an empty frame with
        # the full column set.
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Steps 4-5: run the Engle-Granger test for every screened pair, recording
    # per-pair failures instead of aborting early, so that every pair is attempted.
    coint_rows = []
    failures = []
    for _, pair_row in screened.iterrows():
        ticker_a = pair_row["ticker_a"]
        ticker_b = pair_row["ticker_b"]
        try:
            result = engle_granger_test(price_df, ticker_a, ticker_b, as_of_date, coint_window)
            coint_rows.append(result)
        except ValueError as exc:
            failures.append((ticker_a, ticker_b, exc))

    if failures:
        failure_details = "; ".join(
            f"({ticker_a}, {ticker_b}): {exc}" for ticker_a, ticker_b, exc in failures
        )
        raise RuntimeError(
            f"Engle-Granger test failed for {len(failures)} pair(s): {failure_details}"
        )

    # Step 6: concatenate successful cointegration rows.
    df_concat = pd.concat(coint_rows, ignore_index=True)

    # Step 7: Benjamini-Yekutieli FDR correction (q-values, hypotheses count).
    df_corr = benjamini_yekutieli_correction(df_concat, pcol="cointegration_p", fdr=fdr)

    # Step 8: keep only rows whose q-value is within the FDR threshold.
    df_filtered = df_corr[df_corr["q_value"] <= fdr].copy()

    if df_filtered.empty:
        # No pairs survive the FDR filter; return an empty frame with the full column set.
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    # Step 9: merge the original correlation values onto the filtered rows.
    correlation_map = screened.set_index(["ticker_a", "ticker_b"])["correlation"]
    df_filtered = df_filtered.merge(
        correlation_map.rename("correlation"),
        left_on=["ticker_a", "ticker_b"],
        right_index=True,
        how="left",
    )

    # Step 10: deterministic sort by q-value, raw p-value, ticker_a, ticker_b (all ascending).
    df_filtered = df_filtered.sort_values(
        by=["q_value", "cointegration_p", "ticker_a", "ticker_b"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    # Step 11: return the full, alphabetically ordered column set.
    final_columns = sorted(OUTPUT_COLUMNS)
    result = df_filtered.reindex(columns=final_columns)

    return result