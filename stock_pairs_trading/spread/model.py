"""High-level spread model API for the M3 spread pipeline.

This module provides :func:`fit_pair_spread`, the high-level entry
point that evaluates a pair's spread characteristics in a single
call by delegating to :func:`stock_pairs_trading.spread.diagnostics.spread_diagnostics`
(T7), which in turn combines the T2 alignment, T3 OLS regression,
T4 spread construction, T5 statistics and T6 half-life utilities
together with the M2 Engle-Granger cointegration test.

``fit_pair_spread`` performs no statistical calculations itself;
it only wraps the diagnostics dictionary in a one-row DataFrame
with the deterministic column order required by the public API:

``ticker_a``, ``ticker_b``, ``intercept``, ``hedge_ratio``, ``mean``,
``std``, ``half_life``, ``cointegration_p``, ``stationary``, ``warnings``.

The original input DataFrame is never mutated, and every value is
kept as a native Python scalar (``None`` for an unavailable
half-life, and the warnings list as a single list object), so the
result is deterministic and free of look-ahead bias.

Usage
-----
::

    from stock_pairs_trading.spread.model import fit_pair_spread

    result = fit_pair_spread(pair_df, "KO", "PEP",
                             as_of_date="2024-06-01", window=30)
    print(result)
"""

from __future__ import annotations

import pandas as pd

from stock_pairs_trading.spread.diagnostics import spread_diagnostics

__all__ = ["fit_pair_spread"]

# Deterministic column order of the one-row result DataFrame.  This is
# the canonical public API order of the spread model results and is
# identical to the key order produced by ``spread_diagnostics``.
_RESULT_COLUMNS = [
    "ticker_a",
    "ticker_b",
    "intercept",
    "hedge_ratio",
    "mean",
    "std",
    "half_life",
    "cointegration_p",
    "stationary",
    "warnings",
]


def fit_pair_spread(
    pair_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    as_of_date: str,
    window: int,
) -> pd.DataFrame:
    """Fit the pair spread model and return the diagnostics as a one-row DataFrame.

    The model is estimated entirely by :func:`spread_diagnostics`,
    which enforces the same input rules and the strict historical
    cutoff convention (only rows with ``date`` strictly before
    ``as_of_date`` are used, so the result is look-ahead free).  No
    statistical calculations are duplicated here.

    Parameters
    ----------
    pair_df:
        Input price DataFrame containing at least the columns
        ``ticker``, ``date`` (datetime-like) and ``adj_close``.  The
        DataFrame is never mutated.
    ticker_a, ticker_b:
        Non-empty ticker symbols to analyse.  Both must be present in
        ``pair_df``.
    as_of_date:
        ISO-8601 cutoff date (``YYYY-MM-DD``).  Only rows with
        ``date`` strictly before this value are used.
    window:
        Positive integer; the number of most recent aligned
        observations used.

    Returns
    -------
    pd.DataFrame
        One-row DataFrame with exactly the following columns, in
        this order: ``ticker_a``, ``ticker_b``, ``intercept``,
        ``hedge_ratio``, ``mean``, ``std``, ``half_life``,
        ``cointegration_p``, ``stationary``, ``warnings``.  All values
        are native Python scalars (``half_life`` may be ``None``) and
        ``warnings`` is a list of warning strings, so the result is
        deterministic.

    Raises
    ------
    ValueError
        Propagated from :func:`spread_diagnostics` for invalid inputs
        (non-DataFrame ``pair_df``, missing required columns, invalid
        tickers, malformed ``as_of_date`` or non-positive-integer
        ``window``) and for data conditions rejected by the diagnostics
        (missing or duplicate observations, non-finite or non-positive
        prices, or fewer than ``window`` aligned observations).
    """

    # The diagnostics utility already validates all inputs, so the
    # result dictionary can be wrapped directly without any
    # additional statistical work.  The input DataFrame is never
    # mutated.
    result = spread_diagnostics(pair_df, ticker_a, ticker_b, as_of_date, window)

    # Wrap the diagnostics values in a single-row frame.  The
    # ``stationary`` column is stored as ``object`` (rather than the
    # inferred ``bool`` dtype) so that native Python ``bool`` values
    # survive ``.iloc``/``.at`` extraction unchanged; ``np.float64``
    # is already a subclass of ``float``, so no conversion is
    # needed for the numeric columns.
    frame = pd.DataFrame([
        {
            "ticker_a": result["ticker_a"],
            "ticker_b": result["ticker_b"],
            "intercept": result["intercept"],
            "hedge_ratio": result["hedge_ratio"],
            "mean": result["mean"],
            "std": result["std"],
            "half_life": result["half_life"],
            "cointegration_p": result["cointegration_p"],
            "stationary": result["stationary"],
            "warnings": result["warnings"],
        }
    ], columns=_RESULT_COLUMNS)
    frame["stationary"] = frame["stationary"].astype(object)

    return frame