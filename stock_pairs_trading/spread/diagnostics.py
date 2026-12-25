"""Spread diagnostics utility for the M3 spread pipeline.

This module provides :func:`spread_diagnostics`, which combines the T2
alignment (``align_pair_prices``), T3 OLS regression (``ols_regression``),
T4 spread construction (``construct_spread``), T5 statistics
(``spread_statistics``) and T6 half-life (``estimate_half_life``)
utilities together with the M2 Engle-Granger cointegration test to
evaluate a pair's spread characteristics in a single call.

The returned dictionary contains, in deterministic key order:

* ``"ticker_a"``, ``"ticker_b"``: the requested ticker symbols.
* ``"intercept"``, ``"hedge_ratio"``: the OLS regression parameters.
* ``"mean"``, ``"std"``: spread mean and sample standard deviation.
* ``"half_life"``: mean-reversion half-life or ``None``.
* ``"cointegration_p"``: the MacKinnon-approximated p-value of the
  Engle-Granger cointegration test.
* ``"stationary"``: whether the in-sample Engle-Granger p-value is below
  the conventional 0.05 significance level (the project does not
  define a formal threshold; see the module-level notes).
* ``"warnings"``: a deterministic, alphabetically sorted list of warning
  strings (empty when no warnings apply).

The function is deterministic, has no side effects, and never mutates
the input DataFrame.

Usage
-----
::

    from stock_pairs_trading.spread.diagnostics import spread_diagnostics

    result = spread_diagnostics(pair_df, "KO", "PEP",
                                  as_of_date="2024-06-01", window=30)
    print(result["stationary"], result["warnings"])
"""

from __future__ import annotations

import pandas as pd

from stock_pairs_trading.pairs.cointegration import engle_granger_test
from stock_pairs_trading.spread.alignment import align_pair_prices
from stock_pairs_trading.spread.half_life import estimate_half_life
from stock_pairs_trading.spread.regression import ols_regression
from stock_pairs_trading.spread.spread import construct_spread
from stock_pairs_trading.spread.statistics import spread_statistics

__all__ = ["spread_diagnostics"]

# Conventional significance level for the in-sample Engle-Granger
# classification.  The project codebase does not define a formal
# cointegration threshold anywhere; 0.05 is the conventional
# (MacKinnon/Engle-Granger standard) choice used consistently across
# the test suite, and it is documented as such.
_SIG_LEVEL = 0.05

_REQUIRED_COLUMNS = ("ticker", "date", "adj_close")


def _validate_ticker(ticker, name: str) -> str:
    """Validate that ``ticker`` is a non-empty string and return it."""

    if not isinstance(ticker, str):
        raise ValueError(f"{name} must be a string, got {type(ticker).__name__}.")
    if not ticker.strip():
        raise ValueError(f"{name} must be a non-empty ticker symbol.")
    return ticker


def _validate_window(window) -> int:
    """Validate that ``window`` is a positive integer (bools rejected)."""

    if isinstance(window, bool) or not isinstance(window, int):
        raise ValueError(f"window must be a positive integer, got {type(window).__name__}.")
    if window < 1:
        raise ValueError(f"window must be a positive integer, got {window}.")
    return window


def _validate_as_of_date(as_of_date) -> str:
    """Validate that ``as_of_date`` is an ISO-8601 date string parsable by ``pd.Timestamp``."""

    if not isinstance(as_of_date, str):
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {type(as_of_date).__name__}."
        )
    try:
        pd.Timestamp(as_of_date)
    except Exception as exc:
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {as_of_date!r}."
        ) from exc
    return as_of_date


def spread_diagnostics(
    pair_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    as_of_date: str,
    window: int,
) -> dict:
    """Evaluate a pair's spread characteristics with T2-T6 utilities and the M2 cointegration test.

    Parameters
    ----------
    pair_df:
        Input price DataFrame containing at least the columns ``ticker``,
        ``date`` (datetime-like) and ``adj_close``.  The DataFrame is never
        mutated.
    ticker_a, ticker_b:
        Non-empty ticker symbols to analyse.  Both must be present in
        ``pair_df``.
    as_of_date:
        ISO-8601 cutoff date (``YYYY-MM-DD``).  Only rows with ``date``
        strictly before this value are used (look-ahead free), matching
        the T2 and M2 conventions.
    window:
        Positive integer; the number of most recent aligned observations
        used.

    Returns
    -------
    dict
        A dictionary with exactly the following keys, in this order:

        ``"ticker_a"``, ``"ticker_b"``
            The requested ticker symbols (``str``).
        ``"intercept"``, ``"hedge_ratio"``
            The OLS regression parameters (native Python ``float``), where
            ``price_a = intercept + hedge_ratio * price_b``.
        ``"mean"``, ``"std"``
            The arithmetic mean and sample standard deviation of the
            spread (native Python ``float``).
        ``"half_life"``
            The mean-reversion half-life (native Python ``float``), or
            ``None`` when the half-life is unavailable or the spread is not
            mean-reverting.
        ``"cointegration_p"``
            The MacKinnon-approximated p-value of the Engle-Granger
            cointegration test (native Python ``float``).
        ``"stationary"``
            ``True`` when the in-sample Engle-Granger p-value is below the
            conventional 0.05 significance level, else ``False``.  The
            project does not define a formal cointegration threshold;
            the conventional 0.05 level is used and documented as such.
        ``"warnings"``
            An alphabetically sorted list of warning strings (empty when no
            warnings apply).

    Raises
    ------
    ValueError
        With a clear message when inputs are invalid, when a requested
        ticker is missing, when duplicate ``(ticker, date)`` observations
        exist, when prices are non-finite or non-positive, or when fewer
        than ``window`` aligned observations are available.
    """

    # 1. Validate inputs (any invalid input raises ValueError before any
    #    analysis is performed).
    if not isinstance(pair_df, pd.DataFrame):
        raise ValueError(f"pair_df must be a pandas DataFrame, got {type(pair_df).__name__}.")
    missing_columns = [c for c in _REQUIRED_COLUMNS if c not in pair_df.columns]
    if missing_columns:
        raise ValueError(
            f"pair_df is missing required column(s): {', '.join(missing_columns)}."
        )

    ticker_a = _validate_ticker(ticker_a, "ticker_a")
    ticker_b = _validate_ticker(ticker_b, "ticker_b")

    # as_of_date is only validated for parsability; the string is passed
    # through unchanged so the downstream utilities apply their own
    # identical strict-cutoff semantics.
    _validate_as_of_date(as_of_date)

    window = _validate_window(window)

    # 2. Align prices using the T2 utility.
    aligned = align_pair_prices(pair_df, ticker_a, ticker_b, as_of_date=as_of_date, window=window)

    # 3. Estimate intercept and hedge ratio using the T3 utility.
    intercept, hedge_ratio = ols_regression(aligned)

    # 4. Construct the spread Series using the T4 utility.
    spread = construct_spread(aligned, intercept, hedge_ratio)

    # 5. Compute mean and sample std via the T5 utility.
    stats = spread_statistics(spread)
    mean = float(stats["mean"])
    std = float(stats["std"])

    # 6. Estimate the half-life via the T6 utility.
    half_life = estimate_half_life(spread)
    if half_life is not None:
        half_life = float(half_life)

    # 7. Run the Engle-Granger cointegration test (M2) and extract the
    #    cointegration p-value.
    coint_result = engle_granger_test(pair_df, ticker_a, ticker_b, as_of_date, window)
    cointegration_p = float(coint_result["cointegration_p"].iloc[0])

    # 8. Stationary flag: in-sample Engle-Granger classification at the
    #    conventional 0.05 significance level.  The project does not
    #    define a concrete threshold in the codebase; 0.05 is the
    #    conventional choice and is noted as such.
    stationary = bool(cointegration_p < _SIG_LEVEL)

    # 9. Build a deterministic warnings list, sorted alphabetically.
    warnings: list[str] = []
    if cointegration_p >= _SIG_LEVEL:
        warnings.append(
            "cointegration p-value not below conventional 0.05 significance level"
            " (no threshold defined)"
        )
    if half_life is None:
        warnings.append("half-life unavailable or spread not mean-reverting")
    if std == 0.0:
        warnings.append("zero spread variance")
    warnings = sorted(warnings)

    # 10. Build the result dictionary with native Python scalars in the
    #     required key order.
    return {
        "ticker_a": str(ticker_a),
        "ticker_b": str(ticker_b),
        "intercept": float(intercept),
        "hedge_ratio": float(hedge_ratio),
        "mean": mean,
        "std": std,
        "half_life": half_life,
        "cointegration_p": cointegration_p,
        "stationary": stationary,
        "warnings": warnings,
    }