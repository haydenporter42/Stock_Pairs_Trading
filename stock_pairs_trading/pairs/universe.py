"""Universe selector for the M2 pair-screening pipeline.

This module provides a thin validation layer that checks a user-provided
list of ticker symbols before it enters the pair-screening pipeline.
Validation only: it ensures the list is a non-empty list of non-empty
strings. The list itself is returned unchanged (same order, same values),
so downstream code can rely on a simple, predictable universe of
tickers.

Usage
-----
::

    from stock_pairs_trading.pairs.universe import select_current_universe

    tickers = select_current_universe(["KO", "PEP", "PG"])
"""

from __future__ import annotations

from typing import List


def select_current_universe(tickers: List[str]) -> List[str]:
    """Validate a list of ticker symbols and return it unchanged.

    Parameters
    ----------
    tickers:
        List of ticker symbols (e.g. ``["KO", "PEP"]``). Must be a list
        containing only non-empty strings.

    Returns
    -------
    list
        The input list of tickers, unchanged (order preserved).

    Raises
    ------
    ValueError
        If ``tickers`` is not a list, or is an empty list, or contains any
        element that is not a string or is an empty string.
    """

    if not isinstance(tickers, list):
        raise ValueError(
            f"tickers must be a list, got {type(tickers).__name__!s}."
        )

    if len(tickers) == 0:
        raise ValueError("tickers list is empty; provide at least one ticker symbol.")

    for i, ticker in enumerate(tickers):
        if not isinstance(ticker, str):
            raise ValueError(
                f"tickers[{i}] must be a string, got {type(ticker).__name__!s}."
            )
        if ticker == "":
            raise ValueError(
                f"tickers[{i}] is an empty string; provide a valid ticker symbol."
            )

    return tickers