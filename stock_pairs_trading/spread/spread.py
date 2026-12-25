"""Spread construction utility for the M3 spread pipeline.

This module provides :func:`construct_spread`, which builds the spread
series from an aligned price DataFrame together with regression coefficients.

The spread definition matches the M2 cointegration orientation:

    spread = price_a - (intercept + hedge_ratio * price_b)

where ``intercept`` and ``hedge_ratio`` are the OLS regression parameters of
``price_a`` on ``price_b`` (as returned by
:func:`stock_pairs_trading.spread.regression.ols_regression`).

The function is deterministic, has no side effects, and never mutates the
input DataFrame.

Usage
-----
::

    from stock_pairs_trading.spread.alignment import align_pair_prices
    from stock_pairs_trading.spread.regression import ols_regression
    from stock_pairs_trading.spread.spread import construct_spread

    aligned = align_pair_prices(pair_df, "KO", "PEP",
                                 as_of_date="2024-06-01", window=30)
    intercept, hedge_ratio = ols_regression(aligned)
    spread = construct_spread(aligned, intercept, hedge_ratio)
"""

from __future__ import annotations

import numbers

import numpy as np
import pandas as pd

__all__ = ["construct_spread"]

_REQUIRED_COLUMNS = ("date", "price_a", "price_b")


def _validate_coefficient(name: str, value) -> float:
    """Validate that ``value`` is a finite real number and return it as float.

    Booleans are explicitly rejected; only ``int`` and ``float`` values are
    accepted.
    """

    if isinstance(value, bool) or not isinstance(value, numbers.Number):
        raise ValueError(
            f"{name} must be a finite real number (int or float), got {type(value).__name__}."
        )
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number; got {value!r}.")
    return value


def _validate_price_column(name: str, series: pd.Series) -> np.ndarray:
    """Validate a price column is numeric, finite and strictly positive.

    Returns the underlying float64 numpy array.
    """

    converted = pd.to_numeric(series, errors="coerce")
    if converted.isna().any():
        raise ValueError(
            f"{name} must be numeric; NaN or non-numeric values found."
        )
    values = converted.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{name} must be finite; NaN or infinite values found."
        )
    if (values <= 0).any():
        raise ValueError(
            f"{name} must be strictly greater than 0; non-positive values found."
        )
    return values


def construct_spread(
    aligned: pd.DataFrame,
    intercept: float,
    hedge_ratio: float,
) -> pd.Series:
    """Build the spread series from aligned prices and OLS coefficients.

    The spread is computed as

    ``spread = price_a - (intercept + hedge_ratio * price_b)``

    matching the M2 cointegration orientation (regression of ``price_a`` on
    ``price_b``).

    Parameters
    ----------
    aligned:
        A pandas DataFrame with at least the columns ``date``
        (``datetime64[ns]``), ``price_a`` and ``price_b``.  All price
        values must be finite and strictly positive.  The input DataFrame
        is never mutated and the chronological order of its rows is
        preserved.
    intercept:
        OLS intercept coefficient (finite ``int`` or ``float``; bools
        rejected).
    hedge_ratio:
        OLS hedge ratio (slope, finite ``int`` or ``float``; bools
        rejected).

    Returns
    -------
    pd.Series
        Spread series indexed by ``date`` (``datetime64[ns]``) with float
        dtype, in the same chronological order as ``aligned``.

    Raises
    ------
    ValueError
        With a clear message when ``aligned`` is not a DataFrame, when
        required columns are missing, when ``aligned`` is empty, when
        ``aligned`` contains duplicate dates, when price values are
        non-finite or non-positive, or when ``intercept`` or ``hedge_ratio``
        are non-numeric, non-finite or bools, or when the resulting spread
        would contain NaN or infinite values.
    """

    # 1. Validate the aligned DataFrame type.
    if not isinstance(aligned, pd.DataFrame):
        raise ValueError(f"aligned must be a pandas DataFrame, got {type(aligned).__name__}.")

    # 2. Validate required columns.
    missing_columns = [c for c in _REQUIRED_COLUMNS if c not in aligned.columns]
    if missing_columns:
        raise ValueError(
            f"aligned is missing required column(s): {', '.join(missing_columns)}."
        )

    # 3. Reject empty input.
    if len(aligned) == 0:
        raise ValueError("aligned is empty; at least one observation is required.")

    # 4. Validate dates.
    if not isinstance(aligned["date"].dtype, pd.DatetimeTZDtype) and not np.issubdtype(
        aligned["date"].dtype, np.datetime64
    ):
        raise ValueError(
            f"aligned['date'] must be a datetime dtype, got {aligned['date'].dtype}."
        )
    if aligned["date"].duplicated().any():
        raise ValueError(
            "aligned contains duplicate dates; each date must appear exactly once."
        )

    # 5. Validate price columns: finite and strictly positive.
    price_a = _validate_price_column("price_a", aligned["price_a"])
    price_b = _validate_price_column("price_b", aligned["price_b"])

    # 6. Validate regression coefficients.
    intercept = _validate_coefficient("intercept", intercept)
    hedge_ratio = _validate_coefficient("hedge_ratio", hedge_ratio)

    # 7. Compute the spread in the M2 orientation.
    spread_values = price_a - (intercept + hedge_ratio * price_b)
    if not np.all(np.isfinite(spread_values)):
        raise ValueError(
            "spread contains NaN or infinite values; cannot construct a valid spread."
        )

    # 8. Build the result: indexed by date, preserving the input order.
    spread = pd.Series(
        spread_values,
        index=aligned["date"].astype("datetime64[ns]").to_numpy(),
        name=None,
        dtype=float,
    )
    spread.index.name = "date"
    return spread