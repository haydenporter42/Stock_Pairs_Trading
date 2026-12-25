"""OLS regression utility for the M3 spread pipeline.

This module provides :func:`ols_regression`, which performs an ordinary
least squares regression (with intercept) of ``price_a`` on ``price_b``.

The regression orientation matches the M2 cointegration module: the model is

    price_a = intercept + hedge_ratio * price_b

where ``hedge_ratio`` is the OLS slope and ``intercept`` is the intercept.

The original DataFrame is never mutated.

Usage
-----
::

    from stock_pairs_trading.spread.regression import ols_regression

    intercept, hedge_ratio = ols_regression(aligned_df)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["ols_regression"]

_REQUIRED_COLUMNS = ("date", "price_a", "price_b")


def ols_regression(aligned: "pd.DataFrame"):
    """Perform OLS regression of ``price_a`` on ``price_b`` with intercept.

    Parameters
    ----------
    aligned:
        A pandas DataFrame with at least the columns ``date``, ``price_a``
        and ``price_b``.  ``price_a`` and ``price_b`` must be numeric,
        finite and strictly positive.  The original DataFrame is never
        mutated.

    Returns
    -------
    tuple
        ``(intercept, hedge_ratio)`` as Python floats, where
        ``price_a = intercept + hedge_ratio * price_b``.

    Raises
    ------
    ValueError
        With a clear message when inputs are invalid, when required
        columns are missing, when fewer than two observations are
        available, or when either price series is constant (zero variance).
    """

    # 1. Validate input type.
    if not isinstance(aligned, pd.DataFrame):
        raise ValueError(f"aligned must be a pandas DataFrame, got {type(aligned).__name__}.")

    # 2. Validate required columns.
    missing_columns = [c for c in _REQUIRED_COLUMNS if c not in aligned.columns]
    if missing_columns:
        raise ValueError(
            f"aligned is missing required column(s): {', '.join(missing_columns)}."
        )

    # 3. Require at least two observations (a regression needs at least two points).
    if len(aligned) < 2:
        raise ValueError(f"at least 2 observations are required, got {len(aligned)}.")

    # 4. Validate that price_a and price_b are finite, numeric and > 0.
    price_a = aligned["price_a"].to_numpy(dtype=float)
    price_b = aligned["price_b"].to_numpy(dtype=float)

    if not np.all(np.isfinite(price_a)) or not np.all(np.isfinite(price_b)):
        raise ValueError(
            "price_a and price_b must contain finite values; NaN or infinite values found."
        )

    if (price_a <= 0).any() or (price_b <= 0).any():
        raise ValueError(
            "price_a and price_b must be strictly greater than 0; non-positive values found."
        )

    # 5. Detect constant series (zero variance) — makes the OLS slope undefined.
    if np.var(price_a) == 0.0:
        raise ValueError("constant price series for price_a makes regression undefined (zero variance).")
    if np.var(price_b) == 0.0:
        raise ValueError("constant price series for price_b makes regression undefined (zero variance).")

    # 6. Perform OLS regression using numpy.linalg.lstsq with intercept,
    #    matching the M2 orientation: price_a = intercept + hedge_ratio * price_b.
    X = np.column_stack((np.ones(len(price_b)), price_b))
    try:
        coefficients, _, _, _ = np.linalg.lstsq(X, price_a, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"OLS regression failed: {exc}.") from exc

    intercept, hedge_ratio = coefficients
    return float(intercept), float(hedge_ratio)