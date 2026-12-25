"""Spread statistics utility for the M3 spread pipeline.

This module provides :func:`spread_statistics`, which computes the
arithmetic mean and the sample standard deviation of a spread series.

The spread series is expected to be a pandas Series of numeric values, for
example the output of
:func:`stock_pairs_trading.spread.spread.construct_spread`.

The function is deterministic, has no side effects, and never mutates the
input Series.

Usage
-----
::

    from stock_pairs_trading.spread.alignment import align_pair_prices
    from stock_pairs_trading.spread.regression import ols_regression
    from stock_pairs_trading.spread.spread import construct_spread
    from stock_pairs_trading.spread.statistics import spread_statistics

    spread = construct_spread(aligned, intercept, hedge_ratio)
    stats = spread_statistics(spread)
    mean, std = stats["mean"], stats["std"]
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["spread_statistics"]


def spread_statistics(spread: pd.Series) -> dict:
    """Compute the mean and sample standard deviation of a spread series.

    Parameters
    ----------
    spread:
        A pandas Series of numeric values representing the spread, e.g. the
        output of :func:`~stock_pairs_trading.spread.spread.construct_spread`.
        All values must be finite (no NaN, Inf, or -Inf).  The index is
        irrelevant for the calculations and is only used for input
        validation.  The input Series is never mutated.

    Returns
    -------
    dict
        A dictionary with exactly two keys:

        ``"mean"``
            The arithmetic mean of the spread values (a native Python
            ``float``).
        ``"std"``
            The sample standard deviation of the spread values with
            ``ddof=1`` (a native Python ``float``).  For a constant series
            the sample standard deviation is defined to be ``0.0``.

    Raises
    ------
    ValueError
        With a clear message when ``spread`` is not a pandas Series, when it
        is empty, when it contains fewer than two observations, when it
        contains non-numeric values, or when it contains NaN or infinite values.

    Notes
    -----
    The sample standard deviation is computed with Bessel's correction
    (``ddof=1``), i.e. it is an unbiased estimator of the variance under the
    usual assumptions.
    """

    # 1. Validate the input type.
    if not isinstance(spread, pd.Series):
        raise ValueError(f"spread must be a pandas Series, got {type(spread).__name__}.")

    # 2. Reject empty or too-short series.
    if len(spread) == 0:
        raise ValueError("spread is empty; at least two observations are required.")
    if len(spread) < 2:
        raise ValueError(
            "spread must contain at least two observations; "
            f"got {len(spread)} observation(s)."
        )

    # 3. Convert to a plain float64 numpy array and validate finiteness.
    values = pd.to_numeric(spread, errors="coerce")
    if values.isna().any():
        raise ValueError("spread must be numeric; NaN or non-numeric values found.")
    values = values.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("spread must be finite; NaN or infinite values found.")

    # 4. Compute mean and sample standard deviation (ddof=1).
    # For a zero-variance series, std is defined to be 0.0.
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1))

    # 5. Build the result dict with native Python floats.
    return {"mean": mean, "std": std}