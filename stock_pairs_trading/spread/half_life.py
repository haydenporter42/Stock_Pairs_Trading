"""Mean-reversion half-life utility for the M3 spread pipeline.

This module provides :func:`estimate_half_life`, which estimates the
expected number of periods until a mean-reverting spread reverts half
way toward its mean.

The estimator is the classical half-life estimator based on an AR(1)
representation of the spread.  The first difference of the spread,

    delta_s_t = s_t - s_{t-1},

is regressed by OLS (without intercept) on the lagged spread
s_{t-1}:

    delta_s_t = lambda * s_{t-1} + epsilon_t.

The OLS coefficient ``lambda`` is interpreted as the speed of adjustment.
The implied AR(1) coefficient is ``phi = 1 + lambda``.  Under
``-1 < phi < 1`` the spread is mean-reverting and its half-life is

    half_life = -ln(2) / lambda.

Outside that stability region (``phi >= 1`` non-reverting or trending,
``phi <= -1`` oscillatory-unstable) or when ``lambda == 0`` the half-life
is undefined and :func:`estimate_half_life` returns ``None``.

The function is deterministic, has no side effects, and never mutates the
input Series.

Usage
-----
::

    from stock_pairs_trading.spread.alignment import align_pair_prices
    from stock_pairs_trading.spread.regression import ols_regression
    from stock_pairs_trading.spread.spread import construct_spread
    from stock_pairs_trading.spread.half_life import estimate_half_life

    spread = construct_spread(aligned, intercept, hedge_ratio)
    half_life = estimate_half_life(spread)
    if half_life is not None:
        print(f"Mean-reverting with half-life of {half_life:.2f} periods.")
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["estimate_half_life"]


def estimate_half_life(spread: pd.Series) -> float | None:
    """Estimate the mean-reversion half-life of a spread series.

    The spread is modelled as an AR(1) process.  The first difference
    ``delta_s_t = s_t - s_{t-1}`` is regressed on the lagged spread
    ``s_{t-1}`` by OLS without intercept, yielding the coefficient
    ``lambda``.  The implied AR(1) coefficient is ``phi = 1 + lambda``.

    Parameters
    ----------
    spread:
        A pandas Series of numeric values representing the spread, e.g.
        the output of
        :func:`~stock_pairs_trading.spread.spread.construct_spread`.
        All values must be finite (no NaN, Inf, or -Inf).  The index is
        irrelevant for the calculations; the chronological order of
        observations is used as given.  The input Series is never
        mutated.

    Returns
    -------
    float or None
        The half-life of the spread in periods, i.e. the expected
        number of periods until the spread closes half of its
        distance to the mean, computed as ``-np.log(2) / lambda`` and
        returned as a native Python ``float``.

        Returns ``None`` when the half-life is undefined:

        * ``lambda == 0`` (no mean reversion in the regression sense), or
        * the implied AR(1) coefficient ``phi`` is outside the open
          interval ``(-1, 1)``, i.e. ``phi >= 1`` (non-mean-reverting or
          trending) or ``phi <= -1`` (oscillatory-unstable), or
        * the spread has zero variance (constant spread, e.g. all
          values identical), for which the half-life is not defined.

    Raises
    ------
    ValueError
        With a clear message when ``spread`` is not a pandas Series, when
        it is empty, when it contains fewer than two observations, when
        it contains non-numeric values, or when it contains NaN or infinite
        values.

    Notes
    -----
    * The regression is fitted with ``np.linalg.lstsq`` and ``rcond=None``,
      so the result is deterministic.
    * Half-life interpretation is only meaningful for stationary,
      mean-reverting spreads; for ``lambda > 0`` or ``phi`` outside
      ``(-1, 1)`` the spread diverges and a finite half-life does not
      exist.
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
    converted = pd.to_numeric(spread, errors="coerce")
    if converted.isna().any():
        raise ValueError("spread must be numeric; NaN or non-numeric values found.")
    values = converted.to_numpy(dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("spread must be finite; NaN or infinite values found.")

    # 4. Explicitly reject constant / zero-variance spreads.
    if np.var(values) == 0.0:
        return None

    # 5. First differences and lagged spread, aligned to common indices.
    diff = spread.diff().iloc[1:].to_numpy(dtype=float)
    lagged = spread.iloc[:-1].to_numpy(dtype=float)

    # 6. OLS regression of diff on lagged spread without intercept.
    X = lagged.reshape(-1, 1)
    result = np.linalg.lstsq(X, diff, rcond=None)
    lam = float(result[0][0])

    # 7. Implied AR(1) coefficient and mean-reversion validity check.
    phi = 1.0 + lam
    if lam == 0.0:
        return None
    if not (-1.0 < phi < 1.0):
        return None

    # 8. Half-life as a native Python float.
    return float(-np.log(2.0) / lam)