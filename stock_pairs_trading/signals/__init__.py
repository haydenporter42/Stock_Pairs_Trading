from fractions import Fraction

import pandas as pd
import numpy as np
from stock_pairs_trading.spread.alignment import align_pair_prices


def _is_exact_perfect_fit(aligned: pd.DataFrame) -> bool:
    """Return True when all training points lie exactly on one straight line.

    The check is performed in exact rational arithmetic on the underlying
    binary64 values, so a perfectly linear dataset is detected regardless of
    the floating-point rounding introduced by the OLS coefficients.  No
    arbitrary tolerance is involved.
    """
    pa = [Fraction(v) for v in aligned["price_a"].tolist()]
    pb = [Fraction(v) for v in aligned["price_b"].tolist()]
    n = len(pa)
    for i in range(1, n):
        for j in range(1, n):
            if (pa[i] - pa[0]) * (pb[j] - pb[0]) != (pa[j] - pa[0]) * (pb[i] - pb[0]):
                return False
    return True


def evaluate_signal_at_date(pair_df, ticker_a, ticker_b, as_of_date, training_window, entry_z=2.0, exit_z=0.5):
    """Evaluate a trading signal for a pair on a given date, returning a standardized z-score.

    The function uses a rolling training window of ``training_window`` most recent
    aligned observations *strictly before* ``as_of_date`` to fit the spread model
    via :func:`stock_pairs_trading.spread.model.fit_pair_spread`.  The evaluation
    observation (the row(s) with ``date == as_of_date``) is **not** used for
    training.

    Parameters
    ----------
    pair_df : pandas.DataFrame
        Data containing price information. Must contain columns ``ticker``,
        ``date`` and ``adj_close``.
    ticker_a, ticker_b : str
        Ticker symbols for the pair.
    as_of_date : str
        ISO‑8601 date string (``YYYY-MM-DD``) on which the signal is evaluated.
    training_window : int
        Positive integer specifying the number of most recent aligned
        observations used for training.
    entry_z, exit_z : float
        Positive thresholds with ``entry_z > exit_z``.  ``entry_z`` is the
        absolute z‑score at which an entry signal is generated; ``exit_z`` is the
        absolute z‑score at which an exit signal is generated.

    Returns
    -------
    dict
        ``{"signal": str, "z_score": float|None, "mean": float|None,
        "std": float|None, "intercept": float|None,
        "hedge_ratio": float|None, "reason": str}``
        # Note: ``z_score`` is a standardized score using the sample standard deviation (ddof=1).
    """

    

    # ------------------------------------------------------------------
    # 1. Input validation
    # ------------------------------------------------------------------
    required_cols = ("ticker", "date", "adj_close")
    if not isinstance(pair_df, pd.DataFrame):
        raise ValueError(f"pair_df must be a pandas DataFrame, got {type(pair_df).__name__}.")
    missing = [c for c in required_cols if c not in pair_df.columns]
    if missing:
        raise ValueError(
            f"pair_df is missing required column(s): {', '.join(missing)}."
        )

    def _validate_ticker(ticker, name):
        if not isinstance(ticker, str):
            raise ValueError(f"{name} must be a string, got {type(ticker).__name__}.")
        if not ticker.strip():
            raise ValueError(f"{name} must be a non-empty ticker symbol.")
        return ticker

    ticker_a = _validate_ticker(ticker_a, "ticker_a")
    ticker_b = _validate_ticker(ticker_b, "ticker_b")

    if not isinstance(as_of_date, str):
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {type(as_of_date).__name__}."
        )
    try:
        as_of_ts = pd.Timestamp(as_of_date)
    except Exception as exc:
        raise ValueError(
            f"as_of_date must be a valid date string in 'YYYY-MM-DD' format, got {as_of_date!r}."
        ) from exc

    if isinstance(training_window, bool) or not isinstance(training_window, int):
        raise ValueError(
            f"training_window must be a positive integer, got {type(training_window).__name__}."
        )
    if training_window < 1:
        raise ValueError(
            f"training_window must be a positive integer, got {training_window}."
        )

    for name, val in (("entry_z", entry_z), ("exit_z", exit_z)):
        if not isinstance(val, (int, float)):
            raise ValueError(f"{name} must be a positive float, got {type(val).__name__}.")
        if val <= 0:
            raise ValueError(f"{name} must be a positive float, got {val}.")
    if entry_z <= exit_z:
        raise ValueError(
            f"entry_z must be greater than exit_z; got entry_z={entry_z}, exit_z={exit_z}."
        )

    # Align training data strictly before as_of_date (may raise if insufficient rows)
    try:
        aligned = align_pair_prices(pair_df, ticker_a, ticker_b, as_of_date, training_window)
    except ValueError:
        # Insufficient training data – return consistent response
        return {
            "signal": "none",
            "z_score": None,
            "mean": None,
            "std": None,
            "intercept": None,
            "hedge_ratio": None,
            "reason": "insufficient training data",
        }
    from stock_pairs_trading.spread.regression import ols_regression

    # Compute regression coefficients (intercept, hedge_ratio) via M3 OLS regression
    intercept, hedge_ratio = ols_regression(aligned)

    # Compute regression-adjusted residuals: price_a - (intercept + hedge_ratio * price_b)
    residuals = aligned["price_a"] - (intercept + hedge_ratio * aligned["price_b"])
    mean = float(np.mean(residuals))
    std = float(np.std(residuals, ddof=1))

    # Detect zero or invalid spread variance.  A perfect linear fit has true
    # residual variance exactly zero, but the OLS coefficients are
    # floating-point approximations, so the computed std carries ~1e-15
    # rounding noise instead of exact zero.  Detect exact collinearity in
    # rational arithmetic (no arbitrary tolerance) and report the exact value.
    if _is_exact_perfect_fit(aligned):
        return {
            "signal": "none",
            "z_score": None,
            "mean": 0.0,
            "std": 0.0,
            "intercept": intercept,
            "hedge_ratio": hedge_ratio,
            "reason": "zero spread variance",
        }
    if not np.isfinite(std) or std == 0.0:
        return {
            "signal": "none",
            "z_score": None,
            "mean": mean,
            "std": 0.0,
            "intercept": intercept,
            "hedge_ratio": hedge_ratio,
            "reason": "zero spread variance",
        }




    # ------------------------------------------------------------------
    # Evaluation observation (row for as_of_date, not used for training)
    eval_mask = pair_df[pair_df["date"] == as_of_date]
    try:
        price_a = float(eval_mask.loc[eval_mask["ticker"] == ticker_a, "adj_close"].iloc[0])
    except Exception:
        raise ValueError(
            f"Evaluation price for ticker_a '{ticker_a}' on {as_of_date!r} is missing."
        )
    try:
        price_b = float(eval_mask.loc[eval_mask["ticker"] == ticker_b, "adj_close"].iloc[0])
    except Exception:
        raise ValueError(
            f"Evaluation price for ticker_b '{ticker_b}' on {as_of_date!r} is missing."
        )
    # Compute the residual evaluation spread using regression‑adjusted formula
    eval_spread = price_a - (intercept + hedge_ratio * price_b)


    # Compute z_score using sample standard deviation
    z_score = (eval_spread - mean) / std

    # ------------------------------------------------------------------
    # 5. Determine signal based on thresholds
    # ------------------------------------------------------------------
    if z_score >= entry_z:
        signal = "short_spread"
        reason = "z_score above entry threshold"
    elif z_score <= -entry_z:
        signal = "long_spread"
        reason = "z_score above entry threshold"
    elif abs(z_score) <= exit_z:
        signal = "exit_zone"
        reason = "z_score within exit band"
    else:
        signal = "none"
        reason = "z_score between entry and exit thresholds"

    return {
        "signal": signal,
        "z_score": float(z_score),
        "mean": mean,
        "std": std,
        "intercept": intercept,
        "hedge_ratio": hedge_ratio,
        "reason": reason,
    }

def evaluate_signal_series(
    pair_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    start_date: str,
    end_date: str,
    training_window: int,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> pd.DataFrame:
    """Evaluate a pair over a chronological date range.

    The function evaluates only those dates ``d`` where ``start_date <= d < end_date``
    **and** the input ``pair_df`` contains rows for **both** ``ticker_a`` and ``ticker_b``
    with ``date == d``.  For each such date the function calls
    :func:`evaluate_signal_at_date`.  Dates lacking data for either ticker are skipped
    (they do not appear in the output DataFrame).  This behavior differs from the
    previous implementation which iterated over every calendar day.

    The returned :class:`pandas.DataFrame` contains one row per evaluated date with
    columns ``date``, ``signal``, ``z_score``, ``mean``, ``std``, ``intercept``,
    ``hedge_ratio`` and ``reason``.

    Input validation mirrors :func:`evaluate_signal_at_date` and adds checks for
    the ``start_date``/``end_date`` arguments.  The original ``pair_df`` is never
    mutated.
    """


    # Validate start and end dates (string ISO‑8601)
    for name, val in (("start_date", start_date), ("end_date", end_date)):
        if not isinstance(val, str):
            raise ValueError(
                f"{name} must be a valid date string in 'YYYY-MM-DD' format, got {type(val).__name__}."
            )
        try:
            pd.to_datetime(val, format="%Y-%m-%d")
        except Exception as exc:
            raise ValueError(
                f"{name} must be a valid date string in 'YYYY-MM-DD' format, got {val!r}."
            ) from exc

    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    if start_ts == end_ts:
        # Empty range – return empty DataFrame with the proper schema
        columns = ["date", "signal", "z_score", "mean", "std", "intercept", "hedge_ratio", "reason"]
        return pd.DataFrame(columns=columns)
    if start_ts > end_ts:
        raise ValueError("start_date must be earlier than end_date")

    # Determine dates where both tickers have data within the range
    df_dates = pd.to_datetime(pair_df["date"])
    mask_a = pair_df["ticker"] == ticker_a
    mask_b = pair_df["ticker"] == ticker_b
    dates_a = set(df_dates[mask_a][(df_dates[mask_a] >= start_ts) & (df_dates[mask_a] < end_ts)])
    dates_b = set(df_dates[mask_b][(df_dates[mask_b] >= start_ts) & (df_dates[mask_b] < end_ts)])
    common_dates = sorted(dates_a.intersection(dates_b))
    all_dates = set(df_dates[(df_dates >= start_ts) & (df_dates < end_ts)])
    # Check for missing evaluation prices on dates with sufficient training data
    missing_dates = all_dates - set(common_dates)
    for md in missing_dates:
        # Count prior dates (strictly before md) that are in common_dates
        prior = [d for d in common_dates if d < md]
        if len(prior) >= training_window:
            raise ValueError("Missing price data for one of the tickers within the requested date range.")
    if not common_dates:
        # No dates with both tickers – return empty DataFrame with schema
        columns = ["date", "signal", "z_score", "mean", "std", "intercept", "hedge_ratio", "reason"]
        return pd.DataFrame(columns=columns)
    rows = []
    for dt in common_dates:
        as_of_str = dt.strftime("%Y-%m-%d")
        result = evaluate_signal_at_date(
            pair_df,
            ticker_a,
            ticker_b,
            as_of_str,
            training_window,
            entry_z,
            exit_z,
        )
        row = {"date": dt}
        row.update(result)
        rows.append(row)

    df = pd.DataFrame(
        rows,
        columns=[
            "date",
            "signal",
            "z_score",
            "mean",
            "std",
            "intercept",
            "hedge_ratio",
            "reason",
        ],
        dtype=object,
    )
    # Ensure the date column retains datetime dtype
    df["date"] = pd.to_datetime(df["date"])
    # Convert NaN values (from None) back to None for consistency with evaluate_signal_at_date output
    df = df.where(pd.notnull(df), None)
    # Ensure any NaN values become None for consistency with the single‑date function
    df = df.apply(lambda s: s.where(pd.notnull(s), None))
    return df

__all__ = ["evaluate_signal_at_date", "evaluate_signal_series"]
