import pandas as pd
import pytest
from stock_pairs_trading.signals import evaluate_signal_at_date


def build_pair_df(dates, price_b_vals, intercept=0.0, hedge_ratio=1.0, noise_dict=None):
    """Utility to construct a simple pair DataFrame.

    price_a = intercept + hedge_ratio * price_b + noise (if provided)
    """
    rows = []
    for date, price_b in zip(dates, price_b_vals):
        price_a = intercept + hedge_ratio * price_b
        if noise_dict and date in noise_dict:
            price_a += noise_dict[date]
        rows.append({"ticker": "AAA", "date": date, "adj_close": price_a})
        rows.append({"ticker": "BBB", "date": date, "adj_close": price_b})
    return pd.DataFrame(rows)


def test_standardized_z_score_correctness():
    # Training uses 4 non-collinear points (3 points are always perfectly
    # fitted by a 2-parameter OLS, giving zero residual variance, which is a
    # different case entirely).
    #
    # Truth: price_a = price_b + noise, price_b = 10, 11, 12, 13, 14
    # Training noise (first 4 dates): -1, 0, 1, 0
    # OLS on the 4 training points: slope = 7/5 = 1.4, intercept = 11.5 - 1.4*11.5 = -4.6
    # Fitted residuals: [-0.4, 0.2, 0.8, -0.6]
    #   mean = 0.0, sample variance (ddof=1) = (0.16+0.04+0.64+0.36)/3 = 0.4
    #   std  = sqrt(0.4)
    # Evaluation: price_b = 14, price_a = 16  ->  residual = 16 - (-4.6 + 1.4*14) = 16 - 15.0 = 1.0
    #   z = (1.0 - 0.0) / sqrt(0.4) = sqrt(2.5)
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    price_b_vals = [10, 11, 12, 13, 14]
    noise = {
        dates[0]: -1.0,
        dates[1]: 0.0,
        dates[2]: 1.0,
        dates[3]: 0.0,
    }
    df = build_pair_df(dates, price_b_vals, intercept=0.0, hedge_ratio=1.0, noise_dict=noise)
    # Evaluation on fifth date: price_a = 16 = price_b + 2 (on the true line price_a = price_b)
    eval_date = dates[4]
    df.loc[(df["ticker"] == "AAA") & (df["date"] == eval_date), "adj_close"] = (
        price_b_vals[4] + 2.0
    )
    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date=eval_date, training_window=4)
    expected_mean = 0.0
    expected_std = (2.0 ** 0.5) / (5.0 ** 0.5)  # sqrt(0.4)
    expected_z = 1.0 / expected_std  # sqrt(2.5)
    assert result["mean"] == pytest.approx(expected_mean, abs=1e-9)
    assert result["std"] == pytest.approx(expected_std, rel=1e-5)
    assert result["z_score"] == pytest.approx(expected_z, rel=1e-5)


def test_entry_threshold_boundary():
    # Training uses 4 non-collinear points so the fitted spread has genuine
    # (non-zero) variance.  The evaluation observation is constructed on the
    # *fitted* line -- price_a = intercept + hedge_ratio * price_b + residual --
    # so that its regression-adjusted residual is exactly the target value.
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    price_b_vals = [10, 11, 12, 13, 14]
    noise = {dates[0]: -0.1, dates[1]: 0.0, dates[2]: 0.1, dates[3]: -0.1}
    df = build_pair_df(dates, price_b_vals, noise_dict=noise)
    entry_z = 2.0
    exit_z = 0.5
    eval_date = dates[4]
    # Preliminary call to obtain the fitted statistics for the evaluation setup
    prelim = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date=eval_date, training_window=4, entry_z=entry_z, exit_z=exit_z)
    std = prelim["std"]
    mean = prelim["mean"]
    intercept = prelim["intercept"]
    hedge_ratio = prelim["hedge_ratio"]
    assert std > 0.0  # training data must not be perfectly linear
    pb_eval = price_b_vals[4]

    def run_with_residual(residual):
        df.loc[(df["ticker"] == "AAA") & (df["date"] == eval_date), "adj_close"] = (
            intercept + hedge_ratio * pb_eval + residual
        )
        return evaluate_signal_at_date(df, "AAA", "BBB", as_of_date=eval_date, training_window=4, entry_z=entry_z, exit_z=exit_z)

    # At (a hair above, for float safety) the entry threshold: z >= entry_z
    result_at = run_with_residual((entry_z + 1e-6) * std + mean)
    assert result_at["signal"] == "short_spread"
    # Just below entry threshold (above the exit band): not an entry signal
    result_below = run_with_residual((entry_z - 0.01) * std + mean)
    assert result_below["signal"] != "short_spread"
    # Clearly above the entry threshold: entry signal
    result_above = run_with_residual((entry_z + 0.01) * std + mean)
    assert result_above["signal"] == "short_spread"


def test_exit_threshold_boundary():
    # Same fixture discipline as test_entry_threshold_boundary: 4 non-collinear
    # training points, evaluation constructed on the fitted line.
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    price_b_vals = [10, 11, 12, 13, 14]
    noise = {dates[0]: -0.1, dates[1]: 0.0, dates[2]: 0.1, dates[3]: -0.1}
    df = build_pair_df(dates, price_b_vals, noise_dict=noise)
    entry_z = 2.0
    exit_z = 0.5
    eval_date = dates[4]
    prelim = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date=eval_date, training_window=4, entry_z=entry_z, exit_z=exit_z)
    std = prelim["std"]
    mean = prelim["mean"]
    intercept = prelim["intercept"]
    hedge_ratio = prelim["hedge_ratio"]
    assert std > 0.0  # training data must not be perfectly linear
    pb_eval = price_b_vals[4]

    def run_with_residual(residual):
        df.loc[(df["ticker"] == "AAA") & (df["date"] == eval_date), "adj_close"] = (
            intercept + hedge_ratio * pb_eval + residual
        )
        return evaluate_signal_at_date(df, "AAA", "BBB", as_of_date=eval_date, training_window=4, entry_z=entry_z, exit_z=exit_z)

    # At (a hair below, for float safety) the exit threshold: |z| <= exit_z
    result_at = run_with_residual((exit_z - 1e-6) * std + mean)
    assert result_at["signal"] == "exit_zone"
    # Just inside the exit zone (slightly less than exit_z)
    result_inside = run_with_residual((exit_z - 0.01) * std + mean)
    assert result_inside["signal"] == "exit_zone"
    # Just outside the exit zone (slightly above exit_z): not an exit zone
    result_outside = run_with_residual((exit_z + 0.01) * std + mean)
    # Will be "none" (between exit and entry thresholds)
    assert result_outside["signal"] != "exit_zone"
