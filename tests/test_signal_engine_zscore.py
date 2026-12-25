import pandas as pd
import numpy as np
import pytest

from stock_pairs_trading.signals import evaluate_signal_at_date
from stock_pairs_trading.spread.alignment import align_pair_prices
from stock_pairs_trading.spread.model import fit_pair_spread


def build_pair_df(dates, price_b_vals, intercept=0.0, hedge_ratio=1.0, noise_dict=None):
    rows = []
    for date, price_b in zip(dates, price_b_vals):
        price_a = intercept + hedge_ratio * price_b
        if noise_dict and date in noise_dict:
            price_a += noise_dict[date]
        rows.append({"ticker": "AAA", "date": date, "adj_close": price_a})
        rows.append({"ticker": "BBB", "date": date, "adj_close": price_b})
    return pd.DataFrame(rows)


def test_standardized_z_score_correctness():
    # Synthetic pair with known linear relationship and small noise
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    price_b = [10, 11, 12, 13, 14]
    noise = {"2020-01-01": 0.1, "2020-01-02": -0.1, "2020-01-03": 0.0}
    df = build_pair_df(dates, price_b, intercept=0.0, hedge_ratio=1.0, noise_dict=noise)
    df["date"] = pd.to_datetime(df["date"])  # ensure datetime dtype

    as_of = "2020-01-04"
    training_window = 3
    entry_z = 2.0
    exit_z = 0.5

    # Fit model and compute expected statistics using the same logic as the implementation
    model_df = fit_pair_spread(df, "AAA", "BBB", as_of, training_window)
    row = model_df.iloc[0]
    intercept = float(row["intercept"])
    hedge_ratio = float(row["hedge_ratio"])
    aligned = align_pair_prices(df, "AAA", "BBB", as_of, training_window)
    residuals = aligned["price_a"] - (intercept + hedge_ratio * aligned["price_b"])
    mean = float(np.mean(residuals))
    std = float(np.std(residuals, ddof=1))
    # Evaluation spread for the as_of date
    price_a_eval = df[(df["ticker"] == "AAA") & (df["date"] == as_of)]["adj_close"].iloc[0]
    price_b_eval = df[(df["ticker"] == "BBB") & (df["date"] == as_of)]["adj_close"].iloc[0]
    eval_spread = price_a_eval - (intercept + hedge_ratio * price_b_eval)
    expected_z = (eval_spread - mean) / std

    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of, training_window, entry_z, exit_z)

    assert result["mean"] == pytest.approx(mean)
    assert result["std"] == pytest.approx(std)
    assert result["intercept"] == pytest.approx(intercept)
    assert result["hedge_ratio"] == pytest.approx(hedge_ratio)
    assert result["z_score"] == pytest.approx(expected_z)
    # Signal should be based on the expected_z and thresholds
    if abs(expected_z) >= entry_z:
        expected_signal = "short_spread" if expected_z > 0 else "long_spread"
    elif abs(expected_z) <= exit_z:
        expected_signal = "exit_zone"
    else:
        expected_signal = "none"
    assert result["signal"] == expected_signal
