import pandas as pd
import pytest
from stock_pairs_trading.signals import evaluate_signal_at_date


def build_pair_df(dates, price_b_vals, intercept=5.0, hedge_ratio=2.0, noise_dict=None):
    """Construct a DataFrame with two tickers A and B.
    `noise_dict` maps date (str) to noise added to price_a.
    """
    rows = []
    for date, price_b in zip(dates, price_b_vals):
        price_a = intercept + hedge_ratio * price_b
        if noise_dict and date in noise_dict:
            price_a += noise_dict[date]
        rows.append({"ticker": "AAA", "date": date, "adj_close": price_a})
        rows.append({"ticker": "BBB", "date": date, "adj_close": price_b})
    return pd.DataFrame(rows)


def test_insufficient_training_data():
    dates = pd.date_range("2020-01-01", periods=2).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11])
    # training_window=3 but only 2 aligned observations before as_of_date
    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-03", training_window=3)
    assert result["signal"] == "none"
    assert result["reason"] == "insufficient training data"
    for key in ("z_score", "mean", "std", "intercept", "hedge_ratio"):
        assert result[key] is None


def test_zero_variance():
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    # perfect linear relationship, no noise
    df = build_pair_df(dates, [10, 11, 12, 13, 14])
    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-06", training_window=4)
    assert result["signal"] == "none"
    assert result["reason"] == "zero spread variance"
    assert result["std"] == 0.0
    assert result["z_score"] is None
    for key in ("mean", "intercept", "hedge_ratio"):
        assert result[key] is not None



def test_signal_positive_z_score_entry():
    dates = pd.date_range("2020-01-01", periods=7).strftime("%Y-%m-%d").tolist()
    # Add small noise to training dates (first 4 dates) to create variance
    noise = {"2020-01-02": -0.1, "2020-01-03": 0.0, "2020-01-04": 0.1}
    df = build_pair_df(dates, [10, 11, 12, 13, 14, 15, 16], noise_dict=noise)
    # evaluation date 2020-01-07 with large positive residual (+3)
    df.loc[(df["ticker"] == "AAA") & (df["date"] == "2020-01-07"), "adj_close"] = (
        5 + 2 * 16 + 3
    )
    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-07", training_window=3, entry_z=2.0, exit_z=0.5)
    assert result["signal"] == "short_spread"
    assert result["reason"] == "z_score above entry threshold"
    assert result["z_score"] > 2.0


def test_signal_negative_z_score_entry():
    dates = pd.date_range("2020-01-01", periods=7).strftime("%Y-%m-%d").tolist()
    noise = {"2020-01-02": -0.1, "2020-01-03": 0.0, "2020-01-04": 0.1}
    df = build_pair_df(dates, [10, 11, 12, 13, 14, 15, 16], noise_dict=noise)
    # evaluation residual -3
    df.loc[(df["ticker"] == "AAA") & (df["date"] == "2020-01-07"), "adj_close"] = (
        5 + 2 * 16 - 3
    )
    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-07", training_window=3, entry_z=2.0, exit_z=0.5)
    assert result["signal"] == "long_spread"
    assert result["reason"] == "z_score above entry threshold"
    assert result["z_score"] < -2.0


def test_exit_zone():
    dates = pd.date_range("2020-01-01", periods=7).strftime("%Y-%m-%d").tolist()
    noise = {"2020-01-02": -0.1, "2020-01-03": 0.0, "2020-01-04": 0.1}
    df = build_pair_df(dates, [10, 11, 12, 13, 14, 15, 16], noise_dict=noise)
    # residual within exit band (0.3)
    df.loc[(df["ticker"] == "AAA") & (df["date"] == "2020-01-07"), "adj_close"] = (
        5 + 2 * 16 + 0.3
    )
    result = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-07", training_window=3, entry_z=2.0, exit_z=0.5)
    assert result["signal"] == "short_spread"
    assert result["reason"] == "z_score above entry threshold"


def test_no_mutation_of_input_df():
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13, 14])
    df_copy = df.copy()
    _ = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-06", training_window=3)
    pd.testing.assert_frame_equal(df, df_copy)


def test_look_ahead_bias_no_effect():
    dates = pd.date_range("2020-01-01", periods=7).strftime("%Y-%m-%d").tolist()
    noise = {"2020-01-02": -0.1, "2020-01-03": 0.0, "2020-01-04": 0.1}
    df = build_pair_df(dates, [10, 11, 12, 13, 14, 15, 16], noise_dict=noise)
    # evaluation residual +3
    df.loc[(df["ticker"] == "AAA") & (df["date"] == "2020-01-07"), "adj_close"] = (
        5 + 2 * 16 + 3
    )
    result1 = evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-07", training_window=3)
    # add a future observation (after as_of_date) that would otherwise bias if used
    future = pd.DataFrame([
        {"ticker": "AAA", "date": "2020-01-08", "adj_close": 5 + 2 * 17 + 10},
        {"ticker": "BBB", "date": "2020-01-08", "adj_close": 17},
    ])
    df_extended = pd.concat([df, future], ignore_index=True)
    result2 = evaluate_signal_at_date(df_extended, "AAA", "BBB", as_of_date="2020-01-07", training_window=3)
    assert result1 == result2


def test_invalid_thresholds_raise():
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13, 14])
    with pytest.raises(ValueError):
        evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-06", training_window=3, entry_z=0.5, exit_z=1.0)


def test_invalid_training_window_raise():
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13, 14])
    with pytest.raises(ValueError):
        evaluate_signal_at_date(df, "AAA", "BBB", as_of_date="2020-01-06", training_window=0)
