import pandas as pd
import pytest
from stock_pairs_trading.signals import evaluate_signal_at_date, evaluate_signal_series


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


def test_series_date_range_and_row_count():
    dates = pd.date_range("2020-01-01", periods=5).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13, 14])
    series = evaluate_signal_series(df, "AAA", "BBB", "2020-01-02", "2020-01-05", training_window=2)
    # Expected dates: 2020-01-02, 2020-01-03, 2020-01-04 (end exclusive)
    expected_dates = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-04"])
    assert len(series) == 3
    pd.testing.assert_series_equal(series["date"], pd.Series(expected_dates), check_names=False)


def test_series_matches_individual_calls():
    dates = pd.date_range("2020-01-01", periods=4).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13])
    series = evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=2)
    for idx, row in series.iterrows():
        as_of = row["date"].strftime("%Y-%m-%d")
        single = evaluate_signal_at_date(df, "AAA", "BBB", as_of, training_window=2)
        for key in ["signal", "z_score", "mean", "std", "intercept", "hedge_ratio", "reason"]:
            assert row[key] == single[key]


def test_insufficient_training_data_in_series():
    dates = pd.date_range("2020-01-01", periods=2).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11])
    series = evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-03", training_window=3)
    # First date has insufficient training, second date also insufficient
    for _, row in series.iterrows():
        assert row["signal"] == "none"
        assert row["reason"] == "insufficient training data"


def test_missing_evaluation_price_raises():
    dates = pd.date_range("2020-01-01", periods=3).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12])
    # Remove AAA price for 2020-01-02
    df = df[~((df["ticker"] == "AAA") & (df["date"] == "2020-01-02"))]
    # Use training_window=1 so that training data is sufficient and the missing price triggers ValueError
    with pytest.raises(ValueError):
        evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=1)


def test_empty_range_returns_empty_df():
    dates = pd.date_range("2020-01-01", periods=3).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12])
    series = evaluate_signal_series(df, "AAA", "BBB", "2020-01-02", "2020-01-02", training_window=2)
    assert series.empty
    expected_cols = ["date", "signal", "z_score", "mean", "std", "intercept", "hedge_ratio", "reason"]
    assert list(series.columns) == expected_cols


def test_input_validation_errors():
    dates = pd.date_range("2020-01-01", periods=3).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12])
    # bad start date format
    with pytest.raises(ValueError):
        evaluate_signal_series(df, "AAA", "BBB", "2020/01/01", "2020-01-03", training_window=2)
    # start >= end
    with pytest.raises(ValueError):
        evaluate_signal_series(df, "AAA", "BBB", "2020-01-03", "2020-01-02", training_window=2)
    # non‑positive training window
    with pytest.raises(ValueError):
        evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-03", training_window=0)
    # invalid thresholds
    with pytest.raises(ValueError):
        evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-03", training_window=2, entry_z=0.5, exit_z=1.0)


def test_no_mutation_of_input_df():
    dates = pd.date_range("2020-01-01", periods=4).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13])
    df_copy = df.copy()
    _ = evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=2)
    pd.testing.assert_frame_equal(df, df_copy)


def test_future_data_invariance():
    dates = pd.date_range("2020-01-01", periods=4).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13])
    series = evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=2)
    # Append future rows after end_date
    future = pd.DataFrame([
        {"ticker": "AAA", "date": "2020-01-05", "adj_close": 5 + 2 * 14},
        {"ticker": "BBB", "date": "2020-01-05", "adj_close": 14},
    ])
    df_extended = pd.concat([df, future], ignore_index=True)
    series2 = evaluate_signal_series(df_extended, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=2)
    pd.testing.assert_frame_equal(series, series2)


def test_deterministic_output():
    dates = pd.date_range("2020-01-01", periods=4).strftime("%Y-%m-%d").tolist()
    df = build_pair_df(dates, [10, 11, 12, 13])
    s1 = evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=2)
    s2 = evaluate_signal_series(df, "AAA", "BBB", "2020-01-01", "2020-01-04", training_window=2)
    pd.testing.assert_frame_equal(s1, s2)
