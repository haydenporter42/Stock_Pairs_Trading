import pandas as pd
import pytest
from stock_pairs_trading.signals import evaluate_signal_series


def build_pair_df(dates, price_b_vals, missing=None, missing_ticker=None):
    """Construct a DataFrame with tickers AAA and BBB.

    ``missing`` can be a set of dates (as strings) where the row for ``missing_ticker``
    will be omitted, simulating a missing price for that ticker on that date.
    """
    rows = []
    for date, price_b in zip(dates, price_b_vals):
        price_a = 5.0 + 2.0 * price_b  # intercept=5, hedge_ratio=2
        if not (missing and date in missing and missing_ticker == "AAA"):
            rows.append({"ticker": "AAA", "date": date, "adj_close": price_a})
        if not (missing and date in missing and missing_ticker == "BBB"):
            rows.append({"ticker": "BBB", "date": date, "adj_close": price_b})
    return pd.DataFrame(rows)


def test_weekends_and_holiday_skipped():
    # Date range includes weekend (2023-07-01, 2023-07-02) and holiday 2023-07-04 (Independence Day)
    dates = ["2023-07-03", "2023-07-05", "2023-07-06", "2023-07-07"]
    # Provide price series for the dates present; omit weekend/holiday dates.
    price_b = [10, 11, 12, 13]
    df = build_pair_df(dates, price_b)
    series = evaluate_signal_series(df, "AAA", "BBB", "2023-07-01", "2023-07-08", training_window=2)
    # Expected dates are only those present in df
    expected_dates = pd.to_datetime(dates)
    pd.testing.assert_series_equal(series["date"], pd.Series(expected_dates), check_names=False)


def test_missing_one_ticker_date_skipped():
    # Build data where on 2023-01-03 only ticker AAA is present
    dates = ["2023-01-02", "2023-01-03", "2023-01-04"]
    price_b = [10, 11, 12]
    df = build_pair_df(dates, price_b, missing={"2023-01-03"}, missing_ticker="BBB")
    series = evaluate_signal_series(df, "AAA", "BBB", "2023-01-02", "2023-01-05", training_window=2)
    # The date 2023-01-03 should be omitted because BBB price is missing
    expected_dates = pd.to_datetime(["2023-01-02", "2023-01-04"])
    pd.testing.assert_series_equal(series["date"], pd.Series(expected_dates), check_names=False)
