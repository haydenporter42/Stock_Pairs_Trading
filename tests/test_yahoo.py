import pandas as pd
import pytest
from unittest.mock import patch

from stock_pairs_trading.data.yahoo import YahooDownloader


def _make_single_df():
    dates = pd.date_range(start="2023-01-01", periods=3, freq="D")
    data = {
        "Open": [100.0, 101.0, 102.0],
        "High": [110.0, 111.0, 112.0],
        "Low": [90.0, 91.0, 92.0],
        "Close": [105.0, 106.0, 107.0],
        "Adj Close": [104.0, 105.0, 106.0],
        "Volume": [1000, 1100, 1200],
        "Dividends": [0.0, 0.5, 0.0],
        "Stock Splits": [0.0, 2.0, 0.0],
    }
    df = pd.DataFrame(data, index=dates)
    df.index.name = "Date"
    return df


def _make_multi_df():
    dates = pd.date_range(start="2023-01-01", periods=2, freq="D")
    tickers = ["AAPL", "MSFT"]
    # Define MultiIndex columns: (ticker, attribute)
    columns = pd.MultiIndex.from_product(
        [tickers, ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]]
    )
    # Construct rows manually for each date and ticker.
    rows = []
    for _ in dates:
        # AAPL values
        aapl_vals = [100.0, 110.0, 90.0, 105.0, 104.0, 1000, 0.0, 0.0]
        # MSFT values
        msft_vals = [200.0, 210.0, 190.0, 205.0, 204.0, 2000, 0.2, 0.0]
        rows.append(aapl_vals + msft_vals)
    df = pd.DataFrame(rows, index=dates, columns=columns)
    df.index.name = "Date"
    return df


@patch("yfinance.download")
def test_single_ticker(mock_download):
    mock_download.return_value = _make_single_df()
    provider = YahooDownloader()
    result = provider.fetch(["AAPL"], "2023-01-01", "2023-01-03")

    # Expected shape
    assert len(result) == 3
    assert set(result.columns) == {"ticker", "date", "adj_close", "raw_close", "volume", "dividend", "split_factor"}
    # Values
    pd.testing.assert_series_equal(result["raw_close"], pd.Series([105.0, 106.0, 107.0]), check_names=False)
    pd.testing.assert_series_equal(result["adj_close"], pd.Series([104.0, 105.0, 106.0]), check_names=False)
    pd.testing.assert_series_equal(result["dividend"], pd.Series([0.0, 0.5, 0.0]), check_names=False)
    pd.testing.assert_series_equal(result["split_factor"], pd.Series([1.0, 2.0, 1.0]), check_names=False)
    assert (result["ticker"] == "AAPL").all()


@patch("yfinance.download")
def test_multi_ticker(mock_download):
    mock_download.return_value = _make_multi_df()
    provider = YahooDownloader()
    result = provider.fetch(["AAPL", "MSFT"], "2023-01-01", "2023-01-02")

    # Two dates * two tickers = 4 rows
    assert len(result) == 4
    # Check each ticker appears twice
    assert result["ticker"].value_counts().to_dict() == {"AAPL": 2, "MSFT": 2}
    # Verify a couple of values for each ticker
    aapl = result[result["ticker"] == "AAPL"].sort_values("date")
    msft = result[result["ticker"] == "MSFT"].sort_values("date")
    pd.testing.assert_series_equal(aapl["raw_close"].reset_index(drop=True), pd.Series([105.0, 105.0]), check_names=False)
    pd.testing.assert_series_equal(msft["raw_close"].reset_index(drop=True), pd.Series([205.0, 205.0]), check_names=False)
    pd.testing.assert_series_equal(aapl["split_factor"].reset_index(drop=True), pd.Series([1.0, 1.0]), check_names=False)
    pd.testing.assert_series_equal(msft["dividend"].reset_index(drop=True), pd.Series([0.2, 0.2]), check_names=False)


@patch("yfinance.download")
def test_empty_download_raises(mock_download):
    mock_download.return_value = pd.DataFrame()
    provider = YahooDownloader()
    with pytest.raises(RuntimeError, match="empty DataFrame"):
        provider.fetch(["AAPL"], "2023-01-01", "2023-01-02")
