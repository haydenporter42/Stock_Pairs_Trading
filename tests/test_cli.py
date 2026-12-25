import argparse
import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

# Import the CLI's main function
from stock_pairs_trading.data import cli


@pytest.fixture
def temp_ticker_file(tmp_path):
    file = tmp_path / "tickers.txt"
    file.write_text("AAPL\nMSFT\n", encoding="utf-8")
    return file


def make_dummy_dataframe():
    # Two tickers, two dates each
    data = {
        "ticker": ["AAPL", "AAPL", "MSFT", "MSFT"],
        "date": pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-01", "2023-01-02"]),
        "adj_close": [150.0, 152.0, 250.0, 255.0],
        "raw_close": [149.0, 151.0, 249.0, 254.0],
        "volume": [1000000, 1100000, 2000000, 2100000],
        "dividend": [0.0, 0.0, 0.0, 0.0],
        "split_factor": [1.0, 1.0, 1.0, 1.0],
    }
    return pd.DataFrame(data)


def test_successful_cli(temp_ticker_file, tmp_path, capsys):
    dummy_df = make_dummy_dataframe()

    # Mock the downloader and storage functions
    with (
        mock.patch("stock_pairs_trading.data.yahoo.YahooDownloader.fetch", return_value=dummy_df) as mock_fetch,
        mock.patch("stock_pairs_trading.data.storage.create_schema") as mock_schema,
        mock.patch("stock_pairs_trading.data.storage.insert_prices") as mock_insert,
    ):


        # Run CLI; it will call sys.exit(0) which raises SystemExit
        with pytest.raises(SystemExit) as excinfo:
            cli.main([
                "--tickers", str(temp_ticker_file),
                "--start", "2023-01-01",
                "--end", "2023-01-02",
                "--db", str(tmp_path / "test.db"),
                "--policy", "drop",
            ])
        assert excinfo.value.code == 0
        # Capture printed output
        captured = capsys.readouterr()
        out = captured.out
        assert "Processed tickers: AAPL, MSFT" in out
        assert "Rows downloaded: 4" in out
        assert "Rows removed by validator: 0" in out
        assert "Rows stored: 4" in out
        # Assertions on mocks
        mock_fetch.assert_called_once_with(["AAPL", "MSFT"], "2023-01-01", "2023-01-02")
        mock_schema.assert_called_once()
        mock_insert.assert_called_once()


def test_missing_ticker_file(tmp_path):
    missing_path = tmp_path / "does_not_exist.txt"
    with pytest.raises(SystemExit) as excinfo:
        cli.main([
            "--tickers", str(missing_path),
            "--start", "2023-01-01",
            "--end", "2023-01-02",
        ])
    assert excinfo.value.code != 0


def test_malformed_dates(tmp_path, temp_ticker_file):
    with pytest.raises(SystemExit) as excinfo:
        cli.main([
            "--tickers", str(temp_ticker_file),
            "--start", "2023-13-01",
            "--end", "2023-01-02",
        ])
    assert excinfo.value.code != 0


def test_invalid_policy(tmp_path, temp_ticker_file):
    dummy_df = make_dummy_dataframe()
    with mock.patch("stock_pairs_trading.data.yahoo.YahooDownloader.fetch", return_value=dummy_df):
        with pytest.raises(SystemExit) as excinfo:
            cli.main([
                "--tickers", str(temp_ticker_file),
                "--start", "2023-01-01",
                "--end", "2023-01-02",
                "--policy", "invalid",
            ])
        assert excinfo.value.code != 0
