import unittest
from unittest.mock import patch
import pandas as pd
from datetime import datetime

from stock_pairs_trading.data.validator import validate_prices

class TestValidatePrices(unittest.TestCase):
    def setUp(self):
        # Common columns for all test dataframes
        self.base_columns = ["ticker", "date", "adj_close", "raw_close", "volume", "dividend", "split_factor"]

    def _make_df(self, rows):
        """Utility to build a DataFrame from a list of dict rows."""
        df = pd.DataFrame(rows, columns=self.base_columns)
        # Ensure correct dtypes
        df["date"] = pd.to_datetime(df["date"])
        return df

    def test_normal_data_no_missing_no_gaps(self):
        rows = [
            {"ticker": "AAA", "date": "2023-01-01", "adj_close": 10.0, "raw_close": 10.5, "volume": 1000, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "AAA", "date": "2023-01-02", "adj_close": 10.2, "raw_close": 10.7, "volume": 1100, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "BBB", "date": "2023-01-01", "adj_close": 20.0, "raw_close": 20.5, "volume": 2000, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "BBB", "date": "2023-01-02", "adj_close": 20.3, "raw_close": 20.8, "volume": 2100, "dividend": 0.0, "split_factor": 1.0},
        ]
        df = self._make_df(rows)
        cleaned, report = validate_prices(df)
        # No rows should be dropped
        pd.testing.assert_frame_equal(cleaned, df)
        self.assertEqual(report["missing_rows"], 0)
        self.assertEqual(report["missing_counts_per_ticker"], {})
        self.assertEqual(report["date_gaps_per_ticker"], {"AAA": [], "BBB": []})

    def test_missing_values_dropped_and_logged(self):
        rows = [
            {"ticker": "AAA", "date": "2023-01-01", "adj_close": 10.0, "raw_close": 10.5, "volume": 1000, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "AAA", "date": "2023-01-02", "adj_close": None, "raw_close": 10.7, "volume": 1100, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "BBB", "date": "2023-01-01", "adj_close": 20.0, "raw_close": 20.5, "volume": None, "dividend": 0.0, "split_factor": 1.0},
        ]
        df = self._make_df(rows)
        with patch('stock_pairs_trading.data.validator.LOGGER') as mock_logger:
            cleaned, report = validate_prices(df)
            # Expect one row dropped (AAA missing required adj_close)
            self.assertEqual(report["missing_rows"], 1)
            self.assertEqual(report["missing_counts_per_ticker"], {"AAA": 1})
            # Missing auxiliary data should be reported for BBB
            self.assertEqual(report["missing_auxiliary_counts_per_ticker"], {"BBB": 1})
            # Remaining rows should contain the first AAA row and the BBB row (volume missing is auxiliary)
            self.assertEqual(len(cleaned), 2)
            self.assertCountEqual(cleaned["ticker"].tolist(), ["AAA", "BBB"])

            mock_logger.warning.assert_called_once()

    def test_report_only_policy(self):
        rows = [
            {"ticker": "AAA", "date": "2023-01-01", "adj_close": 10.0, "raw_close": 10.5, "volume": 1000, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "AAA", "date": "2023-01-02", "adj_close": None, "raw_close": 10.7, "volume": None, "dividend": 0.0, "split_factor": 1.0},
        ]
        df = self._make_df(rows)
        with patch('stock_pairs_trading.data.validator.LOGGER') as mock_logger:
            cleaned, report = validate_prices(df, policy="report_only")
            # No rows should be dropped
            pd.testing.assert_frame_equal(cleaned, df)
            # missing_rows reports what would have been dropped (only AAA missing required)
            self.assertEqual(report["missing_rows"], 1)
            self.assertEqual(report["missing_counts_per_ticker"], {"AAA": 1})
            # auxiliary missing reported for AAA as well (volume missing)
            self.assertEqual(report["missing_auxiliary_counts_per_ticker"], {"AAA": 1})
            # No warning should be logged because no rows were actually dropped
            mock_logger.warning.assert_not_called()

    def test_combined_missing_and_gaps(self):
        rows = [
            {"ticker": "AAA", "date": "2023-01-01", "adj_close": 10.0, "raw_close": 10.5, "volume": 1000, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "AAA", "date": "2023-01-02", "adj_close": None, "raw_close": 10.7, "volume": 1100, "dividend": 0.0, "split_factor": 1.0},
            {"ticker": "AAA", "date": "2023-01-04", "adj_close": 10.6, "raw_close": 11.0, "volume": 1300, "dividend": 0.0, "split_factor": 1.0},
        ]
        df = self._make_df(rows)
        with patch('stock_pairs_trading.data.validator.LOGGER') as mock_logger:
            cleaned, report = validate_prices(df)
            # One row dropped due to missing adj_close
            self.assertEqual(report["missing_rows"], 1)
            self.assertEqual(report["missing_counts_per_ticker"], {"AAA": 1})
            # No auxiliary missing data in this case
            self.assertEqual(report["missing_auxiliary_counts_per_ticker"], {})
            # Gaps should be computed on cleaned data (2023-01-01 to 2023-01-04)
            # Missing dates are 2023-01-02 (dropped) and 2023-01-03
            # Since 2023-01-02 row was removed, it appears as a gap as well.
            self.assertEqual(report["date_gaps_per_ticker"], {"AAA": ["2023-01-02", "2023-01-03"]})
            # Cleaned df should have two rows (01 and 04)
            self.assertEqual(len(cleaned), 2)
            self.assertListEqual(sorted(cleaned["date"].dt.date.tolist()), [datetime(2023,1,1).date(), datetime(2023,1,4).date()])
            mock_logger.warning.assert_called_once()

if __name__ == "__main__":
    unittest.main()
