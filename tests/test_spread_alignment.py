"""Tests for the M3 price alignment utility."""

import unittest

import pandas as pd

from stock_pairs_trading.spread.alignment import align_pair_prices


def _make_df(ticker: str, dates: pd.DatetimeIndex, prices: list) -> pd.DataFrame:
    """Build a synthetic price DataFrame with columns ``ticker``, ``date``, ``adj_close``."""
    return pd.DataFrame({"ticker": ticker, "date": dates, "adj_close": prices})


class TestAlignPairPrices(unittest.TestCase):
    def test_alignment_and_chronological_order(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])
        b = _make_df("BBB", dates, [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0])
        result = align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-11", 5)
        self.assertEqual(list(result.columns), ["date", "price_a", "price_b"])
        self.assertEqual(len(result), 5)
        # Strict cutoff at 2024-01-11 keeps all 10 days; most recent 5 are kept.
        expected_dates = pd.date_range("2024-01-06", periods=5, freq="D")
        self.assertEqual(result["date"].tolist(), list(expected_dates))
        self.assertEqual(result["price_a"].tolist(), [15.0, 16.0, 17.0, 18.0, 19.0])
        self.assertEqual(result["price_b"].tolist(), [25.0, 26.0, 27.0, 28.0, 29.0])
        self.assertTrue(pd.api.types.is_datetime64_ns_dtype(result["date"]))
        self.assertTrue(pd.api.types.is_float_dtype(result["price_a"]))
        self.assertTrue(pd.api.types.is_float_dtype(result["price_b"]))

    def test_missing_dates_dropped(self):
        dates_a = pd.date_range("2024-01-01", periods=10, freq="D")
        a = _make_df("AAA", dates_a, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])
        # BBB misses 2024-01-04 .. 2024-01-06 entirely; those dates must not appear
        # in the aligned result, and the most recent 4 common dates are kept.
        dates_b = pd.DatetimeIndex(
            list(dates_a[:3]) + list(dates_a[6:])
        )
        b = _make_df("BBB", dates_b, [20.0, 21.0, 22.0, 30.0, 31.0, 32.0, 33.0])
        result = align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-11", 4)
        common_dates = pd.DatetimeIndex([dates_a[6], dates_a[7], dates_a[8], dates_a[9]])
        self.assertEqual(result["date"].tolist(), list(common_dates))
        self.assertEqual(len(result), 4)
        self.assertEqual(result["price_a"].tolist(), [16.0, 17.0, 18.0, 19.0])
        self.assertEqual(result["price_b"].tolist(), [30.0, 31.0, 32.0, 33.0])
        # 2024-01-04 .. 2024-01-06 are absent.
        self.assertNotIn(pd.Timestamp("2024-01-04"), result["date"])

    def test_strict_cutoff_excludes_as_of_date(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])
        b = _make_df("BBB", dates, [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0])
        result = align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-06", 5)
        # The row on 2024-01-06 must be excluded (look-ahead protection).
        self.assertEqual(result["date"].max(), pd.Timestamp("2024-01-05"))
        self.assertEqual(result["price_a"].iloc[-1], 14.0)

    def test_most_recent_window_selection(self):
        dates = pd.date_range("2024-01-01", periods=20, freq="D")
        a = _make_df("AAA", dates, [100.0 + i for i in range(20)])
        b = _make_df("BBB", dates, [200.0 + i for i in range(20)])
        result = align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-21", 3)
        self.assertEqual(len(result), 3)
        self.assertEqual(result["price_a"].tolist(), [117.0, 118.0, 119.0])
        self.assertEqual(result["price_b"].tolist(), [217.0, 218.0, 219.0])

    def test_missing_ticker_a_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0] * 5)
        b = _make_df("BBB", dates, [20.0] * 5)
        with self.assertRaisesRegex(ValueError, "ticker_a"):
            align_pair_prices(pd.concat([a, b]), "CCC", "BBB", "2024-01-06", 5)

    def test_missing_ticker_b_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0] * 5)
        b = _make_df("BBB", dates, [20.0] * 5)
        with self.assertRaisesRegex(ValueError, "ticker_b"):
            align_pair_prices(pd.concat([a, b]), "AAA", "CCC", "2024-01-06", 5)

    def test_duplicate_ticker_date_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0] * 5)
        dup = _make_df("AAA", dates[:2], [99.0, 99.0])
        b = _make_df("BBB", dates, [20.0] * 5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            align_pair_prices(pd.concat([a, dup, b]), "AAA", "BBB", "2024-01-06", 5)

    def test_non_finite_adj_close_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0, float("nan"), 12.0, 13.0, 14.0])
        b = _make_df("BBB", dates, [20.0, float("inf"), 22.0, 23.0, 24.0])
        with self.assertRaises(ValueError):
            align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-06", 5)

    def test_non_positive_adj_close_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0, -1.0, 12.0, 13.0, 14.0])
        b = _make_df("BBB", dates, [20.0, 21.0, 22.0, 23.0, 24.0])
        with self.assertRaisesRegex(ValueError, "finite"):
            align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-06", 5)

    def test_invalid_as_of_date_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0] * 5)
        b = _make_df("BBB", dates, [20.0] * 5)
        with self.assertRaisesRegex(ValueError, "as_of_date"):
            align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "not-a-date", 5)
        with self.assertRaisesRegex(ValueError, "as_of_date"):
            align_pair_prices(pd.concat([a, b]), "AAA", "BBB", 20240101, 5)

    def test_non_int_or_bool_window_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0] * 5)
        b = _make_df("BBB", dates, [20.0] * 5)
        df = pd.concat([a, b])
        for bad_window in [True, 3.5, "5", None]:
            with self.subTest(window=bad_window):
                with self.assertRaises(ValueError):
                    align_pair_prices(df, "AAA", "BBB", "2024-01-06", bad_window)
        with self.assertRaises(ValueError):
            align_pair_prices(df, "AAA", "BBB", "2024-01-06", 0)

    def test_original_dataframe_unchanged(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0])
        b = _make_df("BBB", dates, [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0])
        df = pd.concat([a, b], ignore_index=True)
        snapshot = df.copy(deep=True)
        align_pair_prices(df, "AAA", "BBB", "2024-01-11", 5)
        pd.testing.assert_frame_equal(df, snapshot)
        self.assertEqual(len(df), 20)
        self.assertIn("adj_close", df.columns)

    def test_pair_df_wrong_type_raises(self):
        with self.assertRaises(ValueError):
            align_pair_prices([1, 2, 3], "AAA", "BBB", "2024-01-06", 5)

    def test_missing_columns_raises(self):
        df = pd.DataFrame({"ticker": ["AAA", "BBB"], "date": pd.date_range("2024-01-01", periods=2)})
        with self.assertRaises(ValueError):
            align_pair_prices(df, "AAA", "BBB", "2024-01-02", 2)

    def test_fewer_than_window_rows_raises(self):
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        a = _make_df("AAA", dates, [10.0] * 10)
        b = _make_df("BBB", dates, [20.0] * 10)
        with self.assertRaisesRegex(ValueError, "at least"):
            align_pair_prices(pd.concat([a, b]), "AAA", "BBB", "2024-01-06", 20)

    def test_empty_ticker_raises(self):
        dates = pd.date_range("2024-01-01", periods=5, freq="D")
        a = _make_df("AAA", dates, [10.0] * 5)
        b = _make_df("BBB", dates, [20.0] * 5)
        with self.assertRaises(ValueError):
            align_pair_prices(pd.concat([a, b]), "", "BBB", "2024-01-06", 5)


if __name__ == "__main__":
    unittest.main()