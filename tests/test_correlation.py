"""Tests for the correlation screening module (M2 pair-screening pipeline)."""

import unittest

import pandas as pd

from stock_pairs_trading.pairs.correlation import correlation_screen


def _make_df(ticker: str, dates: pd.DatetimeIndex, prices: list) -> pd.DataFrame:
    """Build a synthetic price DataFrame with columns ``ticker``, ``date``, ``adj_close``."""
    return pd.DataFrame({"ticker": ticker, "date": dates, "adj_close": prices})


class TestCorrelationScreen(unittest.TestCase):
    def test_screening(self):
        dates = pd.date_range("2024-01-01", periods=12, freq="D")
        with self.subTest("strong positive correlation"):
            # B = 2 * A exactly; pct_change returns are identical -> correlation 1.0.
            a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0])
            b = _make_df("BBB", dates, [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0])
            result = correlation_screen(["AAA", "BBB", "CCC"], pd.concat([a, b]), 5, 1, "2024-01-13")
            self.assertEqual(list(result.columns), ["ticker_a", "ticker_b", "correlation"])
            self.assertEqual(len(result), 1)
            self.assertAlmostEqual(result["correlation"].iloc[0], 1.0)

        with self.subTest("negative correlation ranks lower or is omitted"):
            a = _make_df("AAA", dates, [10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0, 10.0, 11.0])
            b = _make_df("BBB", dates, [20.0, 19.0, 20.0, 19.0, 20.0, 19.0, 20.0, 19.0, 20.0, 19.0, 20.0, 19.0])
            result = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-13")
            # With only one other ticker, the pair still appears but with negative correlation.
            self.assertEqual(len(result), 1)
            self.assertLess(result["correlation"].iloc[0], 0.0)

        with self.subTest("top-N deduplication across tickers"):
            # With top_n=1, AB pair is selected from both tickers but must appear once.
            a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0])
            b = _make_df("BBB", dates, [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0])
            result = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-13")
            self.assertEqual(len(result), 1)
            self.assertAlmostEqual(result["correlation"].iloc[0], 1.0)

        with self.subTest("date cutoff excludes rows on or after as_of_date"):
            a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0])
            b = _make_df("BBB", dates, [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 36.0, 38.0, 40.0, 42.0])
            # Cutoff at 2024-01-08 keeps the first 7 prices -> 6 returns, enough for window=5.
            # The correlation must equal the correlation of the last-5 window of those returns.
            result_trunc = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-08")
            self.assertEqual(len(result_trunc), 1)
            # Verify the pair from the truncated data: 6 aligned returns, last 5 used.
            self.assertAlmostEqual(result_trunc["correlation"].iloc[0], 1.0)

        with self.subTest("window limits to most recent returns"):
            # A and B are identical for the first 5 returns (positive), but the
            # last 5 returns of B are the inverse of A's, so the tail-5 window
            # correlation differs from the full-sample correlation.
            a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0])
            b = _make_df("BBB", dates, [20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0, 22.0, 21.0, 20.0, 19.0])
            result = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-13")
            self.assertEqual(len(result), 1)
            # The tail-5 window is used, not the full sample.
            self.assertAlmostEqual(result["correlation"].iloc[0], -0.049225235433740376)

        with self.subTest("missing dates: alignment drops unshared dates, no forward-fill"):
            a = _make_df("AAA", dates, [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0])
            b = _make_df("BBB", dates, [20.0, 21.0, float("nan"), float("nan"), 23.0, 25.0, 27.0, 29.0, 31.0, 33.0, 35.0, 37.0])
            result = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-13")
            # BBB has 10 valid prices -> 9 valid returns, still >= window=5, pair included.
            self.assertEqual(len(result), 1)

        with self.subTest("insufficient observations excludes pair"):
            a = _make_df("AAA", dates[:3], [10.0, 10.5, 11.0])
            b = _make_df("BBB", dates[:5], [10.0, 10.0, 10.0, 10.0, 10.0])
            result = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-13")
            self.assertTrue(result.empty)

        with self.subTest("constant series excluded (NaN correlation)"):
            a = _make_df("AAA", dates, [10.0] * 12)
            b = _make_df("BBB", dates, [10.0] * 12)
            result = correlation_screen(["AAA", "BBB"], pd.concat([a, b]), 5, 1, "2024-01-13")
            self.assertTrue(result.empty)

        with self.subTest("invalid inputs raise ValueError"):
            df = pd.concat(
                [
                    _make_df("AAA", dates, [10.0 + i for i in range(12)]),
                    _make_df("BBB", dates, [20.0 - i * 0.5 for i in range(12)]),
                ]
            )
            with self.assertRaisesRegex(ValueError, "list"):
                correlation_screen("AAA", df, 5, 1, "2024-01-13")
            with self.assertRaisesRegex(ValueError, "empty"):
                correlation_screen([], df, 5, 1, "2024-01-13")
            with self.assertRaisesRegex(ValueError, "window"):
                correlation_screen(["AAA", "BBB"], df, "5", 1, "2024-01-13")
            with self.assertRaisesRegex(ValueError, "top_n"):
                correlation_screen(["AAA", "BBB"], df, 5, 1.5, "2024-01-13")
            with self.assertRaisesRegex(ValueError, "as_of_date"):
                correlation_screen(["AAA", "BBB"], df, 5, 1, "not-a-date")

    if __name__ == "__main__":
        unittest.main()