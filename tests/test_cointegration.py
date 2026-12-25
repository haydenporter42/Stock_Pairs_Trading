"""Tests for the Engle-Granger cointegration module (M2 pair-screening pipeline)."""

import unittest

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from stock_pairs_trading.pairs.cointegration import engle_granger_test


def _make_df(ticker: str, dates: pd.DatetimeIndex, prices: list) -> pd.DataFrame:
    """Build a synthetic price DataFrame with columns ``ticker``, ``date``, ``adj_close``."""
    return pd.DataFrame({"ticker": ticker, "date": dates, "adj_close": prices})


class TestEngleGrangerTest(unittest.TestCase):
    def setUp(self):
        # 60 consecutive daily dates, plenty of room for windowing and a cutoff.
        self.dates = pd.date_range("2024-01-01", periods=60, freq="D")

    def test_perfectly_cointegrated_pair(self):
        """A near-cointegrated pair yields hedge_ratio ≈ 2 and a strongly negative ADF stat.

        An exact deterministic relationship (price_a = 2*price_b + 5) would
        produce exactly-zero residuals, making the ADF t-statistic
        degenerate.  We therefore use a near-cointegrated pair with a small
        stochastic perturbation, which is the statistically meaningful
        construction for demonstrating cointegration detection.

        The expected test statistic, p-value, and critical values are
        computed directly with statsmodels.tsa.stattools.coint on the
        same aligned price series.
        """
        rng = np.random.default_rng(7)
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 + rng.normal(0, 0.01) for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        result = engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        self.assertEqual(list(result.columns), sorted(result.columns))
        self.assertEqual(len(result), 1)
        self.assertAlmostEqual(result["hedge_ratio"].iloc[0], 2.0, places=1)

        # Replicate the alignment steps used in the function: strict cutoff
        # before as_of_date, then the most recent ``window`` aligned points.
        prices = df[df["date"] < pd.Timestamp("2024-03-01")]
        series_a = prices.loc[prices["ticker"] == "AAA", ["date", "adj_close"]]
        series_b = prices.loc[prices["ticker"] == "BBB", ["date", "adj_close"]]
        aligned = pd.merge(
            series_a.rename(columns={"adj_close": "price_a"}),
            series_b.rename(columns={"adj_close": "price_b"}),
            on="date",
            how="inner",
        ).sort_values("date").tail(30)

        # Ground truth from statsmodels.
        coint_t, pvalue, crit_vals = coint(
            aligned["price_a"].to_numpy(dtype=float),
            aligned["price_b"].to_numpy(dtype=float),
            trend="c",
            maxlag=0,
            autolag=None,
        )

        # The returned test statistic, p-value, and critical values must
        # match the statsmodels coint values.
        self.assertAlmostEqual(result["test_statistic"].iloc[0], coint_t)
        self.assertAlmostEqual(result["cointegration_p"].iloc[0], pvalue)
        self.assertAlmostEqual(result["critical_value_1pct"].iloc[0], crit_vals[0])
        self.assertAlmostEqual(result["critical_value_5pct"].iloc[0], crit_vals[1])
        self.assertAlmostEqual(result["critical_value_10pct"].iloc[0], crit_vals[2])

    def test_non_cointegrated_pair(self):
        """Independent random walks should NOT be cointegrated (p ≈ 0.5)."""
        rng = np.random.default_rng(42)
        n = 60
        price_a = np.cumsum(rng.normal(0, 1, n)) + 100.0
        price_b = np.cumsum(rng.normal(0, 1, n)) + 50.0
        a = _make_df("AAA", self.dates, list(price_a))
        b = _make_df("BBB", self.dates, list(price_b))
        df = pd.concat([a, b])

        result = engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        # Replicate the alignment steps used in the function.
        prices = df[df["date"] < pd.Timestamp("2024-03-01")]
        series_a = prices.loc[prices["ticker"] == "AAA", ["date", "adj_close"]]
        series_b = prices.loc[prices["ticker"] == "BBB", ["date", "adj_close"]]
        aligned = pd.merge(
            series_a.rename(columns={"adj_close": "price_a"}),
            series_b.rename(columns={"adj_close": "price_b"}),
            on="date",
            how="inner",
        ).sort_values("date").tail(30)

        # Ground truth from statsmodels.
        coint_t, pvalue, crit_vals = coint(
            aligned["price_a"].to_numpy(dtype=float),
            aligned["price_b"].to_numpy(dtype=float),
            trend="c",
            maxlag=0,
            autolag=None,
        )

        # The returned test statistic, p-value, and critical values must
        # match the statsmodels coint values.
        self.assertAlmostEqual(result["test_statistic"].iloc[0], coint_t)
        self.assertAlmostEqual(result["cointegration_p"].iloc[0], pvalue)
        self.assertAlmostEqual(result["critical_value_1pct"].iloc[0], crit_vals[0])
        self.assertAlmostEqual(result["critical_value_5pct"].iloc[0], crit_vals[1])
        self.assertAlmostEqual(result["critical_value_10pct"].iloc[0], crit_vals[2])
        # Sanity: two independent random walks are not cointegrated.
        self.assertGreater(result["test_statistic"].iloc[0], -2.57)

    def test_as_of_date_cutoff(self):
        """Rows on or after as_of_date must be excluded (strict historical cutoff)."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        # The cutoff result keeps only rows strictly before the cutoff date.
        result_cutoff = engle_granger_test(df, "AAA", "BBB", as_of_date="2024-02-01", window=30)

        # The date_end must be strictly before the cutoff date.
        self.assertLess(pd.Timestamp(result_cutoff["date_end"].iloc[0]), pd.Timestamp("2024-02-01"))
        # The cutoff result must have the correct number of observations.
        self.assertEqual(result_cutoff["observations"].iloc[0], 30)

    def test_window_selection(self):
        """Only the most recent ``window`` aligned price points are used."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        result_w10 = engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=10)
        result_w30 = engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        self.assertEqual(result_w10["observations"].iloc[0], 10)
        self.assertEqual(result_w30["observations"].iloc[0], 30)
        # The last observation date must match the most recent aligned date before cutoff.
        self.assertEqual(pd.Timestamp(result_w10["date_end"].iloc[0]), pd.Timestamp("2024-02-29"))
        self.assertEqual(pd.Timestamp(result_w30["date_end"].iloc[0]), pd.Timestamp("2024-02-29"))

    def test_missing_dates_dropped(self):
        """Alignment drops dates not shared by both tickers."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates[:50], price_a[:50])
        b = _make_df("BBB", self.dates[10:], price_b[10:])
        df = pd.concat([a, b])

        result = engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        # A and B overlap on dates[10:50] = 40 shared dates; window=30 keeps the last 30.
        self.assertEqual(result["observations"].iloc[0], 30)

    def test_insufficient_observations_raises(self):
        """Fewer than ``window`` aligned points after cutoff must raise ValueError."""
        a = _make_df("AAA", self.dates[:5], [10.0, 11.0, 12.0, 13.0, 14.0])
        b = _make_df("BBB", self.dates[:5], [20.0, 21.0, 22.0, 23.0, 24.0])
        df = pd.concat([a, b])

        with self.assertRaises(ValueError) as ctx:
            engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)
        self.assertIn("insufficient", str(ctx.exception).lower())

    def test_constant_price_series_raises(self):
        """A zero-variance price series makes the OLS hedge ratio undefined."""
        a = _make_df("AAA", self.dates[:30], [10.0] * 30)
        b = _make_df("BBB", self.dates[:30], [20.0] * 30)
        df = pd.concat([a, b])

        with self.assertRaises(ValueError) as ctx:
            engle_granger_test(df, "AAA", "BBB", as_of_date="2024-03-01", window=20)
        self.assertIn("constant", str(ctx.exception).lower())

    def test_invalid_arguments_raise_value_error(self):
        """Non-list, non-int, bad-date, and missing-column inputs all raise ValueError."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        # pair_df must be a DataFrame.
        with self.assertRaises(ValueError):
            engle_granger_test([a, b], "AAA", "BBB", "2024-03-01", 30)
        # Missing required column.
        df_bad = df.drop(columns=["adj_close"])
        with self.assertRaises(ValueError):
            engle_granger_test(df_bad, "AAA", "BBB", "2024-03-01", 30)
        # Ticker not present.
        with self.assertRaises(ValueError):
            engle_granger_test(df, "AAA", "ZZZ", "2024-03-01", 30)
        # window must be a positive int.
        with self.assertRaises(ValueError):
            engle_granger_test(df, "AAA", "BBB", "2024-03-01", 0)
        with self.assertRaises(ValueError):
            engle_granger_test(df, "AAA", "BBB", "2024-03-01", "30")
        # Bad as_of_date.
        with self.assertRaises(ValueError):
            engle_granger_test(df, "AAA", "BBB", "not-a-date", 30)


if __name__ == "__main__":
    unittest.main()