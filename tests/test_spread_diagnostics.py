"""Tests for the M3 spread diagnostics utility (T7).

These integration tests exercise ``spread_diagnostics``, which combines
the T2 alignment, T3 OLS regression, T4 spread construction, T5 spread
statistics and T6 half-life utilities together with the M2
Engle-Granger cointegration test.

The synthetic data constructions are designed to match the real
behaviour of the deterministic pipeline:

* a perfectly cointegrated pair ``price_a = 2*price_b + 5`` whose
  residuals are exactly zero (up to floating-point rounding) and therefore
  has ``half_life is None`` and ``std == 0.0``, and
* an AR(1) mean-reverting pair (phi = 0.5) for which the spread has a
  positive finite half-life and no warnings.
"""

import unittest

import numpy as np
import pandas as pd

from stock_pairs_trading.spread.diagnostics import spread_diagnostics


def _make_df(ticker: str, dates: pd.DatetimeIndex, prices: list) -> pd.DataFrame:
    """Build a synthetic price DataFrame with columns ``ticker``, ``date``, ``adj_close``."""
    return pd.DataFrame({"ticker": ticker, "date": dates, "adj_close": prices})


class TestSpreadDiagnosticsEndToEnd(unittest.TestCase):
    def setUp(self):
        # 60 consecutive daily dates, plenty of room for windowing and a
        # strict historical cutoff at 2024-03-01.
        self.dates = pd.date_range("2024-01-01", periods=60, freq="D")

    # ------------------------------------------------------------------
    # Perfectly cointegrated pair.
    # ------------------------------------------------------------------

    def test_perfectly_cointegrated_pair(self):
        """price_a = 2*price_b + 5 yields zero spread variance and no cointegration warning.

        The OLS intercept and hedge ratio are ≈ 5.0 and ≈ 2.0, the spread
        has zero variance (up to floating-point rounding), the
        cointegration p-value is 0.0 (well below 0.05), the pair is
        classified stationary, and the expected zero-variance and
        half-life warnings are present.
        """
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        result = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=7)

        # Tickers and key order are preserved.
        self.assertEqual(result["ticker_a"], "AAA")
        self.assertEqual(result["ticker_b"], "BBB")
        self.assertIsInstance(result["ticker_a"], str)
        self.assertIsInstance(result["ticker_b"], str)
        self.assertEqual(
            list(result.keys()),
            [
                "ticker_a",
                "ticker_b",
                "intercept",
                "hedge_ratio",
                "mean",
                "std",
                "half_life",
                "cointegration_p",
                "stationary",
                "warnings",
            ],
        )

        # Regression coefficients ≈ 5.0 and ≈ 2.0.
        self.assertIsInstance(result["intercept"], float)
        self.assertIsInstance(result["hedge_ratio"], float)
        self.assertAlmostEqual(result["intercept"], 5.0, places=1)
        self.assertAlmostEqual(result["hedge_ratio"], 2.0, places=1)

        # Spread mean ≈ 0 and zero spread variance.
        self.assertAlmostEqual(result["mean"], 0.0, places=5)
        self.assertEqual(result["std"], 0.0)
        self.assertIsInstance(result["mean"], float)
        self.assertIsInstance(result["std"], float)
        self.assertIsInstance(result["cointegration_p"], float)
        self.assertIsInstance(result["stationary"], bool)
        self.assertIsInstance(result["warnings"], list)

        # Perfect cointegration: cointegration_p is 0.0 < 0.05 and the pair
        # is classified stationary.
        self.assertEqual(result["cointegration_p"], 0.0)
        self.assertTrue(result["stationary"])

        # Half-life is None for a zero-variance spread.
        self.assertIsNone(result["half_life"])

        # Expected warnings: zero spread variance and half-life
        # unavailable; the cointegration warning must NOT be present.
        self.assertEqual(
            result["warnings"],
            [
                "half-life unavailable or spread not mean-reverting",
                "zero spread variance",
            ],
        )

    # ------------------------------------------------------------------
    # Mean-reverting pair (AR(1) with phi = 0.5).
    # ------------------------------------------------------------------

    def test_mean_reverting_pair(self):
        """A pair built from an AR(1) spread yields a positive half-life, no warnings, and stationary=True."""
        rng = np.random.default_rng(42)
        n = 60
        spread = np.empty(n)
        spread[0] = 0.0
        for t in range(1, n):
            spread[t] = 0.5 * spread[t - 1] + rng.normal(0, 1.0)
        price_b = [100.0 + i * 0.5 for i in range(n)]
        price_a = [2.0 * pb + st for pb, st in zip(price_b, spread)]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        result = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        # Numeric outputs are native Python floats.
        self.assertIsInstance(result["intercept"], float)
        self.assertIsInstance(result["hedge_ratio"], float)
        self.assertIsInstance(result["mean"], float)
        self.assertIsInstance(result["std"], float)
        self.assertIsInstance(result["cointegration_p"], float)
        self.assertIsInstance(result["half_life"], float)
        self.assertIsInstance(result["stationary"], bool)

        # The spread is mean-reverting: half-life is a positive finite
        # number.
        self.assertGreater(result["half_life"], 0.0)
        self.assertTrue(np.isfinite(result["half_life"]))

        # The cointegration p-value is below 0.05 and the pair is stationary.
        self.assertLess(result["cointegration_p"], 0.05)
        self.assertTrue(result["stationary"])

        # No warnings for a well-behaved mean-reverting pair.
        self.assertEqual(result["warnings"], [])

    # ------------------------------------------------------------------
    # Non-cointegrated random-walk pair.
    # ------------------------------------------------------------------

    def test_non_cointegrated_pair(self):
        """Independent random walks are not cointegrated; the diagnostic warns."""
        rng = np.random.default_rng(0)
        price_a = np.cumsum(rng.normal(0, 1, 60)) + 100.0
        price_b = np.cumsum(rng.normal(0, 1, 60)) + 50.0
        a = _make_df("AAA", self.dates, list(price_a))
        b = _make_df("BBB", self.dates, list(price_b))
        df = pd.concat([a, b])

        result = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        # Cointegration p-value is at or above 0.05 and the pair is not
        # classified stationary.
        self.assertGreaterEqual(result["cointegration_p"], 0.05)
        self.assertFalse(result["stationary"])

        # The cointegration warning is present and the warnings list is
        # sorted alphabetically.
        self.assertIn(
            "cointegration p-value not below conventional 0.05 significance level (no threshold defined)",
            result["warnings"],
        )
        self.assertEqual(result["warnings"], sorted(result["warnings"]))

    # ------------------------------------------------------------------
    # Determinism and immutability.
    # ------------------------------------------------------------------

    def test_deterministic_same_input_same_output(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        first = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)
        second = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        self.assertEqual(first, second)

    def test_original_dataframe_unchanged(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b], ignore_index=True)
        snapshot = df.copy(deep=True)

        spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        pd.testing.assert_frame_equal(df, snapshot)
        self.assertEqual(len(df), 120)

    def test_warnings_list_sorted_alphabetically(self):
        """The warnings list is always sorted alphabetically."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])

        result = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=7)

        self.assertEqual(result["warnings"], sorted(result["warnings"]))
        self.assertEqual(len(result["warnings"]), 2)

    # ------------------------------------------------------------------
    # Input validation.
    # ------------------------------------------------------------------

    def test_pair_df_not_dataframe_raises_value_error(self):
        with self.assertRaises(ValueError):
            spread_diagnostics([1, 2, 3], "AAA", "BBB", "2024-03-01", 30)

    def test_missing_required_columns_raises_value_error(self):
        df = pd.DataFrame({"ticker": ["AAA", "BBB"], "date": pd.date_range("2024-01-01", periods=2)})
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "AAA", "BBB", "2024-03-01", 2)

    def test_empty_ticker_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "", "BBB", "2024-03-01", 30)
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "AAA", "   ", "2024-03-01", 30)

    def test_non_string_ticker_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])
        with self.assertRaises(ValueError):
            spread_diagnostics(df, 123, "BBB", "2024-03-01", 30)

    def test_invalid_as_of_date_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "AAA", "BBB", "not-a-date", 30)
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "AAA", "BBB", 20240101, 30)

    def test_invalid_window_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])
        for bad_window in [True, 3.5, "5", None, 0, -1]:
            with self.subTest(window=bad_window):
                with self.assertRaises(ValueError):
                    spread_diagnostics(df, "AAA", "BBB", "2024-03-01", bad_window)

    def test_missing_ticker_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        df = pd.concat([a, b])
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "CCC", "BBB", "2024-03-01", 30)

    def test_insufficient_observations_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates[:10], price_a[:10])
        b = _make_df("BBB", self.dates[:10], price_b[:10])
        df = pd.concat([a, b])
        with self.assertRaises(ValueError):
            spread_diagnostics(df, "AAA", "BBB", "2024-03-01", 30)


if __name__ == "__main__":
    unittest.main()