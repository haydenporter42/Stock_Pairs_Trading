"""Tests for the M3 OLS regression utility."""

import unittest

import numpy as np
import pandas as pd

from stock_pairs_trading.spread.regression import ols_regression


def _make_aligned(price_a, price_b):
    """Build a minimal aligned DataFrame with columns date, price_a, price_b."""
    dates = pd.date_range("2024-01-01", periods=len(price_a), freq="D")
    return pd.DataFrame({"date": dates, "price_a": price_a, "price_b": price_b})


class TestOlsRegression(unittest.TestCase):
    def test_exact_linear_relationship(self):
        # price_a = 2 * price_b + 5 => intercept=5, hedge_ratio=2.
        price_b = [10.0, 12.0, 15.0, 20.0, 25.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        df = _make_aligned(price_a, price_b)
        intercept, hedge_ratio = ols_regression(df)
        self.assertAlmostEqual(intercept, 5.0, places=8)
        self.assertAlmostEqual(hedge_ratio, 2.0, places=8)

    def test_noisy_linear_relationship_matches_reference(self):
        # Build a reference OLS with numpy and compare.
        rng = np.random.default_rng(42)
        price_b = np.abs(rng.normal(loc=50.0, scale=10.0, size=200)) + 1e-6
        noise = rng.normal(scale=0.5, size=200)
        price_a = 1.5 * price_b + 3.0 + noise

        X = np.column_stack((np.ones(len(price_b)), price_b))
        expected, _, _, _ = np.linalg.lstsq(X, price_a, rcond=None)

        df = _make_aligned(list(price_a), list(price_b))
        intercept, hedge_ratio = ols_regression(df)
        self.assertAlmostEqual(intercept, float(expected[0]), delta=1e-9)
        self.assertAlmostEqual(hedge_ratio, float(expected[1]), delta=1e-9)

    def test_negative_hedge_ratio(self):
        # price_a = 100 - price_b gives all positive prices with slope -1.
        price_b = [10.0, 20.0, 30.0, 40.0, 50.0]
        price_a = [100.0 - b for b in price_b]
        self.assertTrue(all(v > 0 for v in price_a))
        df = _make_aligned(price_a, price_b)
        intercept, hedge_ratio = ols_regression(df)
        self.assertAlmostEqual(intercept, 100.0, places=8)
        self.assertAlmostEqual(hedge_ratio, -1.0, places=8)

    def test_zero_hedge_ratio(self):
        # price_a uncorrelated with price_b but both positive => slope ~0.
        price_b = [10.0, 20.0, 30.0, 40.0, 50.0]
        price_a = [50.0, 30.0, 50.0, 30.0, 50.0]
        self.assertTrue(all(v > 0 for v in price_a))
        df = _make_aligned(price_a, price_b)
        intercept, hedge_ratio = ols_regression(df)
        self.assertAlmostEqual(hedge_ratio, 0.0, places=8)

    def test_constant_price_a_raises(self):
        df = _make_aligned([7.0] * 5, [10.0, 12.0, 15.0, 20.0, 25.0])
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_constant_price_b_raises(self):
        df = _make_aligned([10.0, 12.0, 15.0, 20.0, 25.0], [7.0] * 5)
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_insufficient_observations_single_row(self):
        df = _make_aligned([10.0], [20.0])
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_empty_input_raises(self):
        df = _make_aligned([], [])
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_nan_values_raise(self):
        df = _make_aligned([10.0, float("nan"), 12.0, 13.0], [20.0, 21.0, 22.0, 23.0])
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_infinite_values_raise(self):
        df = _make_aligned([10.0, float("inf"), 12.0, 13.0], [20.0, 21.0, 22.0, 23.0])
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_non_positive_values_raise(self):
        df = _make_aligned([10.0, -1.0, 12.0, 13.0], [20.0, 21.0, 22.0, 23.0])
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_missing_required_columns_raises(self):
        df = pd.DataFrame({"price_a": [10.0, 11.0, 12.0], "price_b": [20.0, 21.0, 22.0]})
        with self.assertRaises(ValueError):
            ols_regression(df)

    def test_non_dataframe_input_raises(self):
        for bad_input in [None, [1, 2, 3], "not a dataframe"]:
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ValueError):
                    ols_regression(bad_input)

    def test_input_dataframe_not_mutated(self):
        price_b = [10.0, 12.0, 15.0, 20.0, 25.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        df = _make_aligned(price_a, price_b)
        snapshot = df.copy(deep=True)
        ols_regression(df)
        pd.testing.assert_frame_equal(df, snapshot)


if __name__ == "__main__":
    unittest.main()