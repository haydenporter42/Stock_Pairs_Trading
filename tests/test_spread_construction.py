"""Tests for the M3 spread construction utility."""

import unittest

import numpy as np
import pandas as pd

from stock_pairs_trading.spread.spread import construct_spread


def _make_aligned(price_a, price_b):
    """Build a minimal aligned DataFrame with columns date, price_a, price_b."""
    dates = pd.date_range("2024-01-01", periods=len(price_a), freq="D")
    return pd.DataFrame({"date": dates, "price_a": price_a, "price_b": price_b})


class TestConstructSpread(unittest.TestCase):
    def test_exact_synthetic_relationship_zero_spread(self):
        # price_a = 2*price_b + 5 with intercept=5, hedge_ratio=2 => spread = 0.
        price_b = [10.0, 12.0, 15.0, 20.0, 25.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 5.0, 2.0)
        self.assertTrue(np.allclose(spread, 0.0, atol=1e-10))

    def test_positive_hedge_ratio_with_nonzero_intercept(self):
        # spread = price_a - (intercept + hedge_ratio * price_b).
        price_b = [10.0, 20.0, 30.0, 40.0]
        price_a = [1.5 * b + 3.0 for b in price_b]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 3.0, 1.5)
        expected = [
            price_a[i] - (3.0 + 1.5 * price_b[i]) for i in range(len(price_b))
        ]
        np.testing.assert_allclose(spread.to_numpy(), expected, atol=1e-10)

    def test_negative_hedge_ratio_zero_intercept(self):
        # intercept=0, hedge_ratio=-1 => spread = price_a + price_b.
        price_b = [10.0, 20.0, 30.0, 40.0]
        price_a = [25.0, 30.0, 35.0, 45.0]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 0.0, -1.0)
        expected = [price_a[i] + price_b[i] for i in range(len(price_b))]
        np.testing.assert_allclose(spread.to_numpy(), expected, atol=1e-10)

    def test_zero_hedge_ratio(self):
        # hedge_ratio=0 => spread = price_a - intercept.
        price_b = [10.0, 20.0, 30.0, 40.0]
        price_a = [7.0, 8.0, 9.0, 10.0]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 2.0, 0.0)
        expected = [price_a[i] - 2.0 for i in range(len(price_b))]
        np.testing.assert_allclose(spread.to_numpy(), expected, atol=1e-10)

    def test_intercept_only_hedge_ratio_zero(self):
        price_b = [10.0, 20.0, 30.0]
        price_a = [5.0, 6.0, 7.0]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 0.0, 0.0)
        np.testing.assert_allclose(
            spread.to_numpy(), price_a, atol=1e-12
        )

    def test_invalid_intercept_bool_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, True, 2.0)

    def test_invalid_hedge_ratio_bool_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, False)

    def test_invalid_intercept_nan_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, float("nan"), 2.0)

    def test_invalid_hedge_ratio_nan_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, float("nan"))

    def test_invalid_intercept_inf_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, float("inf"), 2.0)

    def test_invalid_hedge_ratio_inf_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, float("inf"))

    def test_invalid_intercept_string_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, "5", 2.0)

    def test_invalid_hedge_ratio_none_raises(self):
        df = _make_aligned([10.0, 11.0], [20.0, 21.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, None)

    def test_nan_price_a_raises(self):
        df = _make_aligned([10.0, float("nan"), 12.0], [20.0, 21.0, 22.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_infinite_price_a_raises(self):
        df = _make_aligned([10.0, float("inf"), 12.0], [20.0, 21.0, 22.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_nan_price_b_raises(self):
        df = _make_aligned([10.0, 11.0, 12.0], [20.0, float("nan"), 22.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_infinite_price_b_raises(self):
        df = _make_aligned([10.0, 11.0, 12.0], [20.0, float("inf"), 22.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_non_positive_price_a_raises(self):
        df = _make_aligned([10.0, -1.0, 12.0], [20.0, 21.0, 22.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_non_positive_price_b_raises(self):
        df = _make_aligned([10.0, 11.0, 12.0], [20.0, 0.0, 22.0])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_empty_dataframe_raises(self):
        df = _make_aligned([], [])
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_missing_required_columns_raises(self):
        df = pd.DataFrame({"price_a": [10.0, 11.0], "price_b": [20.0, 21.0]})
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_missing_date_column_raises(self):
        df = pd.DataFrame({"price_a": [10.0], "price_b": [20.0]})
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_duplicate_dates_raise(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame(
            {
                "date": [dates[0], dates[0], dates[1]],
                "price_a": [10.0, 11.0, 12.0],
                "price_b": [20.0, 21.0, 22.0],
            }
        )
        with self.assertRaises(ValueError):
            construct_spread(df, 5.0, 2.0)

    def test_non_dataframe_input_raises(self):
        for bad_input in [None, [1, 2, 3], "not a dataframe"]:
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ValueError):
                    construct_spread(bad_input, 5.0, 2.0)

    def test_input_dataframe_not_mutated(self):
        price_b = [10.0, 12.0, 15.0, 20.0, 25.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        df = _make_aligned(price_a, price_b)
        snapshot = df.copy(deep=True)
        construct_spread(df, 5.0, 2.0)
        pd.testing.assert_frame_equal(df, snapshot)

    def test_output_index_name_and_dtype(self):
        price_b = [10.0, 12.0, 15.0, 20.0, 25.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 5.0, 2.0)
        self.assertIsInstance(spread, pd.Series)
        self.assertEqual(spread.index.name, "date")
        self.assertTrue(pd.api.types.is_float_dtype(spread))
        self.assertEqual(len(spread), len(df))

    def test_output_preserves_chronological_order(self):
        price_b = [10.0, 20.0, 30.0]
        price_a = [30.0, 20.0, 10.0]
        df = _make_aligned(price_a, price_b)
        spread = construct_spread(df, 0.0, 0.0)
        np.testing.assert_allclose(
            spread.to_numpy(), [30.0, 20.0, 10.0], atol=1e-12
        )
        self.assertEqual(spread.index.tolist(), df["date"].tolist())


if __name__ == "__main__":
    unittest.main()