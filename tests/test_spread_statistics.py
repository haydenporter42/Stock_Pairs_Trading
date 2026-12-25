"""Tests for the M3 spread statistics utility."""

import unittest

import numpy as np
import pandas as pd

from stock_pairs_trading.spread.statistics import spread_statistics


class TestSpreadStatistics(unittest.TestCase):
    def test_known_series_mean_and_sample_std(self):
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = spread_statistics(spread)
        expected_mean = 3.0
        expected_std = float(np.std([1.0, 2.0, 3.0, 4.0, 5.0], ddof=1))
        self.assertAlmostEqual(result["mean"], expected_mean)
        self.assertAlmostEqual(result["std"], expected_std)

    def test_two_observation_series(self):
        spread = pd.Series([10.0, 20.0])
        result = spread_statistics(spread)
        expected_mean = 15.0
        expected_std = float(np.std([10.0, 20.0], ddof=1))
        self.assertAlmostEqual(result["mean"], expected_mean)
        self.assertAlmostEqual(result["std"], expected_std)

    def test_zero_variance_series(self):
        spread = pd.Series([7.0, 7.0, 7.0, 7.0])
        result = spread_statistics(spread)
        self.assertAlmostEqual(result["mean"], 7.0)
        self.assertAlmostEqual(result["std"], 0.0)

    def test_negative_and_positive_values(self):
        spread = pd.Series([-5.0, 0.0, 2.0, 8.0])
        result = spread_statistics(spread)
        expected_mean = 1.25
        expected_std = float(np.std([-5.0, 0.0, 2.0, 8.0], ddof=1))
        self.assertAlmostEqual(result["mean"], expected_mean)
        self.assertAlmostEqual(result["std"], expected_std)

    def test_nan_values_raise_value_error(self):
        spread = pd.Series([1.0, 2.0, float("nan"), 4.0])
        with self.assertRaises(ValueError):
            spread_statistics(spread)

    def test_infinite_values_raise_value_error(self):
        spread = pd.Series([1.0, 2.0, float("inf"), 4.0])
        with self.assertRaises(ValueError):
            spread_statistics(spread)

    def test_negative_infinite_values_raise_value_error(self):
        spread = pd.Series([1.0, 2.0, float("-inf"), 4.0])
        with self.assertRaises(ValueError):
            spread_statistics(spread)

    def test_empty_series_raises_value_error(self):
        spread = pd.Series([], dtype=float)
        with self.assertRaises(ValueError):
            spread_statistics(spread)

    def test_single_observation_raises_value_error(self):
        spread = pd.Series([42.0])
        with self.assertRaises(ValueError):
            spread_statistics(spread)

    def test_wrong_input_type_list_raises_value_error(self):
        with self.assertRaises(ValueError):
            spread_statistics([1.0, 2.0, 3.0])

    def test_wrong_input_type_dataframe_raises_value_error(self):
        df = pd.DataFrame({"spread": [1.0, 2.0, 3.0]})
        with self.assertRaises(ValueError):
            spread_statistics(df)

    def test_non_numeric_object_dtype_raises_value_error(self):
        spread = pd.Series(["a", "b", "c"])
        with self.assertRaises(ValueError):
            spread_statistics(spread)

    def test_input_series_not_mutated(self):
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        snapshot = spread.copy(deep=True)
        spread_statistics(spread)
        pd.testing.assert_series_equal(spread, snapshot)

    def test_output_dict_keys_and_native_floats(self):
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = spread_statistics(spread)
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), {"mean", "std"})
        self.assertIsInstance(result["mean"], float)
        self.assertIsInstance(result["std"], float)

    def test_output_matches_pandas_statistics(self):
        spread = pd.Series([2.0, -1.0, 4.0, 9.0, -3.0, 1.0])
        result = spread_statistics(spread)
        self.assertAlmostEqual(result["mean"], float(spread.mean()))
        self.assertAlmostEqual(result["std"], float(spread.std(ddof=1)))


if __name__ == "__main__":
    unittest.main()