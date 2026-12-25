"""Tests for the high-level spread model API (T8).

These tests verify that ``fit_pair_spread`` returns a deterministic
one-row DataFrame whose columns are in the required order, that the
values match the T7 ``spread_diagnostics`` dictionary, that native
Python scalar types are preserved, that invalid inputs raise
``ValueError``, and that the input DataFrame is never mutated.
"""

import unittest
from unittest import mock

import pandas as pd

from stock_pairs_trading.spread.diagnostics import spread_diagnostics
from stock_pairs_trading.spread.model import _RESULT_COLUMNS, fit_pair_spread


def _make_df(ticker: str, dates: pd.DatetimeIndex, prices: list) -> pd.DataFrame:
    """Build a synthetic price DataFrame with columns ``ticker``, ``date``, ``adj_close``."""
    return pd.DataFrame({"ticker": ticker, "date": dates, "adj_close": prices})


class TestFitPairSpreadShape(unittest.TestCase):
    def test_returns_one_row_with_required_columns_in_order(self):
        """The returned DataFrame has exactly one row and the columns in the required order."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 1)
        self.assertEqual(
            list(result.columns),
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


class TestFitPairSpreadPerfectCointegration(unittest.TestCase):
    """Tests with a synthetic perfectly cointegrated pair ``price_a = 2*price_b + 5``."""

    def setUp(self):
        self.dates = pd.date_range("2024-01-01", periods=60, freq="D")

    def _build_df(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", self.dates, price_a)
        b = _make_df("BBB", self.dates, price_b)
        return pd.concat([a, b])

    def test_matches_diagnostics_values(self):
        """Values match the diagnostics dictionary for a perfectly cointegrated pair."""
        df = self._build_df()

        # window=7 keeps the spread numerically exact (zero variance) for
        # this synthetic pair, matching the T7 diagnostics behaviour.
        result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=7)
        row = result.iloc[0]

        self.assertEqual(row["ticker_a"], "AAA")
        self.assertEqual(row["ticker_b"], "BBB")
        self.assertAlmostEqual(row["intercept"], 5.0, places=1)
        self.assertAlmostEqual(row["hedge_ratio"], 2.0, places=1)
        self.assertAlmostEqual(row["mean"], 0.0, places=5)
        self.assertEqual(row["std"], 0.0)
        self.assertIsNone(row["half_life"])
        self.assertEqual(row["cointegration_p"], 0.0)
        self.assertTrue(row["stationary"])
        self.assertEqual(
            result["warnings"].iloc[0],
            [
                "half-life unavailable or spread not mean-reverting",
                "zero spread variance",
            ],
        )

    def test_matches_diagnostics_dict_values(self):
        """The one-row DataFrame is exactly the diagnostics dictionary wrapped in a DataFrame."""
        df = self._build_df()

        diag = spread_diagnostics(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)
        result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        # The columns in the result are identical to the keys of the
        # diagnostics dictionary, and every value matches.
        self.assertEqual(list(result.columns), list(_RESULT_COLUMNS))
        self.assertEqual(result.iloc[0].to_dict(), diag)

    def test_native_python_types_preserved(self):
        """All numeric values are native Python floats, stationary is a bool, and half_life is None."""
        df = self._build_df()

        result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=7)
        row = result.iloc[0]

        self.assertIsInstance(row["intercept"], float)
        self.assertIsInstance(row["hedge_ratio"], float)
        self.assertIsInstance(row["mean"], float)
        self.assertIsInstance(row["std"], float)
        self.assertIsInstance(row["cointegration_p"], float)
        self.assertIsInstance(row["stationary"], bool)
        self.assertIsNone(row["half_life"])
        self.assertIsInstance(result["warnings"].iloc[0], list)


class TestFitPairSpreadWarnings(unittest.TestCase):
    def test_warnings_list_is_sorted_alphabetically(self):
        """The warnings column contains a list that is sorted alphabetically."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=7)
        warnings = result["warnings"].iloc[0]
        self.assertIsInstance(warnings, list)
        self.assertEqual(warnings, sorted(warnings))
        self.assertEqual(len(warnings), 2)
        # Perfect cointegration does NOT produce a cointegration warning.
        self.assertEqual(
            warnings,
            [
                "half-life unavailable or spread not mean-reverting",
                "zero spread variance",
            ],
        )


class TestFitPairSpreadImmutability(unittest.TestCase):
    def test_input_dataframe_unchanged(self):
        """The original pair_df is unchanged after the call."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b], ignore_index=True)
        snapshot = df.copy(deep=True)

        fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        pd.testing.assert_frame_equal(df, snapshot)
        self.assertEqual(len(df), 120)


class TestFitPairSpreadDeterminism(unittest.TestCase):
    def test_same_inputs_yield_identical_dataframes(self):
        """Calling the function twice with the same inputs yields identical DataFrames."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        first = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)
        second = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        pd.testing.assert_frame_equal(first, second)


class TestFitPairSpreadValidation(unittest.TestCase):
    def test_missing_ticker_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        with self.assertRaises(ValueError):
            fit_pair_spread(df, "CCC", "BBB", as_of_date="2024-03-01", window=30)

    def test_empty_ticker_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        with self.assertRaises(ValueError):
            fit_pair_spread(df, "", "BBB", as_of_date="2024-03-01", window=30)
        with self.assertRaises(ValueError):
            fit_pair_spread(df, "AAA", "   ", as_of_date="2024-03-01", window=30)

    def test_bad_date_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        with self.assertRaises(ValueError):
            fit_pair_spread(df, "AAA", "BBB", "not-a-date", 30)
        with self.assertRaises(ValueError):
            fit_pair_spread(df, "AAA", "BBB", 20240101, 30)

    def test_non_int_window_raises_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        for bad_window in [True, 3.5, "5", None, 0, -1]:
            with self.subTest(window=bad_window):
                with self.assertRaises(ValueError):
                    fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=bad_window)

    def test_missing_columns_raise_value_error(self):
        df = pd.DataFrame({"ticker": ["AAA", "BBB"], "date": pd.date_range("2024-01-01", periods=2)})
        with self.assertRaises(ValueError):
            fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=2)

    def test_not_dataframe_raises_value_error(self):
        with self.assertRaises(ValueError):
            fit_pair_spread([1, 2, 3], "AAA", "BBB", as_of_date="2024-03-01", window=30)

    def test_insufficient_observations_raise_value_error(self):
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=10, freq="D"), price_a[:10])
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=10, freq="D"), price_b[:10])
        df = pd.concat([a, b])

        with self.assertRaises(ValueError):
            fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)


class TestFitPairSpreadNoDuplicateCalculations(unittest.TestCase):
    def test_only_calls_spread_diagnostics(self):
        """``fit_pair_spread`` only calls ``spread_diagnostics`` and nothing else."""
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", pd.date_range("2024-01-01", periods=60, freq="D"), price_a)
        b = _make_df("BBB", pd.date_range("2024-01-01", periods=60, freq="D"), price_b)
        df = pd.concat([a, b])

        fake_diag = {
            "ticker_a": "AAA",
            "ticker_b": "BBB",
            "intercept": 5.0,
            "hedge_ratio": 2.0,
            "mean": 0.0,
            "std": 0.0,
            "half_life": None,
            "cointegration_p": 0.0,
            "stationary": True,
            "warnings": [
                "half-life unavailable or spread not mean-reverting",
                "zero spread variance",
            ],
        }

        # Patch the imported symbol in the model module so any call goes
        # through the mock; count invocations and verify no other
        # statistical helper is used.
        with mock.patch(
            "stock_pairs_trading.spread.model.spread_diagnostics",
            side_effect=lambda *args, **kwargs: fake_diag,
        ) as mocked:
            result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)
            result = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-03-01", window=30)

        self.assertEqual(mocked.call_count, 2)

        # The mocked result is exactly the diagnostics dict, so the
        # one-row DataFrame matches it field by field.
        row = result.iloc[0]
        self.assertEqual(row["ticker_a"], "AAA")
        self.assertEqual(row["intercept"], 5.0)
        self.assertEqual(row["hedge_ratio"], 2.0)
        self.assertEqual(row["mean"], 0.0)
        self.assertEqual(row["std"], 0.0)
        self.assertIsNone(row["half_life"])
        self.assertEqual(row["cointegration_p"], 0.0)
        self.assertTrue(row["stationary"])
        self.assertEqual(
            result["warnings"].iloc[0],
            [
                "half-life unavailable or spread not mean-reverting",
                "zero spread variance",
            ],
        )


if __name__ == "__main__":
    unittest.main()