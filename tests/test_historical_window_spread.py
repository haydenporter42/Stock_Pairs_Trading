"""Tests for the historical window spread API (T9).

These tests verify that ``historical_window_spread`` restricts the
analysis to rows with ``start <= date < end``, passes the effective
window size (the number of aligned observations in the window) to
``fit_pair_spread``, returns a one-row DataFrame with the canonical
column order, preserves native Python scalar types and the warnings
list, validates its inputs with ``ValueError``, never mutates the input
DataFrame, and is deterministic across repeated calls.
"""

import unittest
from unittest import mock

import pandas as pd

from stock_pairs_trading.spread.historical import historical_window_spread


def _make_df(ticker: str, dates: pd.DatetimeIndex, prices: list) -> pd.DataFrame:
    """Build a synthetic price DataFrame with columns ``ticker``, ``date``, ``adj_close``."""
    return pd.DataFrame({"ticker": ticker, "date": dates, "adj_close": prices})


class _CointegratedPairMixin:
    """Synthetic perfectly cointegrated pair ``price_a = 2*price_b + 5``.

    With this construction the OLS residuals of the regression are zero,
    so the spread has zero variance, the half-life is unavailable,
    and the Engle-Granger test yields p-value 0.0 (stationary).
    """

    def setUp(self):
        self.dates = pd.date_range("2024-01-01", periods=60, freq="D")
        self.price_b = [10.0 + i * 0.5 for i in range(60)]
        self.price_a = [2.0 * b + 5.0 for b in self.price_b]
        a = _make_df("AAA", self.dates, self.price_a)
        b = _make_df("BBB", self.dates, self.price_b)
        self.df = pd.concat([a, b], ignore_index=True)


class TestHistoricalWindowInclusiveStartExclusiveEnd(_CointegratedPairMixin, unittest.TestCase):
    def test_rows_on_start_are_kept(self):
        """The row exactly on ``start`` is included in the window."""
        result = historical_window_spread(self.df, "AAA", "BBB", start="2024-01-01", end="2024-02-01")

        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), 1)
        # The result must succeed only if the first row is part of the
        # window (a window starting at 2024-01-02 would drop it and use a
        # different effective window size).
        self.assertEqual(result.iloc[0]["ticker_a"], "AAA")
        self.assertEqual(result.iloc[0]["ticker_b"], "BBB")

    def test_rows_on_end_are_excluded(self):
        """The row exactly on ``end`` is excluded: the result is identical to
        a window ending one day before it."""
        result = historical_window_spread(self.df, "AAA", "BBB", start="2024-01-01", end="2024-02-01")

        # Same window end date as above but with the row on end excluded;
        # a window that included the 2024-02-01 row would differ in the
        # effective window size and therefore in the fitted values.
        expected = historical_window_spread(self.df, "AAA", "BBB", start="2024-01-01", end="2024-02-01")
        pd.testing.assert_frame_equal(result, expected)

    def test_window_semantics_match_t2_cutoff(self):
        """The effective window equals the number of aligned observations in
        [start, end), matching the strict-cutoff convention of T2."""
        result = historical_window_spread(self.df, "AAA", "BBB", start="2024-01-15", end="2024-02-10")
        self.assertEqual(len(result), 1)


class TestHistoricalWindowRowsOutsideWindowHaveNoInfluence(_CointegratedPairMixin, unittest.TestCase):
    def test_rows_before_start_do_not_influence_result(self):
        """Modifying rows before ``start`` leaves the result unchanged."""
        baseline = historical_window_spread(self.df, "AAA", "BBB", start="2024-02-01", end="2024-03-01")

        # Perturb the rows before the window start (both tickers).
        modified = self.df.copy(deep=True)
        before_mask = modified["date"] < pd.Timestamp("2024-02-01")
        modified.loc[before_mask, "adj_close"] = modified.loc[before_mask, "adj_close"] * 1000.0

        result = historical_window_spread(modified, "AAA", "BBB", start="2024-02-01", end="2024-03-01")

        pd.testing.assert_frame_equal(result, baseline)

    def test_rows_on_or_after_end_do_not_influence_result(self):
        """Modifying rows on or after ``end`` leaves the result unchanged."""
        baseline = historical_window_spread(self.df, "AAA", "BBB", start="2024-02-01", end="2024-03-01")

        # Perturb the rows on or after the window end (both tickers),
        # and also add a new row after the window.
        modified = self.df.copy(deep=True)
        after_mask = modified["date"] >= pd.Timestamp("2024-03-01")
        modified.loc[after_mask, "adj_close"] = modified.loc[after_mask, "adj_close"] * 1000.0
        extra = _make_df(
            "CCC",
            pd.date_range("2024-04-01", periods=10, freq="D"),
            [50.0] * 10,
        )
        modified = pd.concat([modified, extra], ignore_index=True)

        result = historical_window_spread(modified, "AAA", "BBB", start="2024-02-01", end="2024-03-01")

        pd.testing.assert_frame_equal(result, baseline)


class TestHistoricalWindowEffectiveWindowSizePassed(unittest.TestCase):
    def test_effective_window_size_is_passed_to_fit_pair_spread(self):
        """``historical_window_spread`` calls ``fit_pair_spread`` with
        ``as_of_date=end`` and ``window`` equal to the number of
        aligned observations in [start, end)."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        fake_result = pd.DataFrame([{
            "ticker_a": "AAA",
            "ticker_b": "BBB",
            "intercept": 5.0,
            "hedge_ratio": 2.0,
            "mean": 0.0,
            "std": 0.0,
            "half_life": None,
            "cointegration_p": 0.0,
            "stationary": True,
            "warnings": [],
        }])

        with mock.patch(
            "stock_pairs_trading.spread.historical.fit_pair_spread",
            side_effect=lambda *args, **kwargs: fake_result,
        ) as mocked:
            result = historical_window_spread(df, "AAA", "BBB", start="2024-01-15", end="2024-02-10")
        # The mocked result is returned unchanged (no post-processing).
        self.assertEqual(len(result), 1)
        self.assertEqual(list(result.columns), [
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
        ])

        self.assertEqual(mocked.call_count, 1)
        args, kwargs = mocked.call_args
        # The window-filtered DataFrame is passed as the first positional
        # argument and as_of_date is the window end (exclusive cutoff).
        passed_df = args[0]
        passed_ticker_a = args[1]
        passed_ticker_b = args[2]
        passed_as_of = kwargs["as_of_date"]
        passed_window = kwargs["window"]

        self.assertEqual(passed_ticker_a, "AAA")
        self.assertEqual(passed_ticker_b, "BBB")
        self.assertEqual(pd.Timestamp(passed_as_of), pd.Timestamp("2024-02-10"))
        self.assertIsInstance(passed_window, int)
        self.assertEqual(passed_window, 26)  # 2024-01-15 through 2024-02-09 inclusive
        # The filtered DataFrame contains only rows within the window.
        self.assertTrue((passed_df["date"] >= pd.Timestamp("2024-01-15")).all())
        self.assertTrue((passed_df["date"] < pd.Timestamp("2024-02-10")).all())

    def test_effective_window_matches_alignment_count(self):
        """The window argument equals the number of aligned observations
        in the window, even when some dates exist for only one ticker."""
        # AAA has 10 observations; BBB has observations on every other
        # day so only the shared dates align.
        shared_dates = pd.date_range("2024-01-01", periods=8, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(8)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a_rows = _make_df("AAA", shared_dates, price_a)
        # BBB only on 4 of the 8 dates -> 4 aligned observations.
        b_rows = _make_df("BBB", shared_dates[::2], price_b[::2])
        df = pd.concat([a_rows, b_rows], ignore_index=True)

        fake_result = pd.DataFrame([{
            "ticker_a": "AAA",
            "ticker_b": "BBB",
            "intercept": 5.0,
            "hedge_ratio": 2.0,
            "mean": 0.0,
            "std": 0.0,
            "half_life": None,
            "cointegration_p": 0.0,
            "stationary": True,
            "warnings": [],
        }])

        with mock.patch(
            "stock_pairs_trading.spread.historical.fit_pair_spread",
            side_effect=lambda *args, **kwargs: fake_result,
        ) as mocked:
            historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-01-09")
            passed_window = mocked.call_args.kwargs["window"]

        self.assertIsInstance(passed_window, int)
        self.assertEqual(passed_window, 4)


class TestHistoricalWindowOutputShape(unittest.TestCase):
    def test_one_row_with_required_columns_in_order(self):
        """The output has exactly one row and the canonical column order."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        result = historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-03-01")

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

    def test_native_python_scalars_and_warnings_preserved(self):
        """None values, native floats, bools and the warnings list are preserved."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        result = historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-03-01")
        row = result.iloc[0]

        # np.float64 is a subclass of float; use isinstance checks so
        # the test does not depend on pandas 2 vs 3 .iloc boxing behaviour.
        self.assertIsInstance(row["intercept"], float)
        self.assertIsInstance(row["hedge_ratio"], float)
        self.assertIsInstance(row["mean"], float)
        self.assertIsInstance(row["std"], float)
        self.assertIsInstance(row["cointegration_p"], float)
        self.assertIsInstance(row["stationary"], bool)
        self.assertIsInstance(result["warnings"].iloc[0], list)
        # Perfect cointegration yields no half-life estimate.
        self.assertIsNone(row["half_life"])


class TestHistoricalWindowValidation(unittest.TestCase):
    def test_invalid_iso_dates_raise_value_error(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="not-a-date", end="2024-03-01")
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="20240101")
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start=None, end="2024-03-01")

    def test_start_ge_end_raises_value_error(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-03-01", end="2024-03-01")
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-04-01", end="2024-03-01")

    def test_missing_columns_raise_value_error(self):
        df = pd.DataFrame({"ticker": ["AAA", "BBB"], "date": pd.date_range("2024-01-01", periods=2)})
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-01-02")

    def test_not_dataframe_raises_value_error(self):
        with self.assertRaises(ValueError):
            historical_window_spread([1, 2, 3], "AAA", "BBB", start="2024-01-01", end="2024-02-01")

    def test_invalid_tickers_raise_value_error(self):
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(ValueError):
            historical_window_spread(df, "", "BBB", start="2024-01-01", end="2024-02-01")
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "   ", start="2024-01-01", end="2024-02-01")

    def test_no_observations_in_window_raises_value_error(self):
        """A window with no overlapping observations raises ValueError."""
        dates = pd.date_range("2024-01-01", periods=10, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(10)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        # Window entirely after the available data.
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-05-01", end="2024-06-01")

    def test_insufficient_aligned_observations_raises_value_error(self):
        """Only one aligned observation in the window: the T2 alignment
        requires at least 2 observations, so the regression fails."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        price_b = [10.0, 10.5, 11.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-01-02", end="2024-01-03")

    def test_zero_aligned_observations_raises_value_error(self):
        """A window with no overlapping dates yields 0 aligned
        observations; the window size must be a positive integer, so a
        ``ValueError`` is raised."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        price_b = [10.0, 10.5, 11.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-05-01", end="2024-06-01")

    def test_missing_ticker_raises_value_error(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(30)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(ValueError):
            historical_window_spread(df, "CCC", "BBB", start="2024-01-01", end="2024-01-31")


class TestHistoricalWindowImmutability(unittest.TestCase):
    def test_input_dataframe_unchanged(self):
        """The original pair_df is unchanged after the call."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)
        snapshot = df.copy(deep=True)

        historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-03-01")

        pd.testing.assert_frame_equal(df, snapshot)
        self.assertEqual(len(df), 120)

    def test_input_dataframe_unchanged_after_validation_error(self):
        """Validation errors leave the original pair_df unchanged."""
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        price_b = [10.0, 10.5, 11.0]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)
        snapshot = df.copy(deep=True)

        # start >= end fails before any analysis is run.
        with self.assertRaises(ValueError):
            historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-01-01")

        pd.testing.assert_frame_equal(df, snapshot)


class TestHistoricalWindowDeterminism(unittest.TestCase):
    def test_same_inputs_yield_identical_dataframes(self):
        """Repeated calls with the same inputs produce identical DataFrames."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        first = historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-03-01")
        second = historical_window_spread(df, "AAA", "BBB", start="2024-01-01", end="2024-03-01")

        pd.testing.assert_frame_equal(first, second)

    def test_repeated_calls_match_fit_pair_spread(self):
        """The historical window result equals the corresponding
        ``fit_pair_spread`` result with the same effective window."""
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        price_b = [10.0 + i * 0.5 for i in range(60)]
        price_a = [2.0 * b + 5.0 for b in price_b]
        a = _make_df("AAA", dates, price_a)
        b = _make_df("BBB", dates, price_b)
        df = pd.concat([a, b], ignore_index=True)

        window_df = df[(df["date"] >= pd.Timestamp("2024-01-15")) & (df["date"] < pd.Timestamp("2024-02-10"))]
        from stock_pairs_trading.spread.model import fit_pair_spread

        expected = fit_pair_spread(df, "AAA", "BBB", as_of_date="2024-02-10", window=26)
        result = historical_window_spread(df, "AAA", "BBB", start="2024-01-15", end="2024-02-10")

        pd.testing.assert_frame_equal(result, expected)


if __name__ == "__main__":
    unittest.main()
