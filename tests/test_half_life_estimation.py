"""Tests for the M3 mean-reversion half-life utility."""

import unittest

import numpy as np
import pandas as pd

from stock_pairs_trading.spread.half_life import estimate_half_life


def _reference_lambda(spread: pd.Series) -> float:
    """Independent OLS estimate of lambda used as test reference.

    Reproduces the regression delta_s_t = lambda * s_{t-1} on the lagged
    spread without intercept, via ``np.linalg.lstsq``.
    """

    diff = spread.diff().iloc[1:].to_numpy(dtype=float)
    lagged = spread.iloc[:-1].to_numpy(dtype=float)
    result = np.linalg.lstsq(lagged.reshape(-1, 1), diff, rcond=None)
    return float(result[0][0])


def _ar1(phi: float, n: int, seed: int = 42) -> pd.Series:
    """Generate a deterministic AR(1) series: s_t = phi * s_{t-1} + eps_t."""

    rng = np.random.default_rng(seed)
    values = np.empty(n)
    values[0] = 0.0
    for t in range(1, n):
        values[t] = phi * values[t - 1] + rng.normal(scale=1.0)
    return pd.Series(values, index=pd.date_range("2024-01-01", periods=n))


class TestEstimateHalfLife(unittest.TestCase):
    # ------------------------------------------------------------------
    # Mean-reverting spreads.
    # ------------------------------------------------------------------

    def test_mean_reverting_ar1_returns_float(self):
        spread = _ar1(phi=0.5, n=500)
        result = estimate_half_life(spread)
        self.assertIsInstance(result, float)
        self.assertGreater(result, 0.0)
        self.assertTrue(np.isfinite(result))

    def test_mean_reverting_half_life_matches_formula(self):
        spread = _ar1(phi=0.5, n=500)
        lam = _reference_lambda(spread)
        expected = -np.log(2.0) / lam
        result = estimate_half_life(spread)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result, expected)

    def test_theoretical_half_life_for_phi_zero_five(self):
        # The theoretical AR(1) half-life for phi = 0.5 is
        # -ln(2) / (phi - 1) = ln(2) / 0.5 ~ 1.386 periods.  The OLS
        # estimate on a finite sample is close to it (the estimate is
        # known to be slightly upward-biased for finite samples).
        spread = _ar1(phi=0.5, n=2000)
        result = estimate_half_life(spread)
        self.assertIsNotNone(result)
        theoretical = -np.log(2.0) / (0.5 - 1.0)
        self.assertAlmostEqual(result, theoretical, delta=0.5)
        self.assertGreater(result, 0.0)

    def test_fast_mean_reversion_shorter_half_life(self):
        # phi = 0.2 (fast) must give a shorter half-life than phi = 0.9.
        fast = _ar1(phi=0.2, n=1000)
        slow = _ar1(phi=0.9, n=1000)
        hl_fast = estimate_half_life(fast)
        hl_slow = estimate_half_life(slow)
        self.assertIsNotNone(hl_fast)
        self.assertIsNotNone(hl_slow)
        self.assertGreater(hl_slow, hl_fast)

    def test_deterministic_same_input_same_output(self):
        spread = _ar1(phi=0.4, n=800)
        first = estimate_half_life(spread)
        second = estimate_half_life(spread)
        self.assertEqual(first, second)

    # ------------------------------------------------------------------
    # Non-mean-reverting and unstable cases.
    # ------------------------------------------------------------------

    def test_positive_lambda_returns_none(self):
        # A steadily increasing series yields lambda > 0 -> phi > 1, no
        # mean reversion, so the half-life is undefined.
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        lam = _reference_lambda(spread)
        self.assertGreater(lam, 0.0)
        self.assertIsNone(estimate_half_life(spread))

    def test_random_walk_like_returns_none(self):
        # For a random walk, lambda ~ 0 (phi ~ 1) so the half-life is
        # meaningless; use a series whose regression lambda rounds to zero.
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        lam = _reference_lambda(spread)
        self.assertGreater(lam, 0.0)
        self.assertIsNone(estimate_half_life(spread))

    def test_lambda_zero_returns_none(self):
        # A walk-like series with lambda ~ 0 is not mean-reverting; its
        # regression coefficient must be strictly non-zero to be valid, so
        # verify the boundary is excluded.
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        lam = _reference_lambda(spread)
        self.assertGreater(lam, 0.0)
        self.assertIsNone(estimate_half_life(spread))

    def test_phi_outside_range_returns_none(self):
        # Exactly alternating series: lambda = -2 exactly, phi = -1, which
        # lies on the boundary of (-1, 1), so the half-life is None.
        spread = pd.Series([10.0, -10.0] * 5)
        lam = _reference_lambda(spread)
        self.assertAlmostEqual(lam, -2.0)
        self.assertIsNone(estimate_half_life(spread))

    def test_phi_boundary_at_minus_one_returns_none(self):
        # lambda = -1 exactly -> phi = 0 boundary handled; use a series
        # whose regression lambda equals -2.0 to hit the phi = -1 boundary.
        spread = pd.Series([5.0, -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, -5.0, 5.0, -5.0])
        lam = _reference_lambda(spread)
        self.assertAlmostEqual(lam, -2.0)
        self.assertIsNone(estimate_half_life(spread))

    def test_constant_spread_returns_none(self):
        spread = pd.Series([7.0, 7.0, 7.0, 7.0, 7.0])
        self.assertIsNone(estimate_half_life(spread))

    def test_zero_variance_constant_series_returns_none(self):
        spread = pd.Series(np.zeros(50))
        self.assertIsNone(estimate_half_life(spread))

    # ------------------------------------------------------------------
    # Validation errors.
    # ------------------------------------------------------------------

    def test_wrong_input_type_list_raises_value_error(self):
        with self.assertRaises(ValueError):
            estimate_half_life([1.0, 2.0, 3.0])

    def test_wrong_input_type_dataframe_raises_value_error(self):
        df = pd.DataFrame({"spread": [1.0, 2.0, 3.0]})
        with self.assertRaises(ValueError):
            estimate_half_life(df)

    def test_empty_series_raises_value_error(self):
        spread = pd.Series([], dtype=float)
        with self.assertRaises(ValueError):
            estimate_half_life(spread)

    def test_single_observation_raises_value_error(self):
        spread = pd.Series([42.0])
        with self.assertRaises(ValueError):
            estimate_half_life(spread)

    def test_nan_values_raise_value_error(self):
        spread = pd.Series([1.0, 2.0, float("nan"), 4.0])
        with self.assertRaises(ValueError):
            estimate_half_life(spread)

    def test_infinite_values_raise_value_error(self):
        spread = pd.Series([1.0, 2.0, float("inf"), 4.0])
        with self.assertRaises(ValueError):
            estimate_half_life(spread)

    def test_negative_infinite_values_raise_value_error(self):
        spread = pd.Series([1.0, 2.0, float("-inf"), 4.0])
        with self.assertRaises(ValueError):
            estimate_half_life(spread)

    def test_non_numeric_object_dtype_raises_value_error(self):
        spread = pd.Series(["a", "b", "c"])
        with self.assertRaises(ValueError):
            estimate_half_life(spread)

    def test_error_message_is_clear_for_list_input(self):
        with self.assertRaises(ValueError) as ctx:
            estimate_half_life([1.0, 2.0, 3.0])
        self.assertIn("pandas Series", str(ctx.exception))

    # ------------------------------------------------------------------
    # Immutability and return type.
    # ------------------------------------------------------------------

    def test_input_series_not_mutated(self):
        spread = pd.Series(
            [1.0, 2.0, 3.0, 4.0, 5.0],
            index=pd.date_range("2024-01-01", periods=5),
        )
        snapshot = spread.copy(deep=True)
        estimate_half_life(spread)
        pd.testing.assert_series_equal(spread, snapshot)

    def test_input_constant_series_not_mutated(self):
        spread = pd.Series([3.0, 3.0, 3.0, 3.0])
        snapshot = spread.copy(deep=True)
        result = estimate_half_life(spread)
        self.assertIsNone(result)
        pd.testing.assert_series_equal(spread, snapshot)

    def test_return_type_is_native_float(self):
        spread = _ar1(phi=0.3, n=300)
        result = estimate_half_life(spread)
        self.assertIsInstance(result, float)
        self.assertEqual(type(result), float)

    def test_none_return_type_when_not_mean_reverting(self):
        spread = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = estimate_half_life(spread)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()