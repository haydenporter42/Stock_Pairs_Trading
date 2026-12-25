"""Tests for the Benjamini–Yekutieli multiple-testing correction module."""

import unittest

import pandas as pd
from statsmodels.stats.multitest import multipletests

from stock_pairs_trading.pairs.multiple_testing import benjamini_yekutieli_correction


class TestBenjaminiYekutieliCorrection(unittest.TestCase):
    def _make_df(self, pvals):
        return pd.DataFrame({"cointegration_p": pvals})

    def test_basic_qvalues_match_statsmodels(self):
        """q_value matches statsmodels multipletests with method='fdr_by'."""
        df = self._make_df([0.001, 0.008, 0.039, 0.042, 0.06, 0.074, 0.101, 0.72])
        result = benjamini_yekutieli_correction(df)

        _, expected, _, _ = multipletests(df["cointegration_p"], alpha=0.10, method="fdr_by")

        self.assertEqual(len(result), len(df))
        for i in range(len(df)):
            self.assertAlmostEqual(result["q_value"].iloc[i], expected[i])

    def test_default_fdr_uses_010(self):
        """Default FDR level (0.10) produces the standard BY adjustment."""
        df = self._make_df([0.05, 0.01, 0.5])
        result_default = benjamini_yekutieli_correction(df)
        result_custom = benjamini_yekutieli_correction(df, fdr=0.10)

        pd.testing.assert_frame_equal(result_default, result_custom)

    def test_custom_fdr_level(self):
        """Custom FDR level (0.05) matches statsmodels with that alpha."""
        df = self._make_df([0.001, 0.02, 0.3, 0.9])
        result = benjamini_yekutieli_correction(df, fdr=0.05)
        _, expected, _, _ = multipletests(df["cointegration_p"], alpha=0.05, method="fdr_by")

        for i in range(len(df)):
            self.assertAlmostEqual(result["q_value"].iloc[i], expected[i])
        # q-values with a stricter FDR are larger than with the default level.
        result_default = benjamini_yekutieli_correction(df)
        for i in range(len(df)):
            self.assertGreaterEqual(result["q_value"].iloc[i], result_default["q_value"].iloc[i])

    def test_empty_dataframe_returns_empty_with_new_columns(self):
        """An empty DataFrame returns an empty result with the new columns present."""
        df = pd.DataFrame({"cointegration_p": []})
        result = benjamini_yekutieli_correction(df)

        self.assertTrue(result.empty)
        self.assertIn("q_value", result.columns)
        self.assertIn("hypotheses", result.columns)

    def test_missing_pcol_raises_value_error(self):
        """A missing pcol column raises ValueError."""
        df = pd.DataFrame({"other_p": [0.1, 0.2]})
        with self.assertRaises(ValueError) as ctx:
            benjamini_yekutieli_correction(df, pcol="cointegration_p")
        self.assertIn("cointegration_p", str(ctx.exception))

    def test_negative_pvalue_raises_value_error(self):
        df = self._make_df([0.01, -0.5, 0.3])
        with self.assertRaises(ValueError):
            benjamini_yekutieli_correction(df)

    def test_pvalue_above_one_raises_value_error(self):
        df = self._make_df([0.01, 1.5, 0.3])
        with self.assertRaises(ValueError):
            benjamini_yekutieli_correction(df)

    def test_nan_pvalue_raises_value_error(self):
        df = self._make_df([0.01, float("nan"), 0.3])
        with self.assertRaises(ValueError):
            benjamini_yekutieli_correction(df)

    def test_invalid_fdr_raises_value_error(self):
        df = self._make_df([0.01, 0.02, 0.03])
        for bad_fdr in (0.0, -0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                benjamini_yekutieli_correction(df, fdr=bad_fdr)

    def test_invalid_fdr_type_raises_value_error(self):
        df = self._make_df([0.01, 0.02, 0.03])
        for bad_fdr in ("0.1", [0.1], None):
            with self.assertRaises(ValueError):
                benjamini_yekutieli_correction(df, fdr=bad_fdr)

    def test_non_dataframe_raises_value_error(self):
        with self.assertRaises(ValueError):
            benjamini_yekutieli_correction([{"cointegration_p": 0.1}])

    def test_duplicate_rows_treated_independently(self):
        """Each duplicate row is a separate hypothesis; identical p-values yield identical q-values."""
        df = self._make_df([0.01, 0.01, 0.01, 0.9])
        result = benjamini_yekutieli_correction(df)

        _, expected, _, _ = multipletests(df["cointegration_p"], alpha=0.10, method="fdr_by")

        # Rows 0-2 share the same raw p-value, so they must share the same q-value.
        self.assertAlmostEqual(result["q_value"].iloc[0], expected[0])
        self.assertAlmostEqual(result["q_value"].iloc[1], expected[1])
        self.assertAlmostEqual(result["q_value"].iloc[2], expected[2])
        self.assertEqual(result["q_value"].iloc[0], result["q_value"].iloc[1])
        self.assertEqual(result["q_value"].iloc[1], result["q_value"].iloc[2])
        # And the last (non-duplicate) row must also match statsmodels.
        self.assertAlmostEqual(result["q_value"].iloc[3], expected[3])

    def test_deterministic_ordering_preserved(self):
        """Output preserves the input row order regardless of p-value magnitude."""
        df = pd.DataFrame({
            "cointegration_p": [0.9, 0.001, 0.4, 0.02],
            "pair": ["A", "B", "C", "D"],
        })
        result = benjamini_yekutieli_correction(df)

        self.assertEqual(result["pair"].tolist(), ["A", "B", "C", "D"])
        self.assertEqual(len(result), len(df))

        _, expected, _, _ = multipletests(df["cointegration_p"], alpha=0.10, method="fdr_by")
        for i in range(len(df)):
            self.assertAlmostEqual(result["q_value"].iloc[i], expected[i])

    def test_raw_pvalue_column_unchanged(self):
        """The original pcol column is not modified."""
        df = self._make_df([0.05, 0.01, 0.5])
        original_p = df["cointegration_p"].copy()
        _ = benjamini_yekutieli_correction(df)

        pd.testing.assert_series_equal(df["cointegration_p"], original_p)

    def test_hypotheses_column_reflects_row_count(self):
        """The hypotheses column equals the total number of rows."""
        df = self._make_df([0.01, 0.02, 0.03, 0.04, 0.05])
        result = benjamini_yekutieli_correction(df)

        self.assertEqual(result["hypotheses"].iloc[0], 5)


if __name__ == "__main__":
    unittest.main()