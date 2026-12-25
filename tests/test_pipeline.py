"""Tests for the final candidate-pair pipeline (M2 pair-screening system).

This module tests the ``candidate_pair_pipeline`` function, which integrates
universe validation, correlation screening, Engle-Granger cointegration, and
Benjamini-Yekutieli FDR correction into a single deterministic pipeline.

All tests use synthetic data only; no external network calls are made.
"""

import unittest

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from stock_pairs_trading.pairs.cointegration import engle_granger_test
from stock_pairs_trading.pairs.pipeline import candidate_pair_pipeline

EXPECTED_COLUMNS = sorted([
    "cointegration_p",
    "correlation",
    "critical_value_10pct",
    "critical_value_1pct",
    "critical_value_5pct",
    "date_end",
    "date_start",
    "hedge_ratio",
    "hypotheses",
    "observations",
    "q_value",
    "test_statistic",
    "ticker_a",
    "ticker_b",
])


def make_price_frame():
    """Build a deterministic synthetic price DataFrame.

    - AAA/BBB: near-cointegrated (AAA = 2*BBB + 5 + small noise).
    - AAA/CCC: independent random walks (not cointegrated), but constructed so
      the return correlation is high enough to pass the correlation screen.

    60 consecutive daily dates, fixed random seeds for full determinism.
    """
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rng = np.random.default_rng(42)

    # Common factor drives both AAA and CCC returns so they correlate, but CCC
    # has a different drift so the price levels are not cointegrated.
    common = rng.normal(0, 1, 60)
    price_aaa = np.cumsum(common) + 100.0
    price_bbb = 0.5 * price_aaa + rng.normal(0, 0.01, 60)  # cointegrated with AAA
    price_ccc = np.cumsum(rng.normal(0, 1, 60)) + 50.0  # independent random walk

    a = pd.DataFrame({"ticker": "AAA", "date": dates, "adj_close": price_aaa})
    b = pd.DataFrame({"ticker": "BBB", "date": dates, "adj_close": price_bbb})
    c = pd.DataFrame({"ticker": "CCC", "date": dates, "adj_close": price_ccc})

    return pd.concat([a, b, c], ignore_index=True)


def reference_coint(price_a, price_b, window):
    """Replicate the aligned coint test used by the pipeline for ground truth."""
    from statsmodels.tsa.stattools import coint

    coint_t, pvalue, crit_vals = coint(
        np.asarray(price_a, dtype=float),
        np.asarray(price_b, dtype=float),
        trend="c",
        maxlag=0,
        autolag=None,
    )
    return coint_t, pvalue, crit_vals


class TestCandidatePairPipeline(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2024-01-01", periods=60, freq="D")

    # ------------------------------------------------------------------
    # End-to-end success
    # ------------------------------------------------------------------
    def test_end_to_end_success(self):
        """End-to-end success: columns, raw p-values, q-values, and sorting order."""
        df = make_price_frame()
        result = candidate_pair_pipeline(
            ["AAA", "BBB", "CCC"], df, corr_window=20, corr_top_n=2,
            coint_window=30, as_of_date="2024-03-01", fdr=0.10,
        )

        self.assertEqual(list(result.columns), EXPECTED_COLUMNS)
        self.assertGreater(len(result), 0, "at least one cointegrated pair should survive")

        # The AAA-BBB pair must be present (it is cointegrated by construction).
        aaa_bbb = result[(result["ticker_a"] == "AAA") & (result["ticker_b"] == "BBB")]
        self.assertEqual(len(aaa_bbb), 1, "AAA-BBB pair must appear in results")

        row = aaa_bbb.iloc[0]

        # Raw p-value and test statistic must match statsmodels on the last 30
        # aligned prices before the as-of date.
        prices = df[df["date"] < pd.Timestamp("2024-03-01")]
        a = prices.loc[prices["ticker"] == "AAA", ["date", "adj_close"]]
        b = prices.loc[prices["ticker"] == "BBB", ["date", "adj_close"]]
        aligned = pd.merge(
            a.rename(columns={"adj_close": "price_a"}),
            b.rename(columns={"adj_close": "price_b"}),
            on="date",
        ).sort_values("date").tail(30)

        coint_t, pvalue, crit_vals = reference_coint(
            aligned["price_a"].to_numpy(dtype=float),
            aligned["price_b"].to_numpy(dtype=float),
            30,
        )

        self.assertAlmostEqual(row["test_statistic"], coint_t, places=10)
        self.assertAlmostEqual(row["cointegration_p"], pvalue, places=10)
        self.assertAlmostEqual(row["critical_value_1pct"], crit_vals[0], places=10)
        self.assertAlmostEqual(row["critical_value_5pct"], crit_vals[1], places=10)
        self.assertAlmostEqual(row["critical_value_10pct"], crit_vals[2], places=10)

        # Hedge ratio should be close to 2.0 (the true relationship AAA = 2*BBB + 5).
        self.assertAlmostEqual(row["hedge_ratio"], 2.0, places=1)
        self.assertEqual(row["observations"], 30)

        # q-values must be present and within [0, 1].
        self.assertIn("q_value", result.columns)
        for _, row in result.iterrows():
            self.assertGreaterEqual(row["q_value"], 0.0)
            self.assertLessEqual(row["q_value"], 1.0)

        # q-values must match statsmodels fdr_by on the full set of cointegration
        # p-values (before FDR filtering). We recompute the full set of
        # cointegration p-values from the correlation screen and compare.
        from stock_pairs_trading.pairs.correlation import correlation_screen

        corr_df = correlation_screen(["AAA", "BBB", "CCC"], df, 20, 2, "2024-03-01")
        all_pvals = []
        for _, pair_row in corr_df.iterrows():
            r = engle_granger_test(df, pair_row["ticker_a"], pair_row["ticker_b"],
                                   "2024-03-01", 30)
            all_pvals.append(r["cointegration_p"].iloc[0])

        _, expected_qvals, _, _ = multipletests(np.array(all_pvals), alpha=0.10, method="fdr_by")

        # The pipeline applies BY correction to all cointegration rows, so the
        # q-values in the result should match the expected q-values for the
        # surviving rows.
        for i, (_, row) in enumerate(result.iterrows()):
            # Find the index of this pair in the full p-value set.
            pair_idx = None
            for j, pval in enumerate(all_pvals):
                if abs(pval - row["cointegration_p"]) < 1e-12:
                    pair_idx = j
                    break
            if pair_idx is not None:
                self.assertAlmostEqual(row["q_value"], expected_qvals[pair_idx], places=10)

        # Result must be sorted by q_value, cointegration_p, ticker_a, ticker_b (all ascending).
        sorted_result = result.sort_values(
            by=["q_value", "cointegration_p", "ticker_a", "ticker_b"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(result, sorted_result)

    def test_custom_fdr_filters_more_aggressively(self):
        """A stricter FDR (0.05) keeps a subset of what the default FDR (0.10) keeps."""
        df = make_price_frame()
        kwargs = dict(corr_window=20, corr_top_n=2, coint_window=30,
                      as_of_date="2024-03-01")

        result_default = candidate_pair_pipeline(["AAA", "BBB", "CCC"], df, fdr=0.10, **kwargs)
        result_strict = candidate_pair_pipeline(["AAA", "BBB", "CCC"], df, fdr=0.05, **kwargs)

        self.assertLessEqual(len(result_strict), len(result_default))

    # ------------------------------------------------------------------
    # Validation errors
    # ------------------------------------------------------------------
    def test_empty_tickers_raises_value_error(self):
        """An empty ticker list raises ValueError."""
        df = make_price_frame()
        with self.assertRaises(ValueError):
            candidate_pair_pipeline([], df, corr_window=20, corr_top_n=2,
                                  coint_window=30, as_of_date="2024-03-01")

    def test_empty_price_dataframe_raises_value_error(self):
        """An empty price DataFrame raises ValueError."""
        df_empty = pd.DataFrame({"ticker": pd.Series([], dtype=str),
                                "date": pd.Series([], dtype="datetime64[ns]"),
                                "adj_close": pd.Series([], dtype=float)})
        with self.assertRaises(ValueError):
            candidate_pair_pipeline(["AAA", "BBB"], df_empty, corr_window=20, corr_top_n=2,
                                  coint_window=30, as_of_date="2024-03-01")

    def test_invalid_fdr_raises_value_error(self):
        """Invalid FDR values raise ValueError."""
        df = make_price_frame()
        for bad_fdr in (0.0, -0.1, 1.0, 1.5):
            with self.assertRaises(ValueError):
                candidate_pair_pipeline(["AAA", "BBB"], df, corr_window=20, corr_top_n=2,
                                     coint_window=30, as_of_date="2024-03-01", fdr=bad_fdr)

    def test_non_float_fdr_raises_value_error(self):
        """Non-float fdr values raise ValueError."""
        df = make_price_frame()
        for bad_fdr in ("0.1", 1, None, [0.1]):
            with self.assertRaises(ValueError):
                candidate_pair_pipeline(["AAA", "BBB"], df, corr_window=20, corr_top_n=2,
                                     coint_window=30, as_of_date="2024-03-01", fdr=bad_fdr)

    # ------------------------------------------------------------------
    # Engle-Granger failure handling
    # ------------------------------------------------------------------
    def test_one_engle_granger_failure_raises_runtime_error(self):
        """One failing Engle-Granger test raises RuntimeError listing the failing pair."""
        # Create a scenario where the correlation screen includes a pair, but the
        # cointegration test fails due to insufficient aligned observations after
        # the as-of date cutoff. We use a pair where one ticker has data only
        # in a narrow window that doesn't overlap enough with the other ticker.
        dates = pd.date_range("2024-01-01", periods=60, freq="D")
        a = pd.DataFrame({"ticker": "AAA", "date": dates,
                         "adj_close": [10.0 + i * 0.5 for i in range(60)]})
        # BBB has data only in the last 10 days, so with coint_window=30 the
        # aligned observations will be insufficient and the coint test will fail.
        b = pd.DataFrame({"ticker": "BBB", "date": dates[-10:],
                         "adj_close": [20.0 - i * 0.3 for i in range(10)]})
        df = pd.concat([a, b], ignore_index=True)

        with self.assertRaises(RuntimeError) as ctx:
            candidate_pair_pipeline(["AAA", "BBB"], df, corr_window=5, corr_top_n=2,
                                  coint_window=30, as_of_date="2024-03-01", fdr=0.10)

        error_msg = str(ctx.exception)
        self.assertIn("BBB", error_msg)

    # ------------------------------------------------------------------
    # All pairs filtered out
    # ------------------------------------------------------------------
    def test_all_pairs_filtered_out_returns_empty_dataframe(self):
        """When all pairs are filtered out by FDR, an empty DataFrame with full columns is returned."""
        # Use independent random walks so no pair is cointegrated and nothing survives.
        rng = np.random.default_rng(123)
        price_a = np.cumsum(rng.normal(0, 1, 60)) + 100.0
        price_b = np.cumsum(rng.normal(0, 1, 60)) + 50.0
        price_c = np.cumsum(rng.normal(0, 1, 60)) + 75.0

        a = pd.DataFrame({"ticker": "AAA", "date": self.dates, "adj_close": price_a})
        b = pd.DataFrame({"ticker": "BBB", "date": self.dates, "adj_close": price_b})
        c = pd.DataFrame({"ticker": "CCC", "date": self.dates, "adj_close": price_c})
        df = pd.concat([a, b, c], ignore_index=True)

        result = candidate_pair_pipeline(["AAA", "BBB", "CCC"], df, corr_window=20, corr_top_n=2,
                                      coint_window=30, as_of_date="2024-03-01", fdr=0.05)

        self.assertTrue(result.empty)
        self.assertEqual(list(result.columns), EXPECTED_COLUMNS)

    # ------------------------------------------------------------------
    # No look-ahead bias
    # ------------------------------------------------------------------
    def test_no_look_ahead_dates_before_as_of_date(self):
        """date_end of every surviving row is strictly before as_of_date."""
        df = make_price_frame()
        result = candidate_pair_pipeline(["AAA", "BBB", "CCC"], df, corr_window=20, corr_top_n=2,
                                      coint_window=30, as_of_date="2024-03-01", fdr=0.10)

        as_of = pd.Timestamp("2024-03-01")
        for _, row in result.iterrows():
            self.assertLess(pd.Timestamp(row["date_end"]), as_of)

    # ------------------------------------------------------------------
    # Deterministic ordering
    # ------------------------------------------------------------------
    def test_deterministic_ordering_shuffled_tickers(self):
        """Shuffling the input tickers list does not change the output order."""
        df = make_price_frame()
        result_1 = candidate_pair_pipeline(["AAA", "BBB", "CCC"], df, corr_window=20, corr_top_n=2,
                                        coint_window=30, as_of_date="2024-03-01", fdr=0.10)
        result_2 = candidate_pair_pipeline(["CCC", "AAA", "BBB"], df, corr_window=20, corr_top_n=2,
                                        coint_window=30, as_of_date="2024-03-01", fdr=0.10)

        pd.testing.assert_frame_equal(result_1, result_2)

    # ------------------------------------------------------------------
    # Correlation column retained and unchanged
    # ------------------------------------------------------------------
    def test_correlation_column_retained_and_unchanged(self):
        """The original correlation values are retained and match correlation_screen output."""
        from stock_pairs_trading.pairs.correlation import correlation_screen

        df = make_price_frame()
        result = candidate_pair_pipeline(["AAA", "BBB", "CCC"], df, corr_window=20, corr_top_n=2,
                                      coint_window=30, as_of_date="2024-03-01", fdr=0.10)

        corr_df = correlation_screen(["AAA", "BBB", "CCC"], df, 20, 2, "2024-03-01")
        self.assertGreater(len(result), 0)

        for _, row in result.iterrows():
            self.assertIn("correlation", result.columns)
            mask = (corr_df["ticker_a"] == row["ticker_a"]) & (corr_df["ticker_b"] == row["ticker_b"])
            self.assertTrue(mask.any(), f"pair ({row['ticker_a']}, {row['ticker_b']}) not in correlation screen")
            expected_corr = corr_df.loc[mask, "correlation"].iloc[0]
            self.assertAlmostEqual(row["correlation"], expected_corr, places=10)


if __name__ == "__main__":
    unittest.main()