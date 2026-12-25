"""Benjamini–Yekutieli FDR correction for cointegration p-values.

This module applies the Benjamini–Yekutieli step-up procedure to the collection
of Engle–Granger cointegration p-values produced by PAIR-COINT-001. The BY method
controls the false discovery rate by adjusting p-values such that the expected proportion
of false positives among all rejections is bounded by the specified FDR level.

The BY procedure is implemented via ``statsmodels.stats.multitest.multipletests``
with ``method='fdr_by'``, which provides a deterministic Benjamini–Yekutieli
correction accounting for arbitrary dependence between test statistics.

Usage
-----
::

    from stock_pairs_trading.pairs.multiple_testing import benjamini_yekutieli_correction

    # Given a DataFrame of cointegration results:
    corrected_df = benjamini_yekutieli_correction(pairs_df, pcol="cointegration_p", fdr=0.10)

The output DataFrame includes:
- ``q_value``: the BY-adjusted p-value (same length as input)
- ``hypotheses``: total number of hypotheses (rows) used for correction
"""

from __future__ import annotations

import pandas as pd
from statsmodels.stats.multitest import multipletests


def benjamini_yekutieli_correction(
    df: pd.DataFrame,
    pcol: str = "cointegration_p",
    fdr: float = 0.10,
) -> pd.DataFrame:
    """Apply Benjamini–Yekutieli FDR correction to a DataFrame of cointegration results.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing at least a column of p-values (default ``cointegration_p``).
    pcol : str, optional
        Name of the column holding raw p-values. Must exist in ``df``.
    fdr : float, optional
        Desired false-discovery rate (default 0.10). Must be between 0 and 1.

    Returns
    -------
    pd.DataFrame
        A copy of ``df`` with two additional columns:
        * ``q_value`` – BY-adjusted p-value (same length as ``df``).
        * ``hypotheses`` – total number of hypotheses (i.e. number of rows)
          used for the correction.

    Raises
    ------
    ValueError
        If ``df`` is not a DataFrame, ``pcol`` does not exist, p-values are outside
        [0, 1] or contain NaN, or ``fdr`` is outside (0, 1).

    Notes
    -----
    The Benjamini–Yekutieli method adjusts p-values under arbitrary dependence
    assumptions, making it more conservative than the Benjamini–Hochberg procedure.
    The correction is deterministic: passing the same input will always yield
    the same output.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a pandas DataFrame, got {type(df).__name__}.")

    if pcol not in df.columns:
        raise ValueError(f"Column {pcol!r} not found in df. Available columns: {sorted(df.columns.tolist())}")

    pvals = df[pcol].to_numpy(dtype=float)

    if len(pvals) == 0:
        result = df.copy()
        result["q_value"] = pd.Series([], dtype=float, index=df.index)
        result["hypotheses"] = pd.Series([], dtype=int, index=df.index)
        return result

    if not ((pvals >= 0) & (pvals <= 1)).all():
        raise ValueError(f"All values in {pcol!r} must be in [0, 1]; found out-of-range values.")

    if any(pd.isna(pvals)):
        raise ValueError(f"All values in {pcol!r} must be real numbers; found NaN values.")

    if not isinstance(fdr, (float, int)) or isinstance(fdr, bool):
        raise ValueError(f"fdr must be a real number, got {type(fdr).__name__}.")

    if fdr <= 0 or fdr >= 1:
        raise ValueError(f"fdr must be in the open interval (0, 1); got {fdr!r}.")

    # Apply the Benjamini–Yekutieli correction via statsmodels.
    # multipletests returns (reject, corrected_pvals, adjusted_alpha, pvals_uncorrected).
    # We use the corrected p-values and ignore the rejection and alpha.
    _, qvals, _, _ = multipletests(pvals, alpha=fdr, method='fdr_by')

    result = df.copy()
    result["q_value"] = qvals
    result["hypotheses"] = len(pvals)

    return result