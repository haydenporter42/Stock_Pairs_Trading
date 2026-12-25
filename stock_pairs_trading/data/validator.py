"""Data validator for price DataFrames.

This module provides a validator that enforces a configurable missing‑data
policy on the DataFrame returned by :class:`~stock_pairs_trading.data.yahoo.YahooDownloader`.

Current default policy (as required by the task):

* **Missing values** – any row where one of the required columns
  ``adj_close`` or ``raw_close`` contains ``NaN`` is considered invalid. Missing ``volume`` is auxiliary and is reported but does not invalidate the row.
* **Date gaps** – for each ticker the validator identifies calendar days that
  fall within the ticker's observed date range (inclusive) but are absent from
  the data.  Gaps are *calendar gaps* (including weekends/holidays) and are reported.

The validator returns a cleaned ``pandas.DataFrame`` together with a structured
validation report that can be JSON‑serialised.  The report contains:

* ``missing_rows`` – total number of rows removed because of ``NaN`` values.
* ``missing_counts_per_ticker`` – mapping ``ticker -> int`` of rows dropped per
  ticker.
* ``missing_auxiliary_counts_per_ticker`` – mapping ``ticker -> int`` of rows with missing auxiliary data.
* ``date_gaps_per_ticker`` – mapping ``ticker -> List[str]`` where each string
  is an ISO‑8601 date (``YYYY-MM-DD``) that is missing from the ticker's
  continuous date range.

A warning is emitted via the module logger (``logging.getLogger(__name__)``)
whenever rows are dropped.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import pandas as pd

LOGGER = logging.getLogger(__name__)

_AUXILIARY_COLUMNS = ["volume"]

_REQUIRED_COLUMNS = ["adj_close", "raw_close"]


def _detect_missing_auxiliary(df: pd.DataFrame) -> Dict[str, int]:
    """Count rows with missing auxiliary column values.

    Parameters
    ----------
    df:
        Input DataFrame. Must contain the columns listed in ``_AUXILIARY_COLUMNS``.

    Returns
    -------
    missing_aux_counts_per_ticker:
        Mapping ``ticker -> count`` of rows where any auxiliary column is NaN.
    """
    mask = df[_AUXILIARY_COLUMNS].isna().any(axis=1)
    if not mask.any():
        return {}
    counts = df.loc[mask].groupby("ticker").size()
    return {ticker: int(cnt) for ticker, cnt in counts.items()}


def _detect_missing_rows(df: pd.DataFrame) -> Tuple[pd.DataFrame, int, Dict[str, int]]:
    """Drop rows that contain NaN in any of the required columns.

    Parameters
    ----------
    df:
        Input DataFrame.  It must contain the columns listed in
        ``_REQUIRED_COLUMNS`` and a ``ticker`` column.

    Returns
    -------
    cleaned_df:
        DataFrame with the offending rows removed.
    missing_rows:
        Total number of rows removed.
    missing_counts_per_ticker:
        Mapping ``ticker -> count`` of rows removed for that ticker.
    """

    # Identify rows where any required column is NaN.
    mask = df[_REQUIRED_COLUMNS].isna().any(axis=1)
    missing_rows = int(mask.sum())

    # Compute per‑ticker counts.
    missing_counts_per_ticker: Dict[str, int] = {}
    if missing_rows:
        counts = df.loc[mask].groupby("ticker").size()
        missing_counts_per_ticker = {ticker: int(cnt) for ticker, cnt in counts.items()}

    cleaned = df.loc[~mask].copy()
    return cleaned, missing_rows, missing_counts_per_ticker


def _find_date_gaps(df: pd.DataFrame) -> Dict[str, List[str]]:
    """Identify calendar gaps for each ticker.

    The function works on the *cleaned* DataFrame (i.e. after NaN rows have been
    removed).  For each ticker it builds a ``pd.date_range`` from the minimum to
    the maximum observed date (inclusive) with daily frequency and compares it
    to the dates actually present.  Missing dates are returned as ISO‑8601
    strings sorted chronologically.
    """

    gaps: Dict[str, List[str]] = {}
    if df.empty:
        return gaps

    # Ensure the ``date`` column is of datetime type.
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])  # type: ignore[assignment]

    for ticker, group in df.groupby("ticker"):
        dates = pd.to_datetime(group["date"]).dt.normalize()
        if dates.empty:
            gaps[ticker] = []
            continue
        start, end = dates.min(), dates.max()
        full_range = pd.date_range(start=start, end=end, freq="D")
        missing = full_range.difference(dates)
        # Convert to ISO strings (YYYY-MM-DD)
        gaps[ticker] = [d.date().isoformat() for d in missing]
    return gaps


def validate_prices(df: pd.DataFrame, policy: str = "drop") -> Tuple[pd.DataFrame, dict]:
    """Validate a price DataFrame according to the missing‑data policy.

    The function performs three steps:

    1. **Missing‑value detection** – rows with NaN in any required column are
       either dropped (policy "drop") or counted (policy "report_only").
       A warning is logged only when rows are dropped.
    2. **Date‑gap detection** – for each ticker the function reports calendar
       dates that are missing from the continuous range defined by the ticker's
       earliest and latest observation.
    3. **Report construction** – a dictionary compatible with ``json.dump`` is
       returned together with the cleaned DataFrame.

    Parameters
    ----------
    df:
        Input DataFrame produced by the downloader.  Expected columns are
        ``ticker``, ``date`` and the required price columns.
    policy:
        Missing‑data handling policy. ``"drop"`` (default) drops rows with missing
        required values. ``"report_only"`` leaves the DataFrame untouched but
        reports how many rows *would* have been dropped.

    Returns
    -------
    cleaned_df:
        The DataFrame after applying the selected missing‑data policy.
    report:
        ``dict`` with the keys ``missing_rows``, ``missing_counts_per_ticker``,
        ``missing_auxiliary_counts_per_ticker`` and ``date_gaps_per_ticker``.
    """

    # Validate policy argument
    if policy not in {"drop", "report_only"}:
        raise ValueError(f"Invalid policy '{policy}'. Expected 'drop' or 'report_only'.")

    # Detect missing auxiliary data (volume) regardless of policy
    missing_auxiliary_counts_per_ticker = _detect_missing_auxiliary(df)

    # Detect missing required rows and obtain counts
    cleaned_tmp, missing_rows, missing_counts_per_ticker = _detect_missing_rows(df)

    if policy == "drop":
        cleaned = cleaned_tmp
    else:  # report_only
        cleaned = df.copy()
        # No warning when not dropping
        # missing_rows and missing_counts already represent what would be dropped

    if missing_rows and policy == "drop":
        LOGGER.warning("Dropped %d rows due to missing data.", missing_rows)

    # Date gaps are computed on the data after required rows would be removed
    date_gaps_per_ticker = _find_date_gaps(cleaned_tmp)

    report = {
        "missing_rows": missing_rows,
        "missing_counts_per_ticker": missing_counts_per_ticker,
        "missing_auxiliary_counts_per_ticker": missing_auxiliary_counts_per_ticker,
        "date_gaps_per_ticker": date_gaps_per_ticker,
    }
    return cleaned, report
