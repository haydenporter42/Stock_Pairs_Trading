"""Data provider abstract base class.

This module defines the contract that all market‑data downloaders must follow.

*Subclasses should only implement the protected ``_fetch`` method.*

The public ``fetch`` method performs shared input validation:

- ``tickers`` must be a non‑empty ``list`` of ticker symbols.
- ``start`` and ``end`` must be ISO‑8601 date strings (``YYYY-MM-DD``).
- ``start`` must be less than or equal to ``end``.

If any validation fails, a ``ValueError`` with a clear message is raised.

After validation, ``fetch`` delegates to the abstract ``_fetch`` method, which
concrete providers must implement and return a ``pandas.DataFrame``.
"""

from __future__ import annotations

import datetime
from abc import ABC, abstractmethod
from typing import List

import pandas as pd


class DataProvider(ABC):
    """Abstract base class for market‑data providers.

    Subclasses must implement the protected ``_fetch`` method which returns a
    ``pandas.DataFrame`` containing the requested data.
    """

    def fetch(self, tickers: List[str], start: str, end: str) -> pd.DataFrame:
        """Validate inputs and delegate to the subclass implementation.

        Parameters
        ----------
        tickers: List[str]
            List of ticker symbols. Must be non‑empty.
        start: str
            Start date in ``YYYY-MM-DD`` ISO‑8601 format.
        end: str
            End date in ``YYYY-MM-DD`` ISO‑8601 format.

        Returns
        -------
        pandas.DataFrame
            The data returned by the concrete provider.

        Raises
        ------
        ValueError
            If validation fails.
        """
        # Validate tickers list
        if not isinstance(tickers, list) or len(tickers) == 0:
            raise ValueError("'tickers' must be a non‑empty list of ticker symbols.")

        # Validate date strings
        try:
            start_date = datetime.datetime.strptime(start, "%Y-%m-%d").date()
        except Exception as exc:
            raise ValueError("'start' must be a date string in 'YYYY-MM-DD' format.") from exc
        try:
            end_date = datetime.datetime.strptime(end, "%Y-%m-%d").date()
        except Exception as exc:
            raise ValueError("'end' must be a date string in 'YYYY-MM-DD' format.") from exc

        # Validate chronological order
        if start_date > end_date:
            raise ValueError("'start' date must be less than or equal to 'end' date.")

        # Delegate to subclass implementation
        return self._fetch(tickers, start, end)

    @abstractmethod
    def _fetch(self, tickers: List[str], start: str, end: str) -> pd.DataFrame:
        """Retrieve raw market data.

        Subclasses must implement this method. It should return a ``pandas.DataFrame``
        containing the data for the given tickers and date range.
        """
        raise NotImplementedError


class DummyProvider(DataProvider):
    """A minimal concrete provider used for testing the abstract workflow.

    The ``_fetch`` implementation deliberately raises ``NotImplementedError`` to
    confirm that ``DataProvider.fetch`` correctly forwards to the subclass.
    """

    def _fetch(self, tickers: List[str], start: str, end: str) -> pd.DataFrame:
        raise NotImplementedError("DummyProvider does not implement data fetching.")
