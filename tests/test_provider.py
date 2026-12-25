import pytest
import pandas as pd
from stock_pairs_trading.data.provider import DummyProvider, DataProvider


def test_fetch_empty_tickers_raises_value_error():
    provider = DummyProvider()
    with pytest.raises(ValueError) as excinfo:
        provider.fetch([], "2020-01-01", "2020-01-31")
    assert "tickers" in str(excinfo.value).lower()


def test_fetch_start_after_end_raises_value_error():
    provider = DummyProvider()
    with pytest.raises(ValueError) as excinfo:
        provider.fetch(["AAPL"], "2020-01-31", "2020-01-01")
    assert "start" in str(excinfo.value).lower() and "end" in str(excinfo.value).lower()


def test_fetch_valid_input_raises_not_implemented_error():
    provider = DummyProvider()
    with pytest.raises(NotImplementedError) as excinfo:
        provider.fetch(["AAPL"], "2020-01-01", "2020-01-31")
    assert "does not implement" in str(excinfo.value)


def test_provider_docstring_and_abstractmethod():
    # Ensure the module‑level docstring exists
    import stock_pairs_trading.data.provider as mod
    assert mod.__doc__ is not None and len(mod.__doc__) > 0
    # Verify that _fetch is marked as abstract
    assert "_fetch" in DataProvider.__abstractmethods__
    # Ensure DataProvider itself cannot be instantiated
    with pytest.raises(TypeError):
        DataProvider()
