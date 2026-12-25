import unittest
import datetime
from unittest.mock import patch
import pandas as pd
from sqlalchemy import create_engine

from stock_pairs_trading.data import storage

class TestStorage(unittest.TestCase):
    def setUp(self):
        # In‑memory SQLite engine
        self.engine = create_engine('sqlite:///:memory:', future=True)
        storage.create_schema(self.engine)
        # Base columns for price DataFrames
        self.base_cols = [
            "ticker",
            "date",
            "adj_close",
            "raw_close",
            "volume",
            "dividend",
            "split_factor",
        ]

    def _make_df(self, rows):
        df = pd.DataFrame(rows, columns=self.base_cols)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def test_successful_insertion(self):
        rows = [
            {
                "ticker": "AAA",
                "date": "2023-01-01",
                "adj_close": 10.0,
                "raw_close": 10.5,
                "volume": 1000,
                "dividend": 0.0,
                "split_factor": 1.0,
            }
        ]
        df = self._make_df(rows)
        storage.insert_prices(self.engine, df, source="yahoo")
        fetched = storage.fetch_prices(self.engine, "AAA", "2023-01-01", "2023-01-01")
        self.assertEqual(len(fetched), 1)
        self.assertEqual(fetched.iloc[0]["adj_close"], 10.0)

    def test_upsert_newer_timestamp_updates(self):
        # Insert initial row
        df1 = self._make_df([
            {
                "ticker": "BBB",
                "date": "2023-01-01",
                "adj_close": 20.0,
                "raw_close": 20.5,
                "volume": 2000,
                "dividend": 0.0,
                "split_factor": 1.0,
            }
        ])
        storage.insert_prices(self.engine, df1, source="yahoo")
        # Insert same key with different price – should overwrite because timestamp is newer
        df2 = self._make_df([
            {
                "ticker": "BBB",
                "date": "2023-01-01",
                "adj_close": 21.0,
                "raw_close": 21.5,
                "volume": 2100,
                "dividend": 0.0,
                "split_factor": 1.0,
            }
        ])
        storage.insert_prices(self.engine, df2, source="yahoo")
        fetched = storage.fetch_prices(self.engine, "BBB", "2023-01-01", "2023-01-01")
        self.assertEqual(fetched.iloc[0]["adj_close"], 21.0)

    def test_upsert_older_timestamp_keeps_existing(self):
        # Insert initial row with real current time
        df1 = self._make_df([
            {
                "ticker": "CCC",
                "date": "2023-01-01",
                "adj_close": 30.0,
                "raw_close": 30.5,
                "volume": 3000,
                "dividend": 0.0,
                "split_factor": 1.0,
            }
        ])
        storage.insert_prices(self.engine, df1, source="yahoo")
        # Patch datetime.utcnow to return an older timestamp for the second insert
        old_ts = datetime.datetime(2000, 1, 1)
        with patch('datetime.datetime') as mock_dt:
            mock_dt.utcnow.return_value = old_ts
            mock_dt.side_effect = lambda *args, **kw: datetime.datetime(*args, **kw)
            df2 = self._make_df([
                {
                    "ticker": "CCC",
                    "date": "2023-01-01",
                    "adj_close": 31.0,
                    "raw_close": 31.5,
                    "volume": 3100,
                    "dividend": 0.0,
                    "split_factor": 1.0,
                }
            ])
            storage.insert_prices(self.engine, df2, source="yahoo")
        fetched = storage.fetch_prices(self.engine, "CCC", "2023-01-01", "2023-01-01")
        # Value should remain the original because newer timestamp was required for update
        self.assertEqual(fetched.iloc[0]["adj_close"], 30.0)

    def test_missing_required_column_raises(self):
        df = pd.DataFrame([
            {
                "ticker": "DDD",
                "date": "2023-01-01",
                "raw_close": 40.5,
                "volume": 4000,
                "dividend": 0.0,
                "split_factor": 1.0,
            }
        ])  # adj_close omitted
        df["date"] = pd.to_datetime(df["date"])
        with self.assertRaises(RuntimeError):
            storage.insert_prices(self.engine, df, source="yahoo")

    def test_transaction_rollback_on_error(self):
        # Prepare a DataFrame with two rows
        rows = [
            {
                "ticker": "EEE",
                "date": "2023-01-01",
                "adj_close": 50.0,
                "raw_close": 50.5,
                "volume": 5000,
                "dividend": 0.0,
                "split_factor": 1.0,
            },
            {
                "ticker": "EEE",
                "date": "2023-01-02",
                "adj_close": 51.0,
                "raw_close": 51.5,
                "volume": 5100,
                "dividend": 0.0,
                "split_factor": 1.0,
            },
        ]
        df = self._make_df(rows)
        # Monkey‑patch the connection's execute to raise on the second row
        original_begin = self.engine.begin
        class BadConn:
            def __init__(self, conn):
                self._conn = conn
                self._counter = 0
            def __enter__(self):
                return self
            def __exit__(self, exc_type, exc, tb):
                self._conn.__exit__(exc_type, exc, tb)
            def execute(self, *args, **kwargs):
                self._counter += 1
                if self._counter == 2:
                    raise RuntimeError("Simulated failure")
                return self._conn.execute(*args, **kwargs)
        def bad_begin():
            conn = original_begin()
            return BadConn(conn)
        with patch.object(self.engine, 'begin', side_effect=bad_begin):
            with self.assertRaises(RuntimeError):
                storage.insert_prices(self.engine, df, source="yahoo")
        # After failure, table should be empty
        fetched = storage.fetch_prices(self.engine, "EEE", "2023-01-01", "2023-01-02")
        self.assertTrue(fetched.empty)

    def test_fetch_returns_correct_dataframe(self):
        rows = [
            {
                "ticker": "FFF",
                "date": "2023-02-01",
                "adj_close": 60.0,
                "raw_close": 60.5,
                "volume": 6000,
                "dividend": 0.0,
                "split_factor": 1.0,
            },
            {
                "ticker": "FFF",
                "date": "2023-02-02",
                "adj_close": 61.0,
                "raw_close": 61.5,
                "volume": 6100,
                "dividend": 0.0,
                "split_factor": 1.0,
            },
        ]
        df = self._make_df(rows)
        storage.insert_prices(self.engine, df, source="yahoo")
        fetched = storage.fetch_prices(self.engine, "FFF", "2023-02-01", "2023-02-02")
        self.assertEqual(len(fetched), 2)
        # Ensure date dtype is datetime64[ns]
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(fetched["date"]))
        # Verify values match input
        pd.testing.assert_series_equal(fetched["adj_close"].reset_index(drop=True), pd.Series([60.0, 61.0]), check_names=False)

if __name__ == "__main__":
    unittest.main()
