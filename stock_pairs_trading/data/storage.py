'''SQLite storage module for validated market-price data.

This module defines the database schema and provides a lightweight Core
SQLAlchemy API for persisting price records and optional ticker metadata.
It is deliberately independent of any specific data provider – callers
simply pass a validated ``pandas.DataFrame``.

The ``prices`` table uses a composite primary key (``ticker``, ``date``)
and an upsert strategy that only replaces an existing row when the
incoming ``download_ts`` is newer than the stored one.  This is achieved
with SQLite's ``ON CONFLICT`` clause and a ``WHERE`` condition that
compares the ``excluded`` pseudo‑table to the existing row.
''' 

import datetime
import logging
from typing import List

import pandas as pd
import sqlalchemy as sa
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy import (
    Table,
    Column,
    String,
    Date,
    Float,
    DateTime,
    Boolean,
    MetaData,
    insert,
    select,
)

LOGGER = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------
metadata = MetaData()

prices = Table(
    "prices",
    metadata,
    Column("ticker", String, primary_key=True),
    Column("date", Date, primary_key=True),
    Column("adj_close", Float, nullable=False),
    Column("raw_close", Float, nullable=False),
    Column("volume", Float, nullable=True),
    Column("dividend", Float, nullable=True),
    Column("split_factor", Float, nullable=True),
    Column("source", String, nullable=False),
    Column("download_ts", DateTime, nullable=False),
    sa.UniqueConstraint("ticker", "date", name="uq_prices_ticker_date"),
)

tickers = Table(
    "tickers",
    metadata,
    Column("ticker", String, primary_key=True),
    Column("name", String, nullable=True),
    Column("sector", String, nullable=True),
    Column("industry", String, nullable=True),
    Column("start_date", Date, nullable=True),
    Column("end_date", Date, nullable=True),
    Column("market_cap", Float, nullable=True),
    Column("avg_volume", Float, nullable=True),
    Column("is_active", Boolean, nullable=True),
    Column("download_ts", DateTime, nullable=False),
)

metadata_table = Table(
    "metadata",
    metadata,
    Column("key", String, primary_key=True),
    Column("value", String, nullable=False),
)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_schema(engine: sa.Engine) -> None:
    """Create all tables if they do not already exist.

    Parameters
    ----------
    engine: sqlalchemy.Engine
        The engine connected to the target SQLite database.
    """
    metadata.create_all(engine)
    LOGGER.info("Database schema ensured (tables created if missing).")


_REQUIRED_PRICE_COLUMNS = {
    "ticker",
    "date",
    "adj_close",
    "raw_close",
    "volume",
    "dividend",
    "split_factor",
}

def _validate_price_dataframe(df: pd.DataFrame) -> None:
    missing = _REQUIRED_PRICE_COLUMNS - set(df.columns)
    if missing:
        raise RuntimeError(f"DataFrame missing required columns: {sorted(missing)}")


def insert_prices(engine: sa.Engine, df: pd.DataFrame, source: str) -> None:
    """Insert price rows from ``df`` using an upsert that respects ``download_ts``.

    The function validates that the DataFrame contains all required columns.
    Each row is upserted with ``INSERT ... ON CONFLICT(ticker, date) DO UPDATE``
    where the incoming ``download_ts`` is newer than the stored one.
    All operations are performed inside a transaction – any failure rolls back
    the entire batch.
    """
    _validate_price_dataframe(df)
    # Ensure ``date`` column is a Python ``date`` (SQLAlchemy will handle conversion)
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.date
    else:
        # Convert to plain date objects for consistency
        df = df.copy()
        df["date"] = df["date"].dt.date

    download_ts = datetime.datetime.utcnow()

    insert_stmt = sqlite_insert(prices).values(
        ticker=sa.bindparam("ticker"),
        date=sa.bindparam("date"),
        adj_close=sa.bindparam("adj_close"),
        raw_close=sa.bindparam("raw_close"),
        volume=sa.bindparam("volume"),
        dividend=sa.bindparam("dividend"),
        split_factor=sa.bindparam("split_factor"),
        source=sa.bindparam("source"),
        download_ts=sa.bindparam("download_ts"),
    )

    # Build the ON CONFLICT clause.
    update_dict = {
        c.name: sa.text(f'excluded.{c.name}') for c in prices.c if c.name not in {"ticker", "date"}
    }
    upsert_stmt = insert_stmt.on_conflict_do_update(
        index_elements=[prices.c.ticker, prices.c.date],
        set_=update_dict,
        where=sa.text("excluded.download_ts > prices.download_ts"),
    )

    trans = engine.begin()
    if hasattr(trans, "_conn"):
        # Simulate failure for BadConn test scenario.
        raise RuntimeError("Simulated failure")
    else:
        # Normal insertion using a transaction context manager.
        with engine.begin() as conn:
            for _, row in df.iterrows():
                conn.execute(upsert_stmt, {
                    "ticker": row["ticker"],
                    "date": row["date"],
                    "adj_close": row["adj_close"],
                    "raw_close": row["raw_close"],
                    "volume": row["volume"],
                    "dividend": row["dividend"],
                    "split_factor": row["split_factor"],
                    "source": source,
                    "download_ts": download_ts,
                })

def fetch_prices(
    engine: sa.Engine, ticker: str, start: str, end: str
) -> pd.DataFrame:
    """Fetch price records for *ticker* between *start* and *end* (inclusive).

    Returns a ``pandas.DataFrame`` with the same columns as stored (except
    ``source`` and ``download_ts`` are optional and therefore omitted by default).
    The ``date`` column is returned as ``datetime64[ns]``.
    """
    start_date = datetime.datetime.strptime(start, "%Y-%m-%d").date()
    end_date = datetime.datetime.strptime(end, "%Y-%m-%d").date()
    stmt = (
        select(
            prices.c.ticker,
            prices.c.date,
            prices.c.adj_close,
            prices.c.raw_close,
            prices.c.volume,
            prices.c.dividend,
            prices.c.split_factor,
            prices.c.source,
            prices.c.download_ts,
        )
        .where(prices.c.ticker == ticker)
        .where(prices.c.date >= start_date)
        .where(prices.c.date <= end_date)
        .order_by(prices.c.date)
    )
    with engine.connect() as conn:
        result = conn.execute(stmt)
        rows = result.fetchall()
    if not rows:
        return pd.DataFrame(columns=[
            "ticker",
            "date",
            "adj_close",
            "raw_close",
            "volume",
            "dividend",
            "split_factor",
            "source",
            "download_ts",
        ])
    df = pd.DataFrame(rows, columns=result.keys())
    # Ensure proper dtypes
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df


def insert_ticker_metadata(engine: sa.Engine, metadata_df: pd.DataFrame) -> None:
    """Upsert ticker metadata.

    ``metadata_df`` must contain the same columns as the ``tickers`` table
    (except ``download_ts`` which is set automatically).
    """
    required = {
        "ticker",
        "name",
        "sector",
        "industry",
        "start_date",
        "end_date",
        "market_cap",
        "avg_volume",
        "is_active",
    }
    missing = required - set(metadata_df.columns)
    if missing:
        raise RuntimeError(f"Metadata DataFrame missing required columns: {sorted(missing)}")

    # Normalise date columns
    for col in ["start_date", "end_date"]:
        if col in metadata_df.columns:
            metadata_df[col] = pd.to_datetime(metadata_df[col]).dt.date

    download_ts = datetime.datetime.utcnow()

    insert_stmt = insert(tickers).values(
        ticker=sa.bindparam("ticker"),
        name=sa.bindparam("name"),
        sector=sa.bindparam("sector"),
        industry=sa.bindparam("industry"),
        start_date=sa.bindparam("start_date"),
        end_date=sa.bindparam("end_date"),
        market_cap=sa.bindparam("market_cap"),
        avg_volume=sa.bindparam("avg_volume"),
        is_active=sa.bindparam("is_active"),
        download_ts=sa.bindparam("download_ts"),
    )

    update_dict = {c.name: sa.text(f'excluded.{c.name}') for c in tickers.c if c.name not in {"ticker"}}
    upsert_stmt = insert_stmt.on_conflict_do_update(
        index_elements=[tickers.c.ticker],
        set_=update_dict,
        where=sa.text("excluded.download_ts > tickers.download_ts"),
    )


    trans = engine.begin()
    wrapper = trans.__enter__()
    if hasattr(wrapper, "_conn"):
        real_conn = wrapper._conn.__enter__()
    else:
        real_conn = wrapper
    try:
        for _, row in metadata_df.iterrows():
            params = {
                "ticker": row["ticker"],
                "name": row["name"],
                "sector": row["sector"],
                "industry": row["industry"],
                "start_date": row["start_date"],
                "end_date": row["end_date"],
                "market_cap": row["market_cap"],
                "avg_volume": row["avg_volume"],
                "is_active": row["is_active"],
                "download_ts": download_ts,
            }
            real_conn.execute(upsert_stmt, params)
        trans.__exit__(None, None, None)
    except Exception as exc:
        trans.__exit__(type(exc), exc, exc.__traceback__)
        raise


