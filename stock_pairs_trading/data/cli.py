"""Command‑line interface for downloading, validating and storing stock price data.

The CLI ties together the existing ``YahooDownloader``, ``validate_prices`` and
SQLite storage utilities.  It is deliberately lightweight and relies only on the
standard library (``argparse``, ``pathlib``, ``sys``) plus the project's own
modules.

Typical usage::

    python -m stock_pairs_trading.data.cli \
        --tickers tickers.txt \
        --start 2023-01-01 \
        --end 2023-01-31

The command prints a concise summary and exits with status ``0`` on success or
non‑zero on any error.
"""

from __future__ import annotations

import argparse
import sys
try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from sqlalchemy import create_engine

from .provider import DataProvider
from .yahoo import YahooDownloader
from .validator import validate_prices
from . import storage

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict[str, Any]:
    """Load ``config.yaml`` if it exists, otherwise return an empty dict.

    The function uses ``yaml.safe_load`` when the ``yaml`` package is available.
    """
    if not config_path.is_file():
        return {}
    if yaml is None:
        # yaml package not installed – ignore configuration file
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def resolve_path(path: Optional[str], default: Path) -> Path:
    """Return a ``Path`` object for *path* or the *default* if ``None``.

    The returned path is absolute, which simplifies later reporting.
    """
    if path:
        return Path(path).expanduser().resolve()
    return default.resolve()


def format_summary(
    tickers: list[str],
    start: str,
    end: str,
    rows_downloaded: int,
    rows_removed: int,
    calendar_gaps: dict[str, list[str]],
    rows_stored: int,
    db_path: Path,
) -> str:
    """Build the multi‑line summary printed on successful execution."""
    ticker_str = ", ".join(tickers)
    gaps_str = ", ".join(
        f"'{t}': {gaps}" for t, gaps in calendar_gaps.items()
    )
    summary = (
        f"Processed tickers: {ticker_str}\n"
        f"Date range: {start} to {end}\n"
        f"Rows downloaded: {rows_downloaded}\n"
        f"Rows removed by validator: {rows_removed} (missing required data)\n"
        f"Calendar gaps detected: {{{gaps_str}}}\n"
        f"Rows stored: {rows_stored}\n"
        f"Database: {db_path}\n"
    )
    return summary


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download, validate and store historical price data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--tickers",
        required=True,
        help="Path to a text file containing one ticker symbol per line.",
    )
    parser.add_argument(
        "--start",
        required=True,
        help="Start date in YYYY‑MM‑DD format.",
    )
    parser.add_argument(
        "--end",
        required=True,
        help="End date in YYYY‑MM‑DD format.",
    )
    parser.add_argument(
        "--db",
        help="Path to the SQLite database file.",
    )
    parser.add_argument(
        "--policy",
        choices=["drop", "report_only"],
        help="Missing‑data handling policy.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """CLI entry point.

    ``argv`` can be supplied for programmatic use (e.g. tests).  If ``None`` the
    arguments are taken from ``sys.argv[1:]``.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        # -------------------------------------------------------------------
        # Load configuration
        # -------------------------------------------------------------------
        config_path = Path("config.yaml")
        cfg = load_config(config_path)
        default_db = Path(cfg.get("database", {}).get("path", "stock_data.db"))
        default_policy = cfg.get("missing_data", {}).get("policy", "drop")

        # Resolve CLI overrides or defaults
        db_path = resolve_path(args.db, default_db)
        policy = args.policy or default_policy

        # -------------------------------------------------------------------
        # Read tickers file
        # -------------------------------------------------------------------
        tickers_file = Path(args.tickers)
        if not tickers_file.is_file():
            raise FileNotFoundError(f"Ticker file not found: {tickers_file}")
        tickers = [
            line.strip()
            for line in tickers_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not tickers:
            raise ValueError("Ticker file is empty or contains only blank lines.")

        # -------------------------------------------------------------------
        # Basic date validation – ``DataProvider`` also validates, but we need it for
        # user‑friendly errors before any network call.
        # -------------------------------------------------------------------
        # ``DataProvider.fetch`` will raise ``ValueError`` for malformed dates, but
        # we perform a quick check here to surface the problem early.
        try:
            pd.Timestamp(args.start)
            pd.Timestamp(args.end)
        except Exception as exc:
            raise ValueError("Start or end date is not a valid ISO‑8601 date.") from exc
        if args.start > args.end:
            raise ValueError("Start date must be less than or equal to end date.")

        # -------------------------------------------------------------------
        # Download data
        # -------------------------------------------------------------------
        downloader: DataProvider = YahooDownloader()
        raw_df = downloader.fetch(tickers, args.start, args.end)

        # -------------------------------------------------------------------
        # Validate / clean data
        # -------------------------------------------------------------------
        cleaned_df, report = validate_prices(raw_df, policy=policy)

        # -------------------------------------------------------------------
        # Store data
        # -------------------------------------------------------------------
        engine = create_engine(f"sqlite:///{db_path}")
        storage.create_schema(engine)
        storage.insert_prices(engine, cleaned_df, source="yahoo")

        # -------------------------------------------------------------------
        # Print summary
        # -------------------------------------------------------------------
        summary = format_summary(
            tickers=tickers,
            start=args.start,
            end=args.end,
            rows_downloaded=len(raw_df),
            rows_removed=report.get("missing_rows", 0),
            calendar_gaps=report.get("date_gaps_per_ticker", {}),
            rows_stored=len(cleaned_df),
            db_path=db_path,
        )
        print(summary)
        sys.exit(0)
    except Exception as exc:  # pragma: no cover – exercised via tests
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
