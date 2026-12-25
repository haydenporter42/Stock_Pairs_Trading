"""Public API for the M3 spread package.

Exposes the public symbols of the spread subpackage.  As of M3 the
public API is intentionally minimal; the high-level spread model API
is exported here, while the lower-level utilities remain importable
from their own modules.  Additional spread models and utilities will be
added here as the system grows.

- ``fit_pair_spread``
- ``historical_window_spread``
"""

from stock_pairs_trading.spread.historical import historical_window_spread
from stock_pairs_trading.spread.model import fit_pair_spread

__all__ = ["fit_pair_spread", "historical_window_spread"]