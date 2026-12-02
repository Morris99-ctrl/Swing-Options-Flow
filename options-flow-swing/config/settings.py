import os



from pydantic import BaseModel, Field


class InstrumentConfig(BaseModel):
    target_symbol: str          # Broker symbol (e.g., XAUUSD, NAS100)
    primary_proxy: str          # Optionable ETF/Index proxy (e.g., GLD, QQQ)
    futures_proxy: str | None   # Explicit reference futures symbol used for strike mapping
    contract_multiplier: int = 100
    min_dte: int = 3            # Ignore 0-2 DTE noise for multi-day swing levels
    max_dte: int = 60           # Focus on monthly & major swing expirations
    strike_range_pct: float = 0.12  # +/- 12% around spot


# Explicit COMEX Gold contract used to map GLD option strikes into futures price space.
# Update this setting when the active/liquid GC contract rolls. Avoid an ambiguous
# continuous ticker for analytical level mapping.
GOLD_FUTURES_SYMBOL = os.getenv("PULSEFLOW_GC_FUTURES_SYMBOL", "GCG27.CMX").strip()
if not GOLD_FUTURES_SYMBOL:
    raise ValueError("PULSEFLOW_GC_FUTURES_SYMBOL must name an explicit COMEX Gold contract.")

SWING_INSTRUMENTS: dict[str, InstrumentConfig] = {
    "XAUUSD": InstrumentConfig(
        target_symbol="XAUUSD",
        primary_proxy="GLD",
        futures_proxy=GOLD_FUTURES_SYMBOL,
        min_dte=3,
        max_dte=60,
        strike_range_pct=0.10,
    ),
    "NAS100": InstrumentConfig(
        target_symbol="NAS100",
        primary_proxy="QQQ",
        futures_proxy="NQ=F",
        min_dte=3,
        max_dte=45,
        strike_range_pct=0.12,
    ),
}

RISK_FREE_RATE: float = 0.0425  # Update periodically from 3M T-Bill (^IRX)
DIVIDEND_YIELDS: dict[str, float] = {
    "GLD": 0.0,
    "QQQ": 0.0055,
    "NDX": 0.0065,
}

# Fail-closed market-data freshness policy. Weekend/holiday closures are allowed,
# but data older than four calendar days must not drive current levels or alerts.
MAX_UNDERLYING_AGE_HOURS: float = 96.0
MAX_CHAIN_AGE_HOURS: float = 96.0
MAX_FUTURE_TIMESTAMP_SKEW_MINUTES: float = 5.0

# Futures-native gold reference policy. Yahoo/CME quotes may be delayed; allow a
# completed 5-minute bar up to 20 minutes old (10-minute provider delay plus bar cadence).
# Both GC and GLD must share a near-identical bar-end timestamp before a ratio is used.
GOLD_REFERENCE_INTERVAL: str = "5m"
GOLD_REFERENCE_BAR_MINUTES: int = 5
MAX_GOLD_REFERENCE_BAR_AGE_MINUTES: float = 20.0
MAX_GOLD_REFERENCE_PAIR_SKEW_MINUTES: float = 5.0
