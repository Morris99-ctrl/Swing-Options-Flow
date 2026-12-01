import os



from pydantic import BaseModel, Field


class InstrumentConfig(BaseModel):
    target_symbol: str          # Broker symbol (e.g., XAUUSD, NAS100)
    primary_proxy: str          # Optionable ETF/Index proxy (e.g., GLD, QQQ)
    futures_proxy: str | None   # Futures reference for basis calc (e.g., GC=F, NQ=F)
    contract_multiplier: int = 100
    min_dte: int = 3            # Ignore 0-2 DTE noise for multi-day swing levels
    max_dte: int = 60           # Focus on monthly & major swing expirations
    strike_range_pct: float = 0.12  # +/- 12% around spot


SWING_INSTRUMENTS: dict[str, InstrumentConfig] = {
    "XAUUSD": InstrumentConfig(
        target_symbol="XAUUSD",
        primary_proxy="GLD",
        futures_proxy="GC=F",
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

# Live XAUUSD calibration is intentionally stricter than historical snapshot freshness.
# Yahoo intraday timestamps label bar starts, so calibration uses only completed 5-minute
# bars and records their calculated bar-end timestamp.
MAX_FUTURES_CALIBRATION_BAR_AGE_MINUTES: float = 5.0
MAX_GC_XAU_BASIS_AGE_MINUTES: float = 30.0
MAX_GC_XAU_BASIS_FUTURES_SKEW_MINUTES: float = 5.0

# Manual COMEX GC minus broker XAUUSD basis. Both the value and its observation
# timestamp are required; the timestamp must be timezone-aware UTC (ISO-8601 with Z).
_raw_gc_xau_basis = os.getenv("PULSEFLOW_GC_XAU_BASIS")
MANUAL_GC_XAU_BASIS: float | None = (
    float(_raw_gc_xau_basis) if _raw_gc_xau_basis not in (None, "") else None
)
_raw_gc_xau_basis_asof = os.getenv("PULSEFLOW_GC_XAU_BASIS_ASOF_UTC")
MANUAL_GC_XAU_BASIS_ASOF_UTC: str | None = (
    _raw_gc_xau_basis_asof.strip() if _raw_gc_xau_basis_asof and _raw_gc_xau_basis_asof.strip() else None
)
