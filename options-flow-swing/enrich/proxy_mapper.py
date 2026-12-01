# Proxy Calibration for Options Flow Swing Trading


from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import MAX_FUTURE_TIMESTAMP_SKEW_MINUTES, MAX_UNDERLYING_AGE_HOURS


def _latest_close(
    ticker: str,
    *,
    now_utc: datetime | None = None,
    max_age_hours: float = MAX_UNDERLYING_AGE_HOURS,
) -> float | None:
    """Fetch a positive price only when its source bar timestamp is recent enough."""
    t = yf.Ticker(ticker)
    now = pd.Timestamp(now_utc if now_utc is not None else datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")

    for period, interval in [("2d", "5m"), ("5d", "1h"), ("5d", "1d")]:
        try:
            hist = t.history(period=period, interval=interval)
            if hist.empty or "Close" not in hist:
                continue
            closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
            if closes.empty:
                continue
            price = float(closes.iloc[-1])
            source_time = pd.to_datetime(closes.index[-1], errors="coerce", utc=True)
            if not np.isfinite(price) or price <= 0 or pd.isna(source_time):
                continue
            age_hours = (now - source_time).total_seconds() / 3600.0
            if age_hours < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES / 60.0):
                continue
            if age_hours > max_age_hours:
                continue
            return price
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class ProxyCalibration:
    target_symbol: str
    proxy_symbol: str
    broker_spot: float
    proxy_spot: float
    ratio: float
    futures_price: float | None = None
    futures_basis: float | None = None
    calibrated_at_utc: str = ""

    def proxy_strike_to_broker(self, strike: float | pd.Series | np.ndarray):
        """Convert ETF/Index option strike (GLD, QQQ, NDX) to broker chart level."""
        return np.round(strike * self.ratio, 2)

    def broker_to_proxy_strike(self, broker_level: float) -> float:
        """Convert a technical level on your broker chart back to option strike space."""
        return round(broker_level / self.ratio, 2)

    def futures_strike_to_broker(self, futures_strike: float | pd.Series | np.ndarray):
        """Convert COMEX/CME futures strike (GC, NQ) to broker spot via live basis."""
        if self.futures_basis is None:
            raise ValueError(f"Futures basis not calibrated for {self.target_symbol}")
        return np.round(futures_strike - self.futures_basis, 2)


def fetch_live_calibration(
    target_symbol: str,
    proxy_symbol: str,
    broker_spot_override: float | None = None,
    futures_symbol: str | None = None,
    fallback_gold_basis: float | None = None,
) -> ProxyCalibration:
    """
    Pulls latest reference prices to compute exact ETF ratio and futures basis.
    Pass `broker_spot_override` from your CFD broker feed for exact level alignment.
    """
    proxy_spot = _latest_close(proxy_symbol)
    if proxy_spot is None:
        raise RuntimeError(f"Failed to fetch price data for proxy {proxy_symbol}")

    futures_price = _latest_close(futures_symbol) if futures_symbol else None

    if broker_spot_override is not None:
        broker_spot = float(broker_spot_override)
    elif target_symbol == "NAS100":
        ndx_spot = _latest_close("^NDX")
        if ndx_spot is None:
            raise RuntimeError("Failed to fetch ^NDX reference price")
        broker_spot = ndx_spot
    elif target_symbol == "XAUUSD":
        # GC futures are not spot. Never silently assume a zero basis.
        if futures_price is None:
            raise RuntimeError("Failed to fetch a fresh GC=F futures reference for XAUUSD calibration.")
        if fallback_gold_basis is None:
            raise RuntimeError(
                "XAUUSD calibration requires a broker spot override or an explicitly configured "
                "PULSEFLOW_GC_XAU_BASIS manual GC-minus-spot basis."
            )
        if not np.isfinite(float(fallback_gold_basis)):
            raise RuntimeError("Configured PULSEFLOW_GC_XAU_BASIS must be finite.")
        broker_spot = futures_price - float(fallback_gold_basis)
    else:
        raise ValueError(f"Unsupported target symbol: {target_symbol}")

    if not np.isfinite(broker_spot) or broker_spot <= 0 or not np.isfinite(proxy_spot) or proxy_spot <= 0:
        raise RuntimeError(f"Invalid calibration prices for {target_symbol}/{proxy_symbol}.")

    ratio = broker_spot / proxy_spot
    futures_basis = (futures_price - broker_spot) if futures_price is not None else None

    return ProxyCalibration(
        target_symbol=target_symbol,
        proxy_symbol=proxy_symbol,
        broker_spot=round(broker_spot, 2),
        proxy_spot=round(proxy_spot, 2),
        ratio=ratio,
        futures_price=round(futures_price, 2) if futures_price is not None else None,
        futures_basis=round(futures_basis, 2) if futures_basis is not None else None,
        calibrated_at_utc=datetime.now(timezone.utc).isoformat(),
    )


if __name__ == "__main__":
    gold_cal = fetch_live_calibration("XAUUSD", "GLD", futures_symbol="GC=F", fallback_gold_basis=0.0)
    print(f"XAU/GLD Ratio: {gold_cal.ratio:.4f} | GC Basis (vs ref): {gold_cal.futures_basis:.2f}")
    print(f"GLD 335 Strike -> XAUUSD Level: {gold_cal.proxy_strike_to_broker(335.0)}")

    nq_cal = fetch_live_calibration("NAS100", "QQQ", futures_symbol="NQ=F")
    print(f"NDX/QQQ Ratio: {nq_cal.ratio:.4f} | NQ Basis: {nq_cal.futures_basis:.2f}")
    print(f"QQQ 500 Strike -> NAS100 Level: {nq_cal.proxy_strike_to_broker(500.0)}")

