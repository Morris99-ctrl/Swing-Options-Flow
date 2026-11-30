# Proxy Calibration for Options Flow Swing Trading


from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf


def _latest_close(ticker: str) -> float | None:
    """Fetch most recent valid close using intraday first, then daily fallback."""
    t = yf.Ticker(ticker)
    for period, interval in [("2d", "5m"), ("5d", "1h"), ("5d", "1d")]:
        try:
            hist = t.history(period=period, interval=interval)
            if not hist.empty and "Close" in hist:
                closes = hist["Close"].dropna()
                if not closes.empty:
                    return float(closes.iloc[-1])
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
    fallback_gold_basis: float = 0.0,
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
        # yfinance lacks a reliable spot XAU/USD ticker; use GC=F minus configured basis
        # until your broker's XAU/USD quote is passed via broker_spot_override.
        if futures_price is None:
            raise RuntimeError("Failed to fetch GC=F futures price for XAUUSD calibration")
        broker_spot = futures_price - fallback_gold_basis
    else:
        raise ValueError(f"Unsupported target symbol: {target_symbol}")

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

