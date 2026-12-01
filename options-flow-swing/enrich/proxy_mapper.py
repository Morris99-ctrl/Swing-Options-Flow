# Proxy Calibration for Options Flow Swing Trading

from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import (
    MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    MAX_GC_XAU_BASIS_AGE_MINUTES,
    MAX_GC_XAU_BASIS_FUTURES_SKEW_MINUTES,
    MAX_FUTURES_CALIBRATION_BAR_AGE_MINUTES,
    MAX_UNDERLYING_AGE_HOURS,
)

_FUTURES_CALIBRATION_INTERVAL = "5m"
_FUTURES_CALIBRATION_BAR_MINUTES = 5


def _utc_timestamp(value: datetime | pd.Timestamp | None = None) -> pd.Timestamp:
    stamp = pd.Timestamp(value if value is not None else datetime.now(timezone.utc))
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _latest_close(
    ticker: str,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
    max_age_hours: float = MAX_UNDERLYING_AGE_HOURS,
) -> float | None:
    """Fetch a positive price only when its source bar timestamp is recent enough."""
    t = yf.Ticker(ticker)
    now = _utc_timestamp(now_utc)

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


def _latest_completed_futures_close(
    ticker: str,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
    max_age_minutes: float = MAX_FUTURES_CALIBRATION_BAR_AGE_MINUTES,
) -> tuple[float, pd.Timestamp]:
    """
    Fetch the latest completed 5-minute futures bar.

    Yahoo labels intraday candles by their bar-start timestamp. The source
    timestamp returned here is therefore the bar-end time (start + 5 minutes).
    An in-progress candle is never used, and there is deliberately no hourly or
    daily fallback for XAUUSD calibration.
    """
    now = _utc_timestamp(now_utc)
    try:
        hist = yf.Ticker(ticker).history(
            period="2d",
            interval=_FUTURES_CALIBRATION_INTERVAL,
            auto_adjust=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch {_FUTURES_CALIBRATION_INTERVAL} futures history for {ticker}: {exc}") from exc

    if hist.empty or "Close" not in hist.columns:
        raise RuntimeError(f"No {_FUTURES_CALIBRATION_INTERVAL} futures history returned for {ticker}; refusing XAUUSD calibration.")

    bar_starts = pd.to_datetime(hist.index, errors="coerce", utc=True)
    closes = pd.to_numeric(hist["Close"], errors="coerce")
    bars = pd.DataFrame({"bar_start_utc": bar_starts, "close": closes.to_numpy()})
    bars = bars.dropna(subset=["bar_start_utc", "close"])
    bars = bars[np.isfinite(bars["close"]) & (bars["close"] > 0)].copy()
    if bars.empty:
        raise RuntimeError(f"No valid positive {_FUTURES_CALIBRATION_INTERVAL} closes returned for {ticker}.")

    bars["bar_end_utc"] = bars["bar_start_utc"] + pd.Timedelta(
        minutes=_FUTURES_CALIBRATION_BAR_MINUTES
    )
    completed = bars[bars["bar_end_utc"] <= now].sort_values("bar_end_utc")
    if completed.empty:
        raise RuntimeError(
            f"No completed {_FUTURES_CALIBRATION_INTERVAL} bar is available for {ticker}; "
            "the current candle is not eligible for calibration."
        )

    latest = completed.iloc[-1]
    price = float(latest["close"])
    source_time = pd.Timestamp(latest["bar_end_utc"])
    age_minutes = (now - source_time).total_seconds() / 60.0

    if age_minutes < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES):
        raise RuntimeError(
            f"Latest completed futures bar for {ticker} is future-dated by {-age_minutes:.1f} minutes."
        )
    if age_minutes > max_age_minutes:
        raise RuntimeError(
            f"Latest completed {_FUTURES_CALIBRATION_INTERVAL} bar for {ticker} ended at "
            f"{source_time.isoformat()} and is {age_minutes:.1f} minutes old; maximum allowed is "
            f"{max_age_minutes:.1f} minutes. Refusing stale futures calibration."
        )

    return price, source_time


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
    futures_symbol: str | None = None
    futures_asof_utc: str | None = None
    futures_age_minutes: float | None = None
    manual_basis: float | None = None
    manual_basis_asof_utc: str | None = None
    manual_basis_age_minutes: float | None = None
    calibration_method: str = ""


def fetch_live_calibration(
    target_symbol: str,
    proxy_symbol: str,
    broker_spot_override: float | None = None,
    futures_symbol: str | None = None,
    fallback_gold_basis: float | None = None,
    fallback_gold_basis_asof_utc: str | datetime | pd.Timestamp | None = None,
    now_utc: datetime | pd.Timestamp | None = None,
) -> ProxyCalibration:
    """
    Pull reference prices and return auditable timestamps for broker calibration.

    XAUUSD manual-basis calibration requires:
    - a completed 5-minute GC futures bar no more than the configured minutes old;
    - an explicit manual basis and its timezone-aware UTC observation timestamp;
    - a basis timestamp near the selected futures-bar end time.

    No hourly/daily futures fallback is permitted for XAUUSD calibration.
    """
    now = _utc_timestamp(now_utc)
    proxy_spot = _latest_close(proxy_symbol, now_utc=now)
    if proxy_spot is None:
        raise RuntimeError(f"Failed to fetch price data for proxy {proxy_symbol}")

    futures_price: float | None = None
    futures_asof: pd.Timestamp | None = None
    futures_age_minutes: float | None = None
    manual_basis: float | None = None
    manual_basis_asof: pd.Timestamp | None = None
    manual_basis_age_minutes: float | None = None

    if target_symbol == "XAUUSD" and broker_spot_override is None:
        if not futures_symbol:
            raise RuntimeError("XAUUSD manual-basis calibration requires a configured GC futures symbol.")
        futures_price, futures_asof = _latest_completed_futures_close(
            futures_symbol,
            now_utc=now,
        )
        futures_age_minutes = (now - futures_asof).total_seconds() / 60.0

    elif target_symbol != "XAUUSD" and futures_symbol:
        futures_price = _latest_close(futures_symbol, now_utc=now)

    if broker_spot_override is not None:
        broker_spot = float(broker_spot_override)
        calibration_method = "BROKER_SPOT_OVERRIDE"

    elif target_symbol == "NAS100":
        ndx_spot = _latest_close("^NDX", now_utc=now)
        if ndx_spot is None:
            raise RuntimeError("Failed to fetch ^NDX reference price")
        broker_spot = ndx_spot
        calibration_method = "INDEX_REFERENCE"

    elif target_symbol == "XAUUSD":
        if futures_price is None or futures_asof is None:
            raise RuntimeError("No fresh completed GC futures bar is available for XAUUSD calibration.")
        if fallback_gold_basis is None:
            raise RuntimeError(
                "XAUUSD calibration requires a broker spot override or an explicitly configured "
                "PULSEFLOW_GC_XAU_BASIS."
            )
        if not np.isfinite(float(fallback_gold_basis)):
            raise RuntimeError("Configured PULSEFLOW_GC_XAU_BASIS must be finite.")
        if fallback_gold_basis_asof_utc is None:
            raise RuntimeError(
                "Manual XAUUSD basis requires PULSEFLOW_GC_XAU_BASIS_ASOF_UTC "
                "with the timezone-aware UTC time when the GC-minus-spot basis was observed."
            )

        try:
            manual_basis_asof = pd.Timestamp(fallback_gold_basis_asof_utc)
        except Exception as exc:
            raise RuntimeError("PULSEFLOW_GC_XAU_BASIS_ASOF_UTC is not a valid ISO-8601 timestamp.") from exc
        if manual_basis_asof.tzinfo is None:
            raise RuntimeError("PULSEFLOW_GC_XAU_BASIS_ASOF_UTC must include a UTC timezone, for example a trailing Z.")
        manual_basis_asof = manual_basis_asof.tz_convert("UTC")

        manual_basis_age_minutes = (now - manual_basis_asof).total_seconds() / 60.0
        if manual_basis_age_minutes < -MAX_FUTURE_TIMESTAMP_SKEW_MINUTES:
            raise RuntimeError("Manual GC-XAU basis timestamp is in the future; refusing calibration.")
        if manual_basis_age_minutes > MAX_GC_XAU_BASIS_AGE_MINUTES:
            raise RuntimeError(
                f"Manual GC-XAU basis is {manual_basis_age_minutes:.1f} minutes old; maximum allowed is "
                f"{MAX_GC_XAU_BASIS_AGE_MINUTES:.1f} minutes. Refresh the broker/futures paired observation."
            )

        futures_basis_time_skew = abs((manual_basis_asof - futures_asof).total_seconds()) / 60.0
        if futures_basis_time_skew > MAX_GC_XAU_BASIS_FUTURES_SKEW_MINUTES:
            raise RuntimeError(
                f"Manual basis observation differs from the selected GC futures bar-end time by "
                f"{futures_basis_time_skew:.1f} minutes; maximum allowed is "
                f"{MAX_GC_XAU_BASIS_FUTURES_SKEW_MINUTES:.1f} minutes. Re-measure both prices together."
            )

        manual_basis = float(fallback_gold_basis)
        broker_spot = futures_price - manual_basis
        calibration_method = "MANUAL_GC_XAU_BASIS"

    else:
        raise ValueError(f"Unsupported target symbol: {target_symbol}")

    if (
        not np.isfinite(broker_spot)
        or broker_spot <= 0
        or not np.isfinite(proxy_spot)
        or proxy_spot <= 0
    ):
        raise RuntimeError(f"Invalid calibration prices for {target_symbol}/{proxy_symbol}.")

    ratio = broker_spot / proxy_spot
    futures_basis = (
        futures_price - broker_spot
        if futures_price is not None
        else None
    )

    return ProxyCalibration(
        target_symbol=target_symbol,
        proxy_symbol=proxy_symbol,
        broker_spot=round(broker_spot, 2),
        proxy_spot=round(float(proxy_spot), 2),
        ratio=ratio,
        futures_price=round(futures_price, 2) if futures_price is not None else None,
        futures_basis=round(futures_basis, 2) if futures_basis is not None else None,
        calibrated_at_utc=now.isoformat(),
        futures_symbol=futures_symbol if futures_price is not None else None,
        futures_asof_utc=futures_asof.isoformat() if futures_asof is not None else None,
        futures_age_minutes=round(futures_age_minutes, 2) if futures_age_minutes is not None else None,
        manual_basis=manual_basis,
        manual_basis_asof_utc=manual_basis_asof.isoformat() if manual_basis_asof is not None else None,
        manual_basis_age_minutes=(
            round(manual_basis_age_minutes, 2) if manual_basis_age_minutes is not None else None
        ),
        calibration_method=calibration_method,
    )


if __name__ == "__main__":
    from config.settings import (
        MANUAL_GC_XAU_BASIS,
        MANUAL_GC_XAU_BASIS_ASOF_UTC,
    )

    gold_cal = fetch_live_calibration(
        "XAUUSD",
        "GLD",
        futures_symbol="GC=F",
        fallback_gold_basis=MANUAL_GC_XAU_BASIS,
        fallback_gold_basis_asof_utc=MANUAL_GC_XAU_BASIS_ASOF_UTC,
    )
    print(f"XAU/GLD Ratio: {gold_cal.ratio:.4f}")
    print(f"GC price/as-of: {gold_cal.futures_price} / {gold_cal.futures_asof_utc}")
    print(f"GC-XAU basis/as-of: {gold_cal.manual_basis} / {gold_cal.manual_basis_asof_utc}")
    print(f"Broker spot reference: {gold_cal.broker_spot:.2f}")

    nq_cal = fetch_live_calibration("NAS100", "QQQ", futures_symbol="NQ=F")
    print(f"NDX/QQQ Ratio: {nq_cal.ratio:.4f} | NQ Basis: {nq_cal.futures_basis:.2f}")
