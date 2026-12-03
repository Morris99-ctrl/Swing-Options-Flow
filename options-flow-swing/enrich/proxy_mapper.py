# Proxy Calibration for Options Flow Swing Trading

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import time
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from provider_diagnostics import diagnose_provider_failure

from config.settings import (
    GOLD_REFERENCE_BAR_MINUTES,
    GOLD_REFERENCE_INTERVAL,
    MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    MAX_GOLD_REFERENCE_BAR_AGE_MINUTES,
    MAX_GOLD_REFERENCE_PAIR_SKEW_MINUTES,
    MAX_UNDERLYING_AGE_HOURS,
)

_LOGGER = logging.getLogger(__name__)
_GOLD_HISTORY_MAX_ATTEMPTS = 3
_GOLD_HISTORY_RETRY_BASE_SECONDS = 1.0
_PROXY_HISTORY_MAX_ATTEMPTS = 3
_PROXY_HISTORY_RETRY_BASE_SECONDS = 1.0


def _utc_timestamp(value: datetime | pd.Timestamp | None = None) -> pd.Timestamp:
    stamp = pd.Timestamp(value if value is not None else datetime.now(timezone.utc))
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


@dataclass(frozen=True)
class _TimestampedClose:
    price: float
    asof_utc: pd.Timestamp
    interval: str


def _latest_close(
    ticker: str,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
    max_age_hours: float = MAX_UNDERLYING_AGE_HOURS,
) -> _TimestampedClose | None:
    """Fetch a positive price only when its source bar timestamp is recent enough.

    Each bounded retry creates a fresh Yahoo ticker session, then tries the
    configured interval fallbacks. No cached, synthetic, or un-timestamped
    price is accepted when the provider is unavailable.
    """
    now = _utc_timestamp(now_utc)
    failure_categories: list[str] = []

    for attempt in range(1, _PROXY_HISTORY_MAX_ATTEMPTS + 1):
        attempt_categories: list[str] = []
        try:
            session = yf.Ticker(ticker)
        except Exception as exc:
            attempt_categories.append(diagnose_provider_failure(exc).category)
            session = None

        if session is not None:
            for period, interval in [("2d", "5m"), ("5d", "1h"), ("5d", "1d")]:
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message=r".*raise_errors.*deprecated.*",
                            category=DeprecationWarning,
                        )
                        hist = session.history(
                            period=period,
                            interval=interval,
                            raise_errors=True,
                        )
                    if hist is None or hist.empty:
                        attempt_categories.append("empty_response")
                        continue
                    if "Close" not in hist.columns:
                        attempt_categories.append("invalid_data")
                        continue
                    closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
                    if closes.empty:
                        attempt_categories.append("invalid_data")
                        continue
                    price = float(closes.iloc[-1])
                    source_time = pd.to_datetime(closes.index[-1], errors="coerce", utc=True)
                    if not np.isfinite(price) or price <= 0 or pd.isna(source_time):
                        attempt_categories.append("invalid_data")
                        continue
                    age_hours = (now - source_time).total_seconds() / 3600.0
                    if age_hours < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES / 60.0):
                        attempt_categories.append("stale_data")
                        continue
                    if age_hours > max_age_hours:
                        attempt_categories.append("stale_data")
                        continue
                    if attempt > 1:
                        _LOGGER.info(
                            "Recovered proxy reference history for %s on attempt %d/%d; "
                            "previous_failure_categories=%s.",
                            ticker,
                            attempt,
                            _PROXY_HISTORY_MAX_ATTEMPTS,
                            ",".join(dict.fromkeys(failure_categories)),
                        )
                    return _TimestampedClose(
                        price=price,
                        asof_utc=source_time,
                        interval=interval,
                    )
                except Exception as exc:
                    attempt_categories.append(diagnose_provider_failure(exc).category)

        failure_categories.extend(attempt_categories)
        categories = ",".join(dict.fromkeys(attempt_categories)) or "provider_error"
        if attempt < _PROXY_HISTORY_MAX_ATTEMPTS:
            delay_seconds = _PROXY_HISTORY_RETRY_BASE_SECONDS * (2 ** (attempt - 1))
            _LOGGER.warning(
                "Proxy reference history for %s failed on attempt %d/%d across configured intervals; "
                "failure_categories=%s; retrying with a fresh provider session in %.1fs.",
                ticker,
                attempt,
                _PROXY_HISTORY_MAX_ATTEMPTS,
                categories,
                delay_seconds,
            )
            time.sleep(delay_seconds)

    _LOGGER.warning(
        "Proxy reference history unavailable for %s after %d fresh-session attempts across configured "
        "intervals; failure_categories=%s.",
        ticker,
        _PROXY_HISTORY_MAX_ATTEMPTS,
        ",".join(dict.fromkeys(failure_categories)) or "provider_error",
    )
    return None


def _fetch_intraday_history_with_retry(ticker: str) -> pd.DataFrame:
    """
    Fetch one explicitly configured instrument's intraday history with bounded retries.

    Retries provider exceptions and empty responses up to three attempts with
    exponential backoff (1s, then 2s). The ticker is never changed and no
    alternate contract is substituted. Logs expose safe failure categories only.
    """
    last_error: Exception | None = None

    for attempt in range(1, _GOLD_HISTORY_MAX_ATTEMPTS + 1):
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*raise_errors.*deprecated.*",
                    category=DeprecationWarning,
                )
                history = yf.Ticker(ticker).history(
                    period="2d",
                    interval=GOLD_REFERENCE_INTERVAL,
                    auto_adjust=False,
                    raise_errors=True,
                )
            if history is None or history.empty:
                raise RuntimeError(
                    f"Yahoo returned an empty {GOLD_REFERENCE_INTERVAL} history response."
                )
            return history
        except Exception as exc:
            last_error = exc
            diagnostic = diagnose_provider_failure(exc)
            if attempt < _GOLD_HISTORY_MAX_ATTEMPTS:
                delay_seconds = _GOLD_HISTORY_RETRY_BASE_SECONDS * (2 ** (attempt - 1))
                _LOGGER.warning(
                    "Intraday history fetch for %s (%s) failed on attempt %d/%d "
                    "[failure_category=%s, summary=%s, exception_type=%s]; retrying in %.1fs.",
                    ticker,
                    GOLD_REFERENCE_INTERVAL,
                    attempt,
                    _GOLD_HISTORY_MAX_ATTEMPTS,
                    diagnostic.category,
                    diagnostic.summary,
                    type(exc).__name__,
                    delay_seconds,
                )
                time.sleep(delay_seconds)
            else:
                _LOGGER.error(
                    "Intraday history fetch for %s (%s) exhausted %d attempts "
                    "[failure_category=%s, summary=%s, exception_type=%s].",
                    ticker,
                    GOLD_REFERENCE_INTERVAL,
                    _GOLD_HISTORY_MAX_ATTEMPTS,
                    diagnostic.category,
                    diagnostic.summary,
                    type(exc).__name__,
                )

    final_diagnostic = diagnose_provider_failure(last_error)
    error_type = type(last_error).__name__ if last_error is not None else "UnknownError"
    raise RuntimeError(
        f"Failed to fetch {GOLD_REFERENCE_INTERVAL} bars for {ticker} "
        f"after {_GOLD_HISTORY_MAX_ATTEMPTS} attempts. Last failure: "
        f"{final_diagnostic.category} ({final_diagnostic.summary}; {error_type})."
    ) from None


def _completed_intraday_bars(
    ticker: str,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Return completed 5-minute close bars keyed by candle-end UTC time.

    Yahoo's intraday index labels each candle with its start time. We add the
    interval duration, exclude candles that have not yet completed, and preserve
    the real bar-end time for cross-instrument matching and audit.
    """
    now = _utc_timestamp(now_utc)
    history = _fetch_intraday_history_with_retry(ticker)

    if "Close" not in history.columns:
        raise RuntimeError(f"No {GOLD_REFERENCE_INTERVAL} bars returned for {ticker}.")

    starts = pd.to_datetime(history.index, errors="coerce", utc=True)
    closes = pd.to_numeric(history["Close"], errors="coerce")
    bars = pd.DataFrame(
        {
            "bar_start_utc": starts,
            "close": closes.to_numpy(),
        }
    ).dropna(subset=["bar_start_utc", "close"])

    bars = bars[np.isfinite(bars["close"]) & (bars["close"] > 0)].copy()
    if bars.empty:
        raise RuntimeError(f"No valid positive {GOLD_REFERENCE_INTERVAL} closes returned for {ticker}.")

    bars["bar_end_utc"] = bars["bar_start_utc"] + pd.Timedelta(
        GOLD_REFERENCE_BAR_MINUTES, unit="min"
    )
    bars = bars[bars["bar_end_utc"] <= now]
    if bars.empty:
        raise RuntimeError(
            f"No completed {GOLD_REFERENCE_INTERVAL} bar is available for {ticker}; "
            "the current candle is not eligible for futures-native mapping."
        )

    return bars[["bar_end_utc", "close"]].drop_duplicates(
        subset=["bar_end_utc"], keep="last"
    ).sort_values("bar_end_utc").reset_index(drop=True)


def _latest_aligned_gold_reference(
    futures_symbol: str,
    proxy_symbol: str,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
    max_age_minutes: float = MAX_GOLD_REFERENCE_BAR_AGE_MINUTES,
    max_pair_skew_minutes: float = MAX_GOLD_REFERENCE_PAIR_SKEW_MINUTES,
) -> tuple[float, float, pd.Timestamp, pd.Timestamp]:
    """
    Match GC futures and GLD on the same completed 5-minute candle.

    GC supplies the futures-native reference price; GLD supplies the option
    underlier price. Their ratio maps GLD option strikes into GC-equivalent
    price space. This is a GLD-derived proxy mapping, not COMEX GC options GEX.
    """
    now = _utc_timestamp(now_utc)
    futures_bars = _completed_intraday_bars(futures_symbol, now_utc=now).rename(
        columns={"close": "futures_close", "bar_end_utc": "futures_asof_utc"}
    )
    proxy_bars = _completed_intraday_bars(proxy_symbol, now_utc=now).rename(
        columns={"close": "proxy_close", "bar_end_utc": "proxy_asof_utc"}
    )

    pairs = pd.merge_asof(
        futures_bars.sort_values("futures_asof_utc"),
        proxy_bars.sort_values("proxy_asof_utc"),
        left_on="futures_asof_utc",
        right_on="proxy_asof_utc",
        direction="nearest",
        tolerance=pd.Timedelta(max_pair_skew_minutes, unit="min"),
    ).dropna(subset=["proxy_close", "proxy_asof_utc"])

    if pairs.empty:
        raise RuntimeError(
            f"No timestamp-aligned {futures_symbol}/{proxy_symbol} completed "
            f"{GOLD_REFERENCE_INTERVAL} bars found within {max_pair_skew_minutes:.1f} minutes. "
            "Futures-native gold levels are unavailable until both markets have matching data."
        )

    latest = pairs.iloc[-1]
    futures_price = float(latest["futures_close"])
    proxy_price = float(latest["proxy_close"])
    futures_asof = pd.Timestamp(latest["futures_asof_utc"])
    proxy_asof = pd.Timestamp(latest["proxy_asof_utc"])
    futures_age = (now - futures_asof).total_seconds() / 60.0
    proxy_age = (now - proxy_asof).total_seconds() / 60.0
    pair_skew = abs((futures_asof - proxy_asof).total_seconds()) / 60.0

    if futures_age < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES) or proxy_age < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES):
        raise RuntimeError("A futures/GLD reference bar is future-dated; refusing futures-native mapping.")
    if futures_age > max_age_minutes or proxy_age > max_age_minutes:
        raise RuntimeError(
            f"Aligned {futures_symbol}/{proxy_symbol} bars are stale "
            f"(GC age {futures_age:.1f}m; GLD age {proxy_age:.1f}m). "
            f"Maximum allowed is {max_age_minutes:.1f}m. Refresh during an active, overlapping session."
        )
    if pair_skew > max_pair_skew_minutes:
        raise RuntimeError(
            f"GC and GLD bar-end timestamps differ by {pair_skew:.1f} minutes; "
            f"maximum allowed is {max_pair_skew_minutes:.1f} minutes."
        )
    if not np.isfinite(futures_price) or futures_price <= 0 or not np.isfinite(proxy_price) or proxy_price <= 0:
        raise RuntimeError("Invalid GC or GLD price in aligned futures-native reference pair.")

    return futures_price, proxy_price, futures_asof, proxy_asof


@dataclass(frozen=True)
class ProxyCalibration:
    target_symbol: str
    proxy_symbol: str
    reference_price: float
    proxy_spot: float
    ratio: float
    reference_symbol: str
    calibrated_at_utc: str = ""
    reference_asof_utc: str | None = None
    proxy_asof_utc: str | None = None
    reference_age_minutes: float | None = None
    proxy_age_minutes: float | None = None
    calibration_method: str = ""
    reference_source_symbol: str | None = None
    reference_interval: str | None = None
    proxy_interval: str | None = None
    source_pair_skew_minutes: float | None = None

    @property
    def broker_spot(self) -> float:
        """Backward-compatible alias; for XAUUSD this is a GC-equivalent, not broker spot."""
        return self.reference_price

    def proxy_strike_to_broker(self, strike: float | pd.Series | np.ndarray):
        """Backward-compatible alias for mapping an option strike into reference-price space."""
        return np.round(strike * self.ratio, 2)

    def proxy_strike_to_reference(self, strike: float | pd.Series | np.ndarray):
        """Map a GLD/QQQ option strike into the configured reference instrument's price space."""
        return np.round(strike * self.ratio, 2)

    def broker_to_proxy_strike(self, reference_level: float) -> float:
        return round(reference_level / self.ratio, 2)


def fetch_live_calibration(
    target_symbol: str,
    proxy_symbol: str,
    broker_spot_override: float | None = None,
    futures_symbol: str | None = None,
    now_utc: datetime | pd.Timestamp | None = None,
) -> ProxyCalibration:
    """
    Build an auditable reference mapping.

    XAUUSD is represented in explicit GC futures-equivalent price space:
    GC and GLD must have completed, timestamp-aligned 5-minute bars. No broker
    spot basis is estimated or applied. Users can translate displayed GC levels
    manually using their contemporaneous broker GC-XAUUSD difference.

    NAS100 keeps its existing NDX/QQQ reference mapping and optional broker override.
    """
    now = _utc_timestamp(now_utc)

    if target_symbol == "XAUUSD":
        if broker_spot_override is not None:
            raise ValueError(
                "XAUUSD gold levels are futures-native in this mode. Broker spot overrides are disabled; "
                "translate GC-equivalent levels manually using a contemporaneous broker basis."
            )
        if not futures_symbol:
            raise RuntimeError("XAUUSD futures-native mapping requires an explicit GC contract symbol.")

        futures_price, proxy_spot, futures_asof, proxy_asof = _latest_aligned_gold_reference(
            futures_symbol,
            proxy_symbol,
            now_utc=now,
        )
        reference_age = (now - futures_asof).total_seconds() / 60.0
        proxy_age = (now - proxy_asof).total_seconds() / 60.0
        ratio = futures_price / proxy_spot
        return ProxyCalibration(
            target_symbol=target_symbol,
            proxy_symbol=proxy_symbol,
            reference_price=round(futures_price, 2),
            proxy_spot=round(proxy_spot, 2),
            ratio=ratio,
            reference_symbol=futures_symbol,
            calibrated_at_utc=now.isoformat(),
            reference_asof_utc=futures_asof.isoformat(),
            proxy_asof_utc=proxy_asof.isoformat(),
            reference_age_minutes=round(reference_age, 2),
            proxy_age_minutes=round(proxy_age, 2),
            calibration_method="GLD_TO_GC_FUTURES_EQUIVALENT",
            reference_source_symbol=futures_symbol,
            reference_interval=GOLD_REFERENCE_INTERVAL,
            proxy_interval=GOLD_REFERENCE_INTERVAL,
            source_pair_skew_minutes=round(
                abs((futures_asof - proxy_asof).total_seconds()) / 60.0,
                2,
            ),
        )

    proxy_quote = _latest_close(proxy_symbol, now_utc=now)
    if proxy_quote is None:
        raise RuntimeError(
            f"Failed to fetch price data for proxy {proxy_symbol}; "
            "see preceding provider-history diagnostics for failure categories."
        )

    reference_quote: _TimestampedClose | None = None
    if broker_spot_override is not None:
        reference_price = float(broker_spot_override)
        reference_symbol = target_symbol
        calibration_method = "BROKER_SPOT_OVERRIDE"
    elif target_symbol == "NAS100":
        reference_quote = _latest_close("^NDX", now_utc=now)
        if reference_quote is None:
            raise RuntimeError(
                "Failed to fetch ^NDX reference price; "
                "see preceding provider-history diagnostics for failure categories."
            )
        reference_price = reference_quote.price
        reference_symbol = target_symbol
        calibration_method = "INDEX_REFERENCE"
    else:
        raise ValueError(f"Unsupported target symbol: {target_symbol}")

    proxy_spot = proxy_quote.price
    if not np.isfinite(reference_price) or reference_price <= 0 or not np.isfinite(proxy_spot) or proxy_spot <= 0:
        raise RuntimeError(f"Invalid calibration prices for {target_symbol}/{proxy_symbol}.")

    reference_asof = reference_quote.asof_utc if reference_quote is not None else None
    reference_age = (
        (now - reference_asof).total_seconds() / 60.0
        if reference_asof is not None
        else None
    )
    proxy_age = (now - proxy_quote.asof_utc).total_seconds() / 60.0
    pair_skew = (
        abs((reference_asof - proxy_quote.asof_utc).total_seconds()) / 60.0
        if reference_asof is not None
        else None
    )

    return ProxyCalibration(
        target_symbol=target_symbol,
        proxy_symbol=proxy_symbol,
        reference_price=round(reference_price, 2),
        proxy_spot=round(proxy_spot, 2),
        ratio=reference_price / proxy_spot,
        reference_symbol=reference_symbol,
        calibrated_at_utc=now.isoformat(),
        reference_asof_utc=reference_asof.isoformat() if reference_asof is not None else None,
        proxy_asof_utc=proxy_quote.asof_utc.isoformat(),
        reference_age_minutes=round(reference_age, 2) if reference_age is not None else None,
        proxy_age_minutes=round(proxy_age, 2),
        calibration_method=calibration_method,
        reference_source_symbol="^NDX" if reference_quote is not None else None,
        reference_interval=reference_quote.interval if reference_quote is not None else None,
        proxy_interval=proxy_quote.interval,
        source_pair_skew_minutes=round(pair_skew, 2) if pair_skew is not None else None,
    )
