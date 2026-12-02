
# Swing Regime Backtest

from dataclasses import asdict, dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
import logging
import time
import warnings
logger = logging.getLogger(__name__)

_DAILY_HISTORY_MAX_ATTEMPTS = 3
_DAILY_HISTORY_RETRY_BASE_SECONDS = 1.0

from config.settings import SWING_INSTRUMENTS
from enrich.greeks_and_gex import enrich_chain_df, aggregate_strike_gex
from signals.swing_levels import compute_swing_levels

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CHAIN_DIR = BASE_DIR / "data" / "raw" / "options_chains"


@dataclass
class RegimeBacktestStats:
    target_symbol: str
    proxy_symbol: str
    horizon_days: int
    snapshots_evaluated: int
    neg_gex_count: int
    pos_gex_count: int
    neg_gex_avg_net_ret_pct: float
    pos_gex_avg_net_ret_pct: float
    neg_gex_win_rate_pct: float
    pos_gex_win_rate_pct: float
    spread_cost_pct: float


@dataclass
class WallReactionStats:
    target_symbol: str
    proxy_symbol: str
    wall_type: str              # "PUT_WALL" (long bounce test) or "CALL_WALL" (short fade test)
    zone_band_pct: float        # Distance threshold around wall (e.g., 1.5%)
    horizon_days: int
    sample_events: int
    avg_directional_net_ret_pct: float
    win_rate_pct: float
    avg_adverse_move_pct: float
    spread_cost_pct: float


def load_historical_chain_snapshots(
    target_symbol: str,
    root_dir: Path = RAW_CHAIN_DIR,
) -> list[tuple[str, pd.DataFrame]]:
    """
    Loads all saved raw Parquet snapshots for a target symbol sorted chronologically.
    """
    snapshots: list[tuple[str, pd.DataFrame]] = []
    if not root_dir.exists():
        return snapshots

    for date_dir in sorted(root_dir.glob("snapshot_date=*")):
        snap_label = date_dir.name.replace("snapshot_date=", "")
        snap_date_str = pd.to_datetime(snap_label).strftime("%Y-%m-%d")
        chain_file = date_dir / f"symbol={target_symbol}" / "chain.parquet"
        if chain_file.exists():
            df = pd.read_parquet(chain_file)
            if not df.empty:
                snapshots.append((snap_date_str, df))

    return snapshots


def _fetch_proxy_daily_history(proxy_symbol: str, lookback_period: str = "2y") -> pd.DataFrame:
    """
    Fetch daily OHLCV bars with bounded retries for optional historical research.

    A failed/empty Yahoo response never becomes a synthetic price series. After
    three unsuccessful attempts, return an empty frame so the calling research
    routine can skip its statistic without blocking live signal generation.
    """
    last_error: Exception | None = None

    for attempt in range(1, _DAILY_HISTORY_MAX_ATTEMPTS + 1):
        try:
            # A fresh Ticker object per attempt avoids reusing instance-local
            # history state after a transient cookie/session/network failure.
            # raise_errors=True lets this wrapper retry instead of treating a
            # provider exception as an ordinary empty result.
            with warnings.catch_warnings():
                # yfinance 1.x deprecates this compatibility argument but still
                # supports it. Suppress only that known deprecation warning.
                warnings.filterwarnings(
                    "ignore",
                    message=r".*raise_errors.*deprecated.*",
                    category=DeprecationWarning,
                )
                hist = yf.Ticker(proxy_symbol).history(
                    period=lookback_period,
                    interval="1d",
                    raise_errors=True,
                )

            required_columns = {"Open", "High", "Low", "Close", "Volume"}
            if hist is None or hist.empty:
                raise RuntimeError("Yahoo returned an empty daily history response.")
            missing_columns = required_columns.difference(hist.columns)
            if missing_columns:
                raise RuntimeError(
                    "Yahoo daily history response is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )

            df = hist[["Open", "High", "Low", "Close", "Volume"]].dropna(
                subset=["Close"]
            ).copy()
            if df.empty:
                raise RuntimeError("Yahoo daily history contained no valid closing prices.")

            df["date_str"] = (
                pd.to_datetime(df.index)
                .tz_localize(None)
                .strftime("%Y-%m-%d")
            )
            df = (
                df.drop_duplicates(subset=["date_str"])
                .sort_values("date_str")
                .reset_index(drop=True)
            )
            if df.empty:
                raise RuntimeError("Yahoo daily history was empty after date normalization.")

            if attempt > 1:
                logger.info(
                    "Recovered %s daily history (%s) on attempt %d/%d.",
                    proxy_symbol,
                    lookback_period,
                    attempt,
                    _DAILY_HISTORY_MAX_ATTEMPTS,
                )
            return df

        except Exception as exc:
            last_error = exc
            if attempt >= _DAILY_HISTORY_MAX_ATTEMPTS:
                break

            delay_seconds = _DAILY_HISTORY_RETRY_BASE_SECONDS * (2 ** (attempt - 1))
            logger.warning(
                "Daily history fetch for %s (%s, 1d) failed on attempt %d/%d "
                "(%s: %s); retrying in %.1fs.",
                proxy_symbol,
                lookback_period,
                attempt,
                _DAILY_HISTORY_MAX_ATTEMPTS,
                type(exc).__name__,
                exc,
                delay_seconds,
            )
            time.sleep(delay_seconds)

    logger.warning(
        "Historical research unavailable for %s (%s, 1d) after %d attempts; "
        "skipping this research calculation. Last error: %s: %s",
        proxy_symbol,
        lookback_period,
        _DAILY_HISTORY_MAX_ATTEMPTS,
        type(last_error).__name__ if last_error is not None else "UnknownError",
        last_error,
    )
    return pd.DataFrame()


def _is_fallback_snapshot(chain_df: pd.DataFrame, snap_date: str) -> bool:
    """Detects whether a chain snapshot came from a fallback date rather than the requested date."""
    if chain_df is None or chain_df.empty:
        return False
    if "is_fallback_snapshot" in chain_df.columns:
        return bool(pd.Series(chain_df["is_fallback_snapshot"]).fillna(False).any())
    if {"snapshot_date", "requested_snapshot_date"}.issubset(chain_df.columns):
        req_vals = chain_df["requested_snapshot_date"].dropna().astype(str)
        eff_vals = chain_df["snapshot_date"].dropna().astype(str)
        if not req_vals.empty and not eff_vals.empty:
            return req_vals.iloc[0].strip() != eff_vals.iloc[0].strip()
        if not eff_vals.empty and eff_vals.iloc[0].strip() != str(snap_date).strip():
            return True
    return False


def run_swing_regime_backtest(
    target_symbol: str,
    horizon_days: int = 5,
    spread_cost_pct: float = 0.08,
    as_of_date: str | None = None,
    include_fallback_snapshots: bool = True,
) -> RegimeBacktestStats | None:
    """
    Evaluates forward N-day proxy returns conditioned on saved snapshot GEX regime.
    Enters on the next trading day after snapshot_date to avoid lookahead bias,
    strictly enforces `snapshot_date <= as_of_date` and bar dates `<= as_of_date`,
    and tracks fallback snapshots for auditability.
    """
    cfg = SWING_INSTRUMENTS[target_symbol]
    cutoff_str = pd.to_datetime(as_of_date).strftime("%Y-%m-%d") if as_of_date else None

    snapshots = load_historical_chain_snapshots(target_symbol)
    if not snapshots:
        return None

    if cutoff_str is not None:
        snapshots = [
            (snap_date, df)
            for snap_date, df in snapshots
            if pd.to_datetime(snap_date).strftime("%Y-%m-%d") <= cutoff_str
        ]
        if not snapshots:
            return None

    hist_df = _fetch_proxy_daily_history(cfg.primary_proxy, lookback_period="1y")
    if hist_df.empty:
        return None

    if cutoff_str is not None:
        hist_df = hist_df[hist_df["date_str"] <= cutoff_str].reset_index(drop=True)
        if hist_df.empty:
            return None

    date_to_idx = {d: i for i, d in enumerate(hist_df["date_str"])}
    closes = hist_df["Close"].to_numpy(dtype=np.float64)

    records: list[dict] = []
    fallback_count = 0

    for snap_date, chain_df in snapshots:
        is_fallback = _is_fallback_snapshot(chain_df, snap_date)
        if is_fallback:
            fallback_count += 1
        if is_fallback and not include_fallback_snapshots:
            continue

        if snap_date not in date_to_idx:
            continue
        entry_idx = date_to_idx[snap_date] + 1
        exit_idx = entry_idx + horizon_days
        if exit_idx >= len(closes):
            continue

        entry_price = float(closes[entry_idx])
        exit_price = float(closes[exit_idx])
        if entry_price <= 0:
            continue

        net_ret_pct = ((exit_price - entry_price) / entry_price) * 100.0 - spread_cost_pct

        enriched = enrich_chain_df(chain_df)
        strike_gex = aggregate_strike_gex(enriched)
        if strike_gex.empty:
            continue

        net_gex = float(strike_gex["net_gex"].sum())
        records.append(
            {
                "snapshot_date": snap_date,
                "as_of_date": cutoff_str,
                "is_fallback_snapshot": is_fallback,
                "is_pos_gex": net_gex >= 0,
                "net_ret_pct": net_ret_pct,
            }
        )

    if not records:
        return None

    if fallback_count > 0:
        logger.info(
            "[%s | as_of=%s] Evaluated %d snapshots (%d flagged as fallback; include_fallback=%s)",
            target_symbol,
            cutoff_str or "latest",
            len(records),
            fallback_count,
            include_fallback_snapshots,
        )

    bt_df = pd.DataFrame(records)
    pos_df = bt_df[bt_df["is_pos_gex"]]
    neg_df = bt_df[~bt_df["is_pos_gex"]]

    return RegimeBacktestStats(
        target_symbol=target_symbol,
        proxy_symbol=cfg.primary_proxy,
        horizon_days=horizon_days,
        snapshots_evaluated=len(bt_df),
        neg_gex_count=len(neg_df),
        pos_gex_count=len(pos_df),
        neg_gex_avg_net_ret_pct=round(float(neg_df["net_ret_pct"].mean()), 3) if not neg_df.empty else 0.0,
        pos_gex_avg_net_ret_pct=round(float(pos_df["net_ret_pct"].mean()), 3) if not pos_df.empty else 0.0,
        neg_gex_win_rate_pct=round(float((neg_df["net_ret_pct"] > 0).mean() * 100.0), 1) if not neg_df.empty else 0.0,
        pos_gex_win_rate_pct=round(float((pos_df["net_ret_pct"] > 0).mean() * 100.0), 1) if not pos_df.empty else 0.0,
        spread_cost_pct=spread_cost_pct,
    )


def evaluate_historical_wall_reactions(
    target_symbol: str,
    wall_strike_proxy: float,
    wall_type: str = "PUT_WALL",
    zone_band_pct: float = 1.5,
    horizon_days: int = 5,
    lookback_period: str = "2y",
    spread_cost_pct: float = 0.08,
) -> WallReactionStats | None:
    """
    Tests historical multi-day reactions when price enters within `zone_band_pct` of a wall strike.
    - PUT_WALL: tests a long bounce setup when intraday Low touches/enters [wall*(1-band), wall*(1+band)].
    - CALL_WALL: tests a short fade setup when intraday High touches/enters [wall*(1-band), wall*(1+band)].
    """
    if wall_type not in {"PUT_WALL", "CALL_WALL"}:
        raise ValueError("wall_type must be 'PUT_WALL' or 'CALL_WALL'")

    cfg = SWING_INSTRUMENTS[target_symbol]
    hist_df = _fetch_proxy_daily_history(cfg.primary_proxy, lookback_period=lookback_period)
    if hist_df.empty or len(hist_df) <= horizon_days + 2:
        return None

    low_bound = wall_strike_proxy * (1.0 - zone_band_pct / 100.0)
    high_bound = wall_strike_proxy * (1.0 + zone_band_pct / 100.0)

    lows = hist_df["Low"].to_numpy(dtype=np.float64)
    highs = hist_df["High"].to_numpy(dtype=np.float64)
    closes = hist_df["Close"].to_numpy(dtype=np.float64)

    directional_rets: list[float] = []
    adverse_moves: list[float] = []
    last_trigger_idx = -horizon_days  # Avoid overlapping duplicate triggers inside same swing window

    for i in range(len(hist_df) - horizon_days - 1):
        if i - last_trigger_idx < horizon_days:
            continue

        touched = (lows[i] <= high_bound) and (highs[i] >= low_bound)
        if not touched:
            continue

        entry = closes[i]
        exit_price = closes[i + horizon_days]
        win_lows = lows[i + 1 : i + horizon_days + 1]
        win_highs = highs[i + 1 : i + horizon_days + 1]

        if wall_type == "PUT_WALL":
            # Long bounce expectation
            gross_dir_pct = ((exit_price - entry) / entry) * 100.0
            max_adverse_pct = ((entry - float(win_lows.min())) / entry) * 100.0
        else:
            # Short fade expectation
            gross_dir_pct = ((entry - exit_price) / entry) * 100.0
            max_adverse_pct = ((float(win_highs.max()) - entry) / entry) * 100.0

        directional_rets.append(gross_dir_pct - spread_cost_pct)
        adverse_moves.append(max_adverse_pct)
        last_trigger_idx = i

    if not directional_rets:
        return None

    arr_ret = np.asarray(directional_rets, dtype=np.float64)
    arr_adv = np.asarray(adverse_moves, dtype=np.float64)

    return WallReactionStats(
        target_symbol=target_symbol,
        proxy_symbol=cfg.primary_proxy,
        wall_type=wall_type,
        zone_band_pct=zone_band_pct,
        horizon_days=horizon_days,
        sample_events=len(arr_ret),
        avg_directional_net_ret_pct=round(float(arr_ret.mean()), 3),
        win_rate_pct=round(float((arr_ret > 0).mean() * 100.0), 1),
        avg_adverse_move_pct=round(float(arr_adv.mean()), 3),
        spread_cost_pct=spread_cost_pct,
    )


def load_historical_chain_snapshots(
    target_symbol: str,
    root_dir: Path = RAW_CHAIN_DIR,
    as_of_date: str | None = None,
) -> list[tuple[str, pd.DataFrame]]:
    """
    Loads all saved raw Parquet snapshots for a target symbol sorted chronologically,
    strictly enforcing `snapshot_date <= as_of_date` when `as_of_date` is provided.
    """
    snapshots: list[tuple[str, pd.DataFrame]] = []
    if not root_dir.exists():
        return snapshots

    cutoff_str = pd.to_datetime(as_of_date).strftime("%Y-%m-%d") if as_of_date else None

    for date_dir in sorted(root_dir.glob("snapshot_date=*")):
        snap_label = date_dir.name.replace("snapshot_date=", "")
        snap_date_str = pd.to_datetime(snap_label).strftime("%Y-%m-%d")
        if cutoff_str is not None and snap_date_str > cutoff_str:
            continue

        chain_file = date_dir / f"symbol={target_symbol}" / "chain.parquet"
        if chain_file.exists():
            df = pd.read_parquet(chain_file)
            if not df.empty:
                snapshots.append((snap_date_str, df))

    return snapshots

if __name__ == "__main__":
    from enrich.greeks_and_gex import run_enrichment_for_latest_snapshot

    profiles = run_enrichment_for_latest_snapshot()
    for sym, gex_df in profiles.items():
        summary = compute_swing_levels(gex_df, sym)

        reg_stats = run_swing_regime_backtest(sym, horizon_days=5, spread_cost_pct=0.08)
        print(f"\n================ {sym} ({summary.proxy_symbol}) Swing Backtest ================")
        if reg_stats is None:
            print("  [Snapshot Regime Test] Not enough multi-day snapshots yet; daily snapshots will accumulate.")
        else:
            print("  [Snapshot Regime Test]:", asdict(reg_stats))

        put_stats = evaluate_historical_wall_reactions(
            target_symbol=sym,
            wall_strike_proxy=summary.put_wall_proxy,
            wall_type="PUT_WALL",
            zone_band_pct=1.5,
            horizon_days=5,
            lookback_period="2y",
            spread_cost_pct=0.08,
        )
        call_stats = evaluate_historical_wall_reactions(
            target_symbol=sym,
            wall_strike_proxy=summary.call_wall_proxy,
            wall_type="CALL_WALL",
            zone_band_pct=1.5,
            horizon_days=5,
            lookback_period="2y",
            spread_cost_pct=0.08,
        )

        if put_stats:
            print("  [Historical Put Wall Bounce Test]:", asdict(put_stats))
        else:
            print(f"  [Historical Put Wall Bounce Test]: No non-overlapping touches near {summary.put_wall_proxy} in 2y window.")

        if call_stats:
            print("  [Historical Call Wall Fade Test]:", asdict(call_stats))
        else:
            print(f"  [Historical Call Wall Fade Test]: No non-overlapping touches near {summary.call_wall_proxy} in 2y window.")

            