# Swing Level Computation for Options Flow Swing Trading

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd

from config.settings import SWING_INSTRUMENTS
from enrich.greeks_and_gex import run_enrichment_for_latest_snapshot
from enrich.proxy_mapper import fetch_live_calibration


@dataclass
class SwingLevelSummary:
    target_symbol: str
    proxy_symbol: str
    snapshot_date: str
    proxy_spot: float
    broker_spot_est: float
    conversion_ratio: float
    total_net_gex_m: float          # Total net GEX in $ millions per 1% move
    regime: str                     # "POSITIVE_GAMMA (Mean Reversion)" or "NEGATIVE_GAMMA (Trend Expansion)"
    put_call_oi_ratio: float
    call_wall_proxy: float
    call_wall_broker: float
    put_wall_proxy: float
    put_wall_broker: float
    gamma_flip_proxy: float | None
    gamma_flip_broker: float | None
    top_gex_magnet_proxy: float
    top_gex_magnet_broker: float
    # "broker" fields above are retained for storage/backward compatibility.
    # For XAUUSD they now hold GC futures-equivalent values, never XAUUSD spot.
    reference_symbol: str = ""
    reference_asof_utc: str | None = None
    proxy_asof_utc: str | None = None
    reference_age_minutes: float | None = None
    proxy_age_minutes: float | None = None
    calibration_method: str = ""
    futures_symbol: str | None = None
    futures_price: float | None = None
    calibrated_at_utc: str | None = None
    reference_source_symbol: str | None = None
    reference_interval: str | None = None
    proxy_interval: str | None = None
    source_pair_skew_minutes: float | None = None


def _estimate_gamma_flip(strike_gex: pd.DataFrame, spot: float) -> float | None:
    """
    Finds the strike closest to spot where net GEX crosses from negative to positive (or vice versa).
    """
    df = strike_gex.sort_values("strike").reset_index(drop=True)
    gex = df["net_gex"].to_numpy()
    strikes = df["strike"].to_numpy()

    candidates: list[float] = []
    for i in range(len(df) - 1):
        if gex[i] == 0:
            candidates.append(float(strikes[i]))
        elif (gex[i] < 0 and gex[i + 1] > 0) or (gex[i] > 0 and gex[i + 1] < 0):
            # Linear interpolation between adjacent strikes
            denom = abs(gex[i]) + abs(gex[i + 1])
            weight = abs(gex[i]) / denom if denom > 0 else 0.5
            flip_strike = strikes[i] + weight * (strikes[i + 1] - strikes[i])
            candidates.append(float(flip_strike))

    if not candidates:
        return None
    return min(candidates, key=lambda x: abs(x - spot))


def compute_swing_levels(
    strike_gex: pd.DataFrame,
    target_symbol: str,
    broker_spot_override: float | None = None,
) -> SwingLevelSummary:
    cfg = SWING_INSTRUMENTS[target_symbol]
    cal = fetch_live_calibration(
        target_symbol=target_symbol,
        proxy_symbol=cfg.primary_proxy,
        broker_spot_override=broker_spot_override,
        futures_symbol=cfg.futures_proxy,
    )

    spot = float(strike_gex["spot_price"].iloc[0])
    total_call_oi = float(strike_gex["call_oi"].sum())
    total_put_oi = float(strike_gex["put_oi"].sum())
    pcr_oi = round(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else np.nan

    total_net_gex = float(strike_gex["net_gex"].sum())
    regime = (
        "POSITIVE_GAMMA (Range / Mean Reversion)"
        if total_net_gex >= 0
        else "NEGATIVE_GAMMA (Trend / Expansion)"
    )

    # Call Wall = strike with highest Call OI (resistance / upside pin)
    call_wall_row = strike_gex.loc[strike_gex["call_oi"].idxmax()]
    call_wall_proxy = float(call_wall_row["strike"])

    # Put Wall = strike with highest Put OI (support / downside pin)
    put_wall_row = strike_gex.loc[strike_gex["put_oi"].idxmax()]
    put_wall_proxy = float(put_wall_row["strike"])

    # Largest absolute GEX strike = primary dealer positioning magnet/pivot
    magnet_row = strike_gex.loc[strike_gex["net_gex"].abs().idxmax()]
    magnet_proxy = float(magnet_row["strike"])

    gamma_flip_proxy = _estimate_gamma_flip(strike_gex, spot)

    return SwingLevelSummary(
        target_symbol=target_symbol,
        proxy_symbol=cfg.primary_proxy,
        snapshot_date=pd.to_datetime(strike_gex["snapshot_date"].iloc[0]).strftime("%Y-%m-%d"),
        proxy_spot=round(spot, 2),
        broker_spot_est=cal.reference_price,
        conversion_ratio=round(cal.ratio, 4),
        total_net_gex_m=round(total_net_gex / 1e6, 2),
        regime=regime,
        put_call_oi_ratio=pcr_oi,
        call_wall_proxy=call_wall_proxy,
        call_wall_broker=float(cal.proxy_strike_to_reference(call_wall_proxy)),
        put_wall_proxy=put_wall_proxy,
        put_wall_broker=float(cal.proxy_strike_to_reference(put_wall_proxy)),
        gamma_flip_proxy=round(gamma_flip_proxy, 2) if gamma_flip_proxy is not None else None,
        gamma_flip_broker=(
            float(cal.proxy_strike_to_reference(gamma_flip_proxy)) if gamma_flip_proxy is not None else None
        ),
        top_gex_magnet_proxy=magnet_proxy,
        top_gex_magnet_broker=float(cal.proxy_strike_to_reference(magnet_proxy)),
        reference_symbol=cal.reference_symbol,
        reference_asof_utc=cal.reference_asof_utc,
        proxy_asof_utc=cal.proxy_asof_utc,
        reference_age_minutes=cal.reference_age_minutes,
        proxy_age_minutes=cal.proxy_age_minutes,
        calibration_method=cal.calibration_method,
        futures_symbol=cfg.futures_proxy if target_symbol == "XAUUSD" else None,
        futures_price=cal.reference_price if target_symbol == "XAUUSD" else None,
        calibrated_at_utc=cal.calibrated_at_utc,
        reference_source_symbol=cal.reference_source_symbol,
        reference_interval=cal.reference_interval,
        proxy_interval=cal.proxy_interval,
        source_pair_skew_minutes=cal.source_pair_skew_minutes,
    )

def classify_call_wall_action(
    total_net_gex_m: float,
    skew_label: str,
    put_call_oi_ratio: float,
) -> tuple[str, str]:
    """
    Returns (action_tag, explanation) for Call Wall price action on multi-day swings.
    Avoids treating Call Walls as automatic short-fade zones when call skew or negative GEX dominates.
    """
    if total_net_gex_m < 0 and skew_label == "CALL_SKEW_SQUEEZE":
        return (
            "SQUEEZE_WATCH_NO_BLIND_SHORT",
            "Negative GEX + positive call skew: upside call hedging can fuel continuation through the Call Wall rather than a clean fade.",
        )
    if total_net_gex_m < 0:
        return (
            "EXPANSION_CAUTION",
            "Negative GEX regime: dealers amplify directional moves; wait for confirmed rejection candle/structure before fading.",
        )
    if put_call_oi_ratio < 0.75 and skew_label == "CALL_SKEW_SQUEEZE":
        return (
            "PIN_OR_BREAKOUT_TEST",
            "Call-heavy positioning: watch for pinning into expiration or clean breakout above Call Wall.",
        )
    return (
        "RANGE_RESISTANCE_CANDIDATE",
        "Positive GEX & balanced/put-heavy skew: Call Wall is more likely to act as mean-reverting supply.",
    )

if __name__ == "__main__":
    profiles = run_enrichment_for_latest_snapshot()
    for sym, gex_df in profiles.items():
        summary = compute_swing_levels(gex_df, sym)
        print(f"\n=== {summary.target_symbol} ({summary.proxy_symbol}) | Snap: {summary.snapshot_date} ===")
        for k, v in asdict(summary).items():
            print(f"  {k}: {v}")

            