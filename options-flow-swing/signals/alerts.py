# 

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import urllib.request

from signals.swing_levels import SwingLevelSummary

BASE_DIR = Path(__file__).resolve().parent.parent
ALERT_LOG_PATH = BASE_DIR / "data" / "processed" / "alert_history.jsonl"


@dataclass
class SwingAlert:
    timestamp_utc: str
    target_symbol: str
    severity: str          # "INFO", "WATCH", "ACTIONABLE"
    trigger_type: str      # "GAMMA_FLIP_PROXIMITY", "PUT_WALL_ZONE", "CALL_WALL_ZONE", "EXTREME_PCR"
    message: str


def evaluate_swing_alerts(
    summary: SwingLevelSummary,
    wall_proximity_pct: float = 0.75,
    flip_proximity_pct: float = 0.35,
    high_pcr_threshold: float = 1.80,
) -> list[SwingAlert]:
    """
    Evaluates multi-day swing conditions for XAUUSD or NAS100 without triggering on noisy intraday ticks.
    """
    now_utc = datetime.now(timezone.utc).isoformat()
    alerts: list[SwingAlert] = []
    spot = summary.broker_spot_est

    if spot <= 0:
        return alerts

    # 1. Gamma Flip Proximity / Regime Inflection
    if summary.gamma_flip_broker is not None:
        flip_dist_pct = abs(spot - summary.gamma_flip_broker) / spot * 100.0
        if flip_dist_pct <= flip_proximity_pct:
            alerts.append(
                SwingAlert(
                    timestamp_utc=now_utc,
                    target_symbol=summary.target_symbol,
                    severity="ACTIONABLE",
                    trigger_type="GAMMA_FLIP_PROXIMITY",
                    message=(
                        f"{summary.target_symbol} spot ({spot:,.2f}) is within {flip_dist_pct:.2f}% of "
                        f"Gamma Flip ({summary.gamma_flip_broker:,.2f}). Current regime: {summary.regime}."
                    ),
                )
            )

    # 2. Put Wall Support Zone (Long bounce watch — backed by backtest asymmetry)
    put_dist_pct = abs(spot - summary.put_wall_broker) / spot * 100.0
    if put_dist_pct <= wall_proximity_pct:
        alerts.append(
            SwingAlert(
                timestamp_utc=now_utc,
                target_symbol=summary.target_symbol,
                severity="ACTIONABLE",
                trigger_type="PUT_WALL_ZONE",
                message=(
                    f"{summary.target_symbol} spot ({spot:,.2f}) is inside the Put Wall support zone "
                    f"({summary.put_wall_broker:,.2f} / {summary.proxy_symbol} {summary.put_wall_proxy}). "
                    f"Watch for multi-day bullish reversal confirmation."
                ),
            )
        )

    # 3. Call Wall Resistance Zone (Caution on chasing longs; do NOT fade blindly in negative GEX)
    call_dist_pct = abs(spot - summary.call_wall_broker) / spot * 100.0
    if call_dist_pct <= wall_proximity_pct:
        alerts.append(
            SwingAlert(
                timestamp_utc=now_utc,
                target_symbol=summary.target_symbol,
                severity="WATCH",
                trigger_type="CALL_WALL_ZONE",
                message=(
                    f"{summary.target_symbol} spot ({spot:,.2f}) is testing the Call Wall "
                    f"({summary.call_wall_broker:,.2f} / {summary.proxy_symbol} {summary.call_wall_proxy}). "
                    f"In {summary.regime}, monitor for breakout vs. profit-taking."
                ),
            )
        )

    # 4. Extreme Put/Call OI Positioning
    if summary.put_call_oi_ratio >= high_pcr_threshold:
        alerts.append(
            SwingAlert(
                timestamp_utc=now_utc,
                target_symbol=summary.target_symbol,
                severity="INFO",
                trigger_type="EXTREME_PCR",
                message=(
                    f"{summary.target_symbol} ({summary.proxy_symbol}) Put/Call OI ratio is elevated at "
                    f"{summary.put_call_oi_ratio:.2f} (heavy downside hedging / potential fuel for short squeeze)."
                ),
            )
        )

    return alerts


def format_daily_swing_brief(summary: SwingLevelSummary, alerts: list[SwingAlert]) -> str:
    """Formats a concise multi-day swing summary suitable for Telegram, Discord, or terminal."""
    flip_str = f"{summary.gamma_flip_broker:,.2f} ({summary.gamma_flip_proxy})" if summary.gamma_flip_broker else "N/A"
    lines = [
        f"📊 *{summary.target_symbol} Swing Options Brief* ({summary.snapshot_date})",
        f"• Broker Spot Ref: `{summary.broker_spot_est:,.2f}` ({summary.proxy_symbol}: `{summary.proxy_spot:,.2f}` | Ratio: `{summary.conversion_ratio:.4f}`)",
        f"• Regime: *{summary.regime}* (Net GEX: `${summary.total_net_gex_m:,.2f}M`)",
        f"• Gamma Flip: `{flip_str}`",
        f"• Call Wall: `{summary.call_wall_broker:,.2f}` ({summary.proxy_symbol} `{summary.call_wall_proxy}`)",
        f"• Put Wall: `{summary.put_wall_broker:,.2f}` ({summary.proxy_symbol} `{summary.put_wall_proxy}`)",
        f"• Top GEX Magnet: `{summary.top_gex_magnet_broker:,.2f}` | P/C OI: `{summary.put_call_oi_ratio:.2f}`",
    ]
    if alerts:
        lines.append("\n🚨 *Triggered Swing Alerts:*")
        for a in alerts:
            lines.append(f"- [{a.severity}] {a.message}")
    else:
        lines.append("\n✅ No immediate threshold breaches; monitor swing levels.")
    return "\n".join(lines)


def send_telegram_alert(text: str, bot_token: str | None = None, chat_id: str | None = None) -> bool:
    token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
    cid = chat_id or os.getenv("TELEGRAM_CHAT_ID")
    if not token or not cid:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "Markdown"}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status == 200


def send_discord_alert(text: str, webhook_url: str | None = None) -> bool:
    url = webhook_url or os.getenv("DISCORD_WEBHOOK_URL")
    if not url:
        return False

    payload = json.dumps({"content": text.replace("*", "**")}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.status in (200, 204)


def log_alerts(alerts: list[SwingAlert], log_path: Path = ALERT_LOG_PATH) -> None:
    if not alerts:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        for alert in alerts:
            f.write(json.dumps(alert.__dict__) + "\n")
