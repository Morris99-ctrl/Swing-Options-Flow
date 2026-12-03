# 

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import urllib.request
import math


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

def _safe_float(val: object, default: float | None = None) -> float | None:
    """Safely coerces scalar values to finite floats, rejecting containers or NaNs."""
    if val is None or isinstance(val, (dict, list, tuple, set)):
        return default
    if hasattr(val, "__dataframe__") or hasattr(val, "to_frame"):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def evaluate_swing_alerts(
    summary: SwingLevelSummary,
    wall_proximity_pct: float = 0.75,
    flip_proximity_pct: float = 0.35,
    high_pcr_threshold: float = 1.80,
) -> list[SwingAlert]:
    """
    Evaluates multi-day swing conditions for XAUUSD or NAS100 without triggering on noisy intraday ticks.
    Coerces numeric fields defensively so malformed summary attributes or thresholds never raise TypeError.
    """
    now_utc = datetime.now(timezone.utc).isoformat()
    alerts: list[SwingAlert] = []

    spot = _safe_float(getattr(summary, "broker_spot_est", None), 0.0) or 0.0
    reference_symbol = getattr(summary, "reference_symbol", None) or summary.target_symbol
    reference_kind = "futures-equivalent reference" if summary.target_symbol == "XAUUSD" else "spot"
    if spot <= 0.0:
        return alerts

    wall_prox = _safe_float(wall_proximity_pct, 0.75) or 0.75
    flip_prox = _safe_float(flip_proximity_pct, 0.35) or 0.35
    pcr_thresh = _safe_float(high_pcr_threshold, 1.80) or 1.80

    # 1. Gamma Flip Proximity / Regime Inflection
    gamma_flip = _safe_float(getattr(summary, "gamma_flip_broker", None))
    if gamma_flip is not None and gamma_flip > 0.0:
        flip_dist_pct = abs(spot - gamma_flip) / spot * 100.0
        if flip_dist_pct <= flip_prox:
            alerts.append(
                SwingAlert(
                    timestamp_utc=now_utc,
                    target_symbol=summary.target_symbol,
                    severity="ACTIONABLE",
                    trigger_type="GAMMA_FLIP_PROXIMITY",
                    message=(
                        f"{reference_symbol} {reference_kind} ({spot:,.2f}) is within {flip_dist_pct:.2f}% of "
                        f"Gamma Flip ({gamma_flip:,.2f}). Current regime: {summary.regime}."
                    ),
                )
            )

    # 2. Put Wall Support Zone (Long bounce watch — backed by backtest asymmetry)
    put_wall = _safe_float(getattr(summary, "put_wall_broker", None))
    if put_wall is not None and put_wall > 0.0:
        put_dist_pct = abs(spot - put_wall) / spot * 100.0
        if put_dist_pct <= wall_prox:
            alerts.append(
                SwingAlert(
                    timestamp_utc=now_utc,
                    target_symbol=summary.target_symbol,
                    severity="ACTIONABLE",
                    trigger_type="PUT_WALL_ZONE",
                    message=(
                        f"{reference_symbol} {reference_kind} ({spot:,.2f}) is inside the Put Wall support zone "
                        f"({put_wall:,.2f} / {summary.proxy_symbol} {summary.put_wall_proxy}). "
                        f"Watch for multi-day bullish reversal confirmation."
                    ),
                )
            )

    # 3. Call Wall Resistance Zone (Caution on chasing longs; do NOT fade blindly in negative GEX)
    call_wall = _safe_float(getattr(summary, "call_wall_broker", None))
    if call_wall is not None and call_wall > 0.0:
        call_dist_pct = abs(spot - call_wall) / spot * 100.0
        if call_dist_pct <= wall_prox:
            alerts.append(
                SwingAlert(
                    timestamp_utc=now_utc,
                    target_symbol=summary.target_symbol,
                    severity="WATCH",
                    trigger_type="CALL_WALL_ZONE",
                    message=(
                        f"{reference_symbol} {reference_kind} ({spot:,.2f}) is testing the Call Wall "
                        f"({call_wall:,.2f} / {summary.proxy_symbol} {summary.call_wall_proxy}). "
                        f"In {summary.regime}, monitor for breakout vs. profit-taking."
                    ),
                )
            )

    # 4. Extreme Put/Call Open Interest Skew (Hedging climax / contrarian bottom watch)
    pcr = _safe_float(getattr(summary, "put_call_oi_ratio", None))
    if pcr is not None and pcr >= pcr_thresh:
        alerts.append(
            SwingAlert(
                timestamp_utc=now_utc,
                target_symbol=summary.target_symbol,
                severity="INFO",
                trigger_type="EXTREME_PUT_CALL_RATIO",
                message=(
                    f"{'Gold options proxy (GLD)' if summary.target_symbol == 'XAUUSD' else summary.target_symbol} Put/Call OI ratio is elevated at {pcr:.2f}x "
                    f"(threshold {pcr_thresh:.2f}x). Heavy downside hedging detected."
                ),
            )
        )

    return alerts


def format_daily_swing_brief(summary: SwingLevelSummary, alerts: list[SwingAlert]) -> str:
    """Formats a concise multi-day swing summary with explicit reference-price units."""
    flip_str = f"{summary.gamma_flip_broker:,.2f} ({summary.gamma_flip_proxy})" if summary.gamma_flip_broker else "N/A"
    reference_symbol = getattr(summary, "reference_symbol", None) or summary.target_symbol
    is_gc_native = summary.target_symbol == "XAUUSD"
    if is_gc_native:
        title = f"Gold Options Proxy · {reference_symbol} Equivalent"
        reference_line = (
            f"• GC futures-equivalent ref: `{summary.broker_spot_est:,.2f}` "
            f"({summary.proxy_symbol}: `{summary.proxy_spot:,.2f}` | GC/GLD ratio: `{summary.conversion_ratio:.6f}`)"
        )
        source_line = (
            f"• Source bars UTC: GC `{summary.reference_asof_utc}` "
            f"({summary.reference_age_minutes:.1f}m old) | GLD `{summary.proxy_asof_utc}` "
            f"({summary.proxy_age_minutes:.1f}m old)"
        ) if summary.reference_asof_utc and summary.proxy_asof_utc else "• Source bars: timestamp metadata unavailable"
        mapping_warning = (
            "• Mapping note: levels are derived from GLD options and scaled into GC futures-equivalent "
            "price space. They are NOT COMEX GC options GEX and not XAUUSD spot levels. "
            "Manually subtract your contemporaneous GC−XAUUSD difference to compare with your broker."
        )
    else:
        title = f"{summary.target_symbol} Swing Options Brief"
        reference_line = (
            f"• Spot Ref: `{summary.broker_spot_est:,.2f}` "
            f"({summary.proxy_symbol}: `{summary.proxy_spot:,.2f}` | Ratio: `{summary.conversion_ratio:.4f}`)"
        )
        source_line = ""
        mapping_warning = ""
    lines = [
        f"📊 *{title}* ({summary.snapshot_date})",
        reference_line,
        *([source_line, mapping_warning] if is_gc_native else []),
        f"• Regime: *{summary.regime}* ({'GLD proxy Net GEX' if is_gc_native else 'Net GEX'}: `${summary.total_net_gex_m:,.2f}M`)",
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
        lines.append(
            f"\n✅ No immediate threshold breaches for {summary.target_symbol} in this snapshot; "
            "monitor swing levels."
        )
    return "\n".join(lines)

def send_telegram_alert(text: str, bot_token: str | None = None, chat_id: str | None = None) -> bool:
    token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
    cid = chat_id or os.getenv("TELEGRAM_CHAT_ID")
    if not token or not cid:
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = json.dumps({"chat_id": cid, "text": text, "parse_mode": "Markdown"}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status == 200
    except Exception:
        return False


def send_discord_alert(text: str, webhook_url: str | None = None) -> bool:
    url = webhook_url or os.getenv("DISCORD_WEBHOOK_URL")
    if not url:
        return False

    payload = json.dumps({"content": text.replace("*", "**")}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status in (200, 204)
    except Exception:
        return False


def _alert_history_key(record: dict, *, context: str) -> tuple[str, str, str]:
    """Return (target_symbol, UTC event date, trigger_type) or reject an unsafe record."""
    target_symbol = record.get("target_symbol")
    trigger_type = record.get("trigger_type")
    timestamp_value = record.get("timestamp_utc")

    if not isinstance(target_symbol, str) or not target_symbol.strip():
        raise ValueError(f"{context} requires a non-empty target_symbol.")
    if not isinstance(trigger_type, str) or not trigger_type.strip():
        raise ValueError(f"{context} requires a non-empty trigger_type.")
    if not isinstance(timestamp_value, str) or not timestamp_value.strip():
        raise ValueError(f"{context} requires a timestamp_utc string.")

    try:
        timestamp = datetime.fromisoformat(timestamp_value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{context} has an invalid timestamp_utc: {timestamp_value!r}.") from exc

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError(f"{context} timestamp_utc must include a timezone offset.")

    event_date_utc = timestamp.astimezone(timezone.utc).date().isoformat()
    recorded_date = record.get("event_date_utc")
    if recorded_date is not None and recorded_date != event_date_utc:
        raise ValueError(
            f"{context} event_date_utc does not match the UTC date derived from timestamp_utc."
        )

    return target_symbol, event_date_utc, trigger_type


def log_alerts(alerts: list[SwingAlert], log_path: Path = ALERT_LOG_PATH) -> None:
    """
    Atomically upsert one alert per instrument, UTC date, and trigger type.

    Repeated firings of the same trigger on the same UTC date replace that
    day's record. Other trigger types, instruments, and dates remain separate.
    Existing malformed or unkeyed history fails closed without changing the
    original file.
    """
    if not alerts:
        return

    logged_at_utc = datetime.now(timezone.utc).isoformat()
    new_records: list[dict] = []
    for alert in alerts:
        if not isinstance(getattr(alert, "__dict__", None), dict):
            raise ValueError("Alert history entries must be SwingAlert-like objects.")
        record = dict(alert.__dict__)
        key = _alert_history_key(record, context="New alert")
        record["event_date_utc"] = key[1]
        record["logged_at_utc"] = logged_at_utc
        # Validate JSON compatibility before reading or replacing the existing history.
        try:
            json.dumps(record, ensure_ascii=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("New alert contains values that cannot be serialized to JSON.") from exc
        new_records.append(record)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    retained_records: list[dict] = []
    key_positions: dict[tuple[str, str, str], int] = {}

    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                context = f"Existing alert history line {line_number}"
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{context} contains malformed JSON; the original alert history was left unchanged."
                    ) from exc

                if not isinstance(existing, dict):
                    raise ValueError(
                        f"{context} is not a JSON object; the original alert history was left unchanged."
                    )

                key = _alert_history_key(existing, context=context)
                if key in key_positions:
                    # Preserve the original position but retain the latest existing event.
                    retained_records[key_positions[key]] = existing
                else:
                    key_positions[key] = len(retained_records)
                    retained_records.append(existing)

    # Apply new events after reading legacy records; the latest firing wins.
    for record in new_records:
        key = _alert_history_key(record, context="New alert")
        if key in key_positions:
            retained_records[key_positions[key]] = record
        else:
            key_positions[key] = len(retained_records)
            retained_records.append(record)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{log_path.name}.",
            suffix=".tmp",
            dir=log_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for record in retained_records:
                temporary_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, log_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass
