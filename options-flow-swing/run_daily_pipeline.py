# EOD Swing Options Flow Pipeline

from dataclasses import asdict
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backtest.paper_journal import evaluate_open_trades_against_proxy, log_daily_signal_snapshots
from backtest.swing_backtest import evaluate_historical_wall_reactions, run_swing_regime_backtest
from config.settings import SWING_INSTRUMENTS
from enrich.greeks_and_gex import run_enrichment_for_latest_snapshot
from ingest.chain_fetcher import ingest_all_swing_chains
from signals.alerts import (
    evaluate_swing_alerts,
    format_daily_swing_brief,
    log_alerts,
    send_discord_alert,
    send_telegram_alert,
)
from signals.swing_levels import compute_swing_levels

LOG_FILE = ROOT_DIR / "data" / "processed" / "pipeline.log"
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

# logging.Formatter uses local time unless its converter is overridden.
# The trailing Z in the format is now truthful: every pipeline log timestamp is UTC.
logging.Formatter.converter = time.gmtime
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)sZ [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("swing_pipeline")


def _format_alert_batch_status(prepared: dict[str, tuple[object, list, str]]) -> str:
    """Summarize triggered alerts and explicitly name instruments with no triggers."""
    triggered: list[str] = []
    no_threshold_breaches: list[str] = []

    for symbol, (_, alerts, _) in prepared.items():
        if not alerts:
            no_threshold_breaches.append(symbol)
            continue

        severity_counts: dict[str, int] = {}
        for alert in alerts:
            severity = str(getattr(alert, "severity", "UNKNOWN")).upper()
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

        severity_summary = ",".join(
            f"{severity}={count}" for severity, count in sorted(severity_counts.items())
        )
        triggered.append(f"{symbol}:{len(alerts)}[{severity_summary}]")

    triggered_label = ";".join(triggered) if triggered else "none"
    no_threshold_label = ",".join(no_threshold_breaches) if no_threshold_breaches else "none"
    return (
        f"Alert batch status: triggered=[{triggered_label}]; "
        f"no_threshold_breaches=[{no_threshold_label}]"
    )


def _log_pipeline_blocked(
    stage: str,
    reason: str,
    instrument: str | None = None,
) -> None:
    """Emit a concise, searchable summary before the detailed failure traceback."""
    reason_summary = " ".join(str(reason).split())
    instrument_context = f" | instrument={instrument}" if instrument else ""
    log.error(
        "PIPELINE BLOCKED | stage=%s%s | reason=%s",
        stage,
        instrument_context,
        reason_summary,
    )


def run_eod_pipeline(dispatch_webhooks: bool = False) -> bool:
    """Run the EOD pipeline; only core data, preparation, or persistence failures invalidate signals."""
    run_start_utc = datetime.now(timezone.utc).isoformat()
    log.info("Starting EOD Swing Options Flow Pipeline (%s)", run_start_utc)

    # Do not enrich yesterday's cache after today's provider fetch failed.
    try:
        saved = ingest_all_swing_chains()
    except Exception as exc:
        _log_pipeline_blocked("ingestion", f"{type(exc).__name__}: {exc}")
        log.exception("Market-data ingestion failed; no signals will be calculated or dispatched.")
        return False

    expected_symbols = set(SWING_INSTRUMENTS)
    if set(saved) != expected_symbols:
        missing = sorted(expected_symbols - set(saved))
        _log_pipeline_blocked(
            "ingestion_validation",
            f"incomplete instrument set; received={sorted(saved)}, missing={missing}",
        )
        return False

    try:
        profiles = run_enrichment_for_latest_snapshot()
    except Exception as exc:
        _log_pipeline_blocked("enrichment", f"{type(exc).__name__}: {exc}")
        log.exception("Enrichment failed; refusing to generate or dispatch signals.")
        return False

    if set(profiles) != expected_symbols or any(
        profile is None or profile.empty for profile in profiles.values()
    ):
        missing_profiles = sorted(expected_symbols - set(profiles))
        empty_profiles = sorted(
            symbol for symbol, profile in profiles.items()
            if symbol in expected_symbols and (profile is None or profile.empty)
        )
        _log_pipeline_blocked(
            "enrichment_validation",
            f"profiles incomplete; missing={missing_profiles}, empty={empty_profiles}",
        )
        return False

    # Calculate every instrument summary before writing or dispatching any alerts.
    summaries = {}
    for symbol in sorted(expected_symbols):
        try:
            summaries[symbol] = compute_swing_levels(
                profiles[symbol],
                symbol,
            )
        except Exception as exc:
            _log_pipeline_blocked(
                "level_calculation",
                f"{type(exc).__name__}: {exc}",
                instrument=symbol,
            )
            log.exception("[%s] Level calculation failed; refusing the entire alert batch.", symbol)
            return False

    # Phase 1: prepare every brief and alert before creating any persistent or external side effects.
    prepared: dict[str, tuple[object, list, str]] = {}
    batch_alerts = []
    for symbol, summary in summaries.items():
        try:
            alerts = evaluate_swing_alerts(summary)
            brief = format_daily_swing_brief(summary, alerts)
            prepared[symbol] = (summary, alerts, brief)
            batch_alerts.extend(alerts)
        except Exception as exc:
            _log_pipeline_blocked(
                "signal_preparation",
                f"{type(exc).__name__}: {exc}",
                instrument=symbol,
            )
            log.exception(
                "[%s] Signal preparation failed; refusing to persist history or dispatch any part of the batch.",
                symbol,
            )
            return False

    # Phase 2: commit the complete signal and alert histories before dispatching webhooks.
    try:
        log_daily_signal_snapshots([item[0] for item in prepared.values()])
        log_alerts(batch_alerts)
    except Exception as exc:
        _log_pipeline_blocked("history_persistence", f"{type(exc).__name__}: {exc}")
        log.exception("Signal-history persistence failed; refusing webhook dispatch.")
        return False

    for symbol, (summary, alerts, brief) in prepared.items():
        log.info(
            "[%s] Calibration audit: method=%s reference_symbol=%s reference_source_symbol=%s "
            "reference_interval=%s reference_price=%.2f proxy_interval=%s proxy_spot=%.2f "
            "ratio=%.6f reference_asof_utc=%s reference_age_minutes=%s "
            "proxy_asof_utc=%s proxy_age_minutes=%s source_pair_skew_minutes=%s "
            "calibrated_at_utc=%s",
            symbol,
            summary.calibration_method,
            summary.reference_symbol,
            summary.reference_source_symbol,
            summary.reference_interval,
            summary.broker_spot_est,
            summary.proxy_interval,
            summary.proxy_spot,
            summary.conversion_ratio,
            summary.reference_asof_utc,
            summary.reference_age_minutes,
            summary.proxy_asof_utc,
            summary.proxy_age_minutes,
            summary.source_pair_skew_minutes,
            summary.calibrated_at_utc,
        )
        log.info("\n%s", brief)

    log.info(_format_alert_batch_status(prepared))

    # External delivery starts only after every instrument is prepared and both histories are committed.
    if dispatch_webhooks:
        for symbol, (_, _, brief) in prepared.items():
            if send_telegram_alert(brief):
                log.info("[%s] Telegram swing brief sent.", symbol)
            else:
                log.warning("[%s] Telegram swing brief was not confirmed as delivered.", symbol)
            if send_discord_alert(brief):
                log.info("[%s] Discord swing brief sent.", symbol)
            else:
                log.warning("[%s] Discord swing brief was not confirmed as delivered.", symbol)

    # Historical backtests are supplementary research. Their failure must not invalidate live signals.
    for symbol, (summary, _, _) in prepared.items():
        try:
            reg_stats = run_swing_regime_backtest(symbol, horizon_days=5)
            if reg_stats:
                log.info("[%s] 5D Regime Research: %s", symbol, asdict(reg_stats))
        except Exception:
            log.warning(
                "[%s] Optional 5D regime research failed; live signal batch remains valid.",
                symbol,
                exc_info=True,
            )

        try:
            put_stats = evaluate_historical_wall_reactions(
                target_symbol=symbol,
                wall_strike_proxy=summary.put_wall_proxy,
                wall_type="PUT_WALL",
                zone_band_pct=1.5,
                horizon_days=5,
            )
            if put_stats:
                log.info("[%s] Historical Put-Wall Research: %s", symbol, asdict(put_stats))
        except Exception:
            log.warning(
                "[%s] Optional historical Put-Wall research failed; live signal batch remains valid.",
                symbol,
                exc_info=True,
            )

    # Paper-journal MTM is informational and does not change the signal status.
    try:
        mtm_df = evaluate_open_trades_against_proxy()
        if not mtm_df.empty:
            open_trades = mtm_df[mtm_df["status"] == "OPEN"]
            if not open_trades.empty:
                log.info(
                    "Open Paper Trades Proxy MTM:\n%s",
                    open_trades[["trade_id", "direction", "est_mtm_r"]].to_string(index=False),
                )
    except Exception:
        log.exception("Paper-journal proxy MTM refresh failed.")

    log.info("EOD Swing Pipeline completed successfully with fresh, complete input snapshots.")
    return True


if __name__ == "__main__":
    notify = "--notify" in sys.argv
    try:
        success = run_eod_pipeline(dispatch_webhooks=notify)
    except Exception as exc:
        _log_pipeline_blocked("unhandled", f"{type(exc).__name__}: {exc}")
        log.exception("Unhandled EOD pipeline failure.")
        success = False
    raise SystemExit(0 if success else 1)
