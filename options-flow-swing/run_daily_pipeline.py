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

from backtest.paper_journal import evaluate_open_trades_against_proxy, log_daily_signal_snapshot
from backtest.swing_backtest import evaluate_historical_wall_reactions, run_swing_regime_backtest
from config.settings import (
    MANUAL_GC_XAU_BASIS,
    MANUAL_GC_XAU_BASIS_ASOF_UTC,
    SWING_INSTRUMENTS,
)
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


def run_eod_pipeline(dispatch_webhooks: bool = False) -> bool:
    """Run the pipeline and return False whenever fresh, complete data is not available."""
    run_start_utc = datetime.now(timezone.utc).isoformat()
    log.info("Starting EOD Swing Options Flow Pipeline (%s)", run_start_utc)

    # Do not enrich yesterday's cache after today's provider fetch failed.
    try:
        saved = ingest_all_swing_chains()
    except Exception:
        log.exception("Market-data ingestion failed; no signals will be calculated or dispatched.")
        return False

    expected_symbols = set(SWING_INSTRUMENTS)
    if set(saved) != expected_symbols:
        missing = sorted(expected_symbols - set(saved))
        log.error(
            "Incomplete ingestion (received=%s, missing=%s); refusing to generate signals.",
            sorted(saved),
            missing,
        )
        return False

    try:
        profiles = run_enrichment_for_latest_snapshot()
    except Exception:
        log.exception("Enrichment failed; refusing to generate or dispatch signals.")
        return False

    if set(profiles) != expected_symbols or any(
        profile is None or profile.empty for profile in profiles.values()
    ):
        log.error(
            "Enrichment did not produce fresh, non-empty profiles for every configured instrument; "
            "refusing to generate or dispatch signals."
        )
        return False

    # Calculate every instrument summary before writing or dispatching any alerts.
    summaries = {}
    for symbol in sorted(expected_symbols):
        try:
            summaries[symbol] = compute_swing_levels(
                profiles[symbol],
                symbol,
                fallback_gold_basis=MANUAL_GC_XAU_BASIS,
                fallback_gold_basis_asof_utc=MANUAL_GC_XAU_BASIS_ASOF_UTC,
            )
        except Exception:
            log.exception("[%s] Level calculation failed; refusing the entire alert batch.", symbol)
            return False

    processing_failed = False
    for symbol, summary in summaries.items():
        try:
            log.info(
                "[%s] Calibration audit: method=%s broker_spot=%.2f proxy_spot=%.2f "
                "ratio=%.6f futures_symbol=%s futures_price=%s futures_asof_utc=%s "
                "futures_age_minutes=%s manual_gc_xau_basis=%s manual_basis_asof_utc=%s "
                "manual_basis_age_minutes=%s calibrated_at_utc=%s",
                symbol,
                summary.calibration_method,
                summary.broker_spot_est,
                summary.proxy_spot,
                summary.conversion_ratio,
                summary.futures_symbol,
                summary.futures_price,
                summary.futures_asof_utc,
                summary.futures_age_minutes,
                summary.manual_gc_xau_basis,
                summary.manual_basis_asof_utc,
                summary.manual_basis_age_minutes,
                summary.calibrated_at_utc,
            )
            log_daily_signal_snapshot(summary)

            alerts = evaluate_swing_alerts(summary)
            if alerts:
                log_alerts(alerts)

            brief = format_daily_swing_brief(summary, alerts)
            log.info("\n%s", brief)

            if dispatch_webhooks:
                if send_telegram_alert(brief):
                    log.info("[%s] Telegram swing brief sent.", symbol)
                else:
                    log.warning("[%s] Telegram swing brief was not confirmed as delivered.", symbol)
                if send_discord_alert(brief):
                    log.info("[%s] Discord swing brief sent.", symbol)
                else:
                    log.warning("[%s] Discord swing brief was not confirmed as delivered.", symbol)

            reg_stats = run_swing_regime_backtest(symbol, horizon_days=5)
            if reg_stats:
                log.info("[%s] 5D Regime Research: %s", symbol, asdict(reg_stats))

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
            processing_failed = True
            log.exception("[%s] Failed processing swing levels.", symbol)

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

    if processing_failed:
        log.error("Pipeline completed with symbol processing failures.")
        return False

    log.info("EOD Swing Pipeline completed successfully with fresh, complete input snapshots.")
    return True


if __name__ == "__main__":
    notify = "--notify" in sys.argv
    try:
        success = run_eod_pipeline(dispatch_webhooks=notify)
    except Exception:
        log.exception("Unhandled EOD pipeline failure.")
        success = False
    raise SystemExit(0 if success else 1)
