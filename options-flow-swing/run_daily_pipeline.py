
# EOD Swing Options Flow Pipeline

from dataclasses import asdict
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backtest.paper_journal import evaluate_open_trades_against_proxy, log_daily_signal_snapshot
from backtest.swing_backtest import evaluate_historical_wall_reactions, run_swing_regime_backtest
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


def run_eod_pipeline(dispatch_webhooks: bool = False) -> None:
    run_start_utc = datetime.now(timezone.utc).isoformat()
    log.info("Starting EOD Swing Options Flow Pipeline (%s)", run_start_utc)

    # 1. Ingest raw option chains & refresh DuckDB view
    saved = ingest_all_swing_chains()
    if not saved:
        log.warning("No new option chain snapshots saved during this run.")

    # 2. Enrich contracts & compute strike-level GEX profiles
    profiles = run_enrichment_for_latest_snapshot()
    if not profiles:
        log.error("Enrichment produced zero profiles; aborting level calculation.")
        return

    # 3. Compute swing levels, log daily signal snapshot, evaluate alerts & backtest context
    for sym, gex_df in profiles.items():
        try:
            summary = compute_swing_levels(gex_df, sym)
            log_daily_signal_snapshot(summary)

            alerts = evaluate_swing_alerts(summary)
            if alerts:
                log_alerts(alerts)

            brief = format_daily_swing_brief(summary, alerts)
            log.info("\n%s", brief)

            if dispatch_webhooks:
                if send_telegram_alert(brief):
                    log.info("[%s] Telegram swing brief sent.", sym)
                if send_discord_alert(brief):
                    log.info("[%s] Discord swing brief sent.", sym)

            reg_stats = run_swing_regime_backtest(sym, horizon_days=5)
            if reg_stats:
                log.info("[%s] 5D Regime Backtest: %s", sym, asdict(reg_stats))

            put_stats = evaluate_historical_wall_reactions(
                target_symbol=sym,
                wall_strike_proxy=summary.put_wall_proxy,
                wall_type="PUT_WALL",
                zone_band_pct=1.5,
                horizon_days=5,
            )
            if put_stats:
                log.info("[%s] Put Wall Bounce Stats: %s", sym, asdict(put_stats))

        except Exception as exc:
            log.exception("[%s] Failed processing swing levels: %s", sym, exc)

    # 4. Check mark-to-market status of any open paper trades
    mtm_df = evaluate_open_trades_against_proxy()
    if not mtm_df.empty:
        open_trades = mtm_df[mtm_df["status"] == "OPEN"]
        if not open_trades.empty:
            log.info("Open Paper Trades MTM:\n%s", open_trades[["trade_id", "direction", "est_mtm_r"]].to_string(index=False))

    log.info("EOD Swing Pipeline completed.")


if __name__ == "__main__":
    notify = "--notify" in sys.argv
    run_eod_pipeline(dispatch_webhooks=notify)


