from __future__ import annotations

from datetime import datetime, timezone
import logging

import pandas as pd
import pytest

import run_daily_pipeline as pipeline
from signals.alerts import SwingAlert, format_daily_swing_brief
from signals.swing_levels import SwingLevelSummary


def _summary(symbol: str) -> SwingLevelSummary:
    proxy = "QQQ" if symbol == "NAS100" else "GLD"
    reference = symbol if symbol == "NAS100" else "GCG27.CMX"
    return SwingLevelSummary(
        target_symbol=symbol,
        proxy_symbol=proxy,
        snapshot_date="2026-12-02",
        proxy_spot=100.0,
        broker_spot_est=2000.0,
        conversion_ratio=20.0,
        total_net_gex_m=12.0,
        regime="POSITIVE_GAMMA",
        put_call_oi_ratio=1.1,
        call_wall_proxy=105.0,
        call_wall_broker=2100.0,
        put_wall_proxy=95.0,
        put_wall_broker=1900.0,
        gamma_flip_proxy=100.0,
        gamma_flip_broker=2000.0,
        top_gex_magnet_proxy=105.0,
        top_gex_magnet_broker=2100.0,
        reference_symbol=reference,
    )


def _install_core_stubs(monkeypatch: pytest.MonkeyPatch):
    summaries = {symbol: _summary(symbol) for symbol in ("NAS100", "XAUUSD")}
    persisted_batches = []
    alert_batches = []
    webhook_calls = []

    monkeypatch.setattr(pipeline, "SWING_INSTRUMENTS", {"NAS100": object(), "XAUUSD": object()})
    monkeypatch.setattr(
        pipeline,
        "ingest_all_swing_chains",
        lambda: {"NAS100": pd.DataFrame({"ok": [1]}), "XAUUSD": pd.DataFrame({"ok": [1]})},
    )
    monkeypatch.setattr(
        pipeline,
        "run_enrichment_for_latest_snapshot",
        lambda: {"NAS100": pd.DataFrame({"ok": [1]}), "XAUUSD": pd.DataFrame({"ok": [1]})},
    )
    monkeypatch.setattr(pipeline, "compute_swing_levels", lambda profile, symbol: summaries[symbol])
    monkeypatch.setattr(
        pipeline,
        "evaluate_swing_alerts",
        lambda summary: [
            SwingAlert(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                target_symbol=summary.target_symbol,
                severity="WATCH",
                trigger_type="TEST",
                message=f"alert for {summary.target_symbol}",
            )
        ],
    )
    monkeypatch.setattr(
        pipeline,
        "format_daily_swing_brief",
        lambda summary, alerts: f"brief for {summary.target_symbol}",
    )
    monkeypatch.setattr(
        pipeline,
        "log_daily_signal_snapshots",
        lambda batch: persisted_batches.append(list(batch)),
    )
    monkeypatch.setattr(pipeline, "log_alerts", lambda batch: alert_batches.append(list(batch)))
    monkeypatch.setattr(pipeline, "send_telegram_alert", lambda brief: webhook_calls.append(("telegram", brief)) or True)
    monkeypatch.setattr(pipeline, "send_discord_alert", lambda brief: webhook_calls.append(("discord", brief)) or True)
    monkeypatch.setattr(pipeline, "evaluate_open_trades_against_proxy", lambda: pd.DataFrame())
    return summaries, persisted_batches, alert_batches, webhook_calls


def test_pipeline_prepares_all_symbols_before_any_history_or_webhook_side_effect(
    monkeypatch: pytest.MonkeyPatch,
):
    _, persisted_batches, alert_batches, webhook_calls = _install_core_stubs(monkeypatch)

    def fail_gold_brief(summary, alerts):
        if summary.target_symbol == "XAUUSD":
            raise RuntimeError("simulated Gold brief formatting failure")
        return "NAS100 brief"

    monkeypatch.setattr(pipeline, "format_daily_swing_brief", fail_gold_brief)

    assert pipeline.run_eod_pipeline(dispatch_webhooks=True) is False
    assert persisted_batches == []
    assert alert_batches == []
    assert webhook_calls == []


def test_stale_gold_data_logs_pipeline_blocked_summary_and_prevents_partial_batch(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    _, persisted_batches, alert_batches, webhook_calls = _install_core_stubs(monkeypatch)

    stale_reason = (
        "Aligned GCG27.CMX/GLD bars are stale "
        "(GC age 46.2m; GLD age 51.2m). Maximum allowed is 20.0m."
    )

    def fail_gold_level_calculation(profile, symbol: str):
        if symbol == "XAUUSD":
            raise RuntimeError(stale_reason)
        return _summary(symbol)

    monkeypatch.setattr(pipeline, "compute_swing_levels", fail_gold_level_calculation)
    caplog.set_level(logging.INFO, logger="swing_pipeline")

    assert pipeline.run_eod_pipeline(dispatch_webhooks=True) is False
    assert (
        "PIPELINE BLOCKED | stage=level_calculation | instrument=XAUUSD | "
        f"reason=RuntimeError: {stale_reason}"
    ) in caplog.text
    assert "Level calculation failed; refusing the entire alert batch" in caplog.text
    assert persisted_batches == []
    assert alert_batches == []
    assert webhook_calls == []


def test_pipeline_optional_research_failure_does_not_invalidate_dispatched_signals(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    summaries, persisted_batches, alert_batches, webhook_calls = _install_core_stubs(monkeypatch)

    def fail_research(*args, **kwargs):
        raise RuntimeError("simulated optional research failure")

    monkeypatch.setattr(pipeline, "run_swing_regime_backtest", fail_research)
    monkeypatch.setattr(pipeline, "evaluate_historical_wall_reactions", fail_research)

    assert pipeline.run_eod_pipeline(dispatch_webhooks=True) is True
    assert len(persisted_batches) == 1
    assert {item.target_symbol for item in persisted_batches[0]} == {"NAS100", "XAUUSD"}
    assert len(alert_batches) == 1
    assert {item.target_symbol for item in alert_batches[0]} == {"NAS100", "XAUUSD"}
    assert len(webhook_calls) == 4
    assert "live signal batch remains valid" in caplog.text


def test_pipeline_calibration_audit_logs_ndx_qqq_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    summaries, _, _, _ = _install_core_stubs(monkeypatch)
    nas100 = summaries["NAS100"]
    nas100.reference_source_symbol = "^NDX"
    nas100.reference_interval = "1h"
    nas100.proxy_interval = "5m"
    nas100.reference_asof_utc = "2026-12-03T16:52:00+00:00"
    nas100.proxy_asof_utc = "2026-12-03T16:55:00+00:00"
    nas100.reference_age_minutes = 8.0
    nas100.proxy_age_minutes = 5.0
    nas100.source_pair_skew_minutes = 3.0

    monkeypatch.setattr(pipeline, "run_swing_regime_backtest", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "evaluate_historical_wall_reactions", lambda *args, **kwargs: None)
    caplog.set_level(logging.INFO, logger="swing_pipeline")

    assert pipeline.run_eod_pipeline(dispatch_webhooks=False) is True

    assert "reference_source_symbol=^NDX" in caplog.text
    assert "reference_interval=1h" in caplog.text
    assert "proxy_interval=5m" in caplog.text
    assert "reference_asof_utc=2026-12-03T16:52:00+00:00" in caplog.text
    assert "reference_age_minutes=8.0" in caplog.text
    assert "proxy_asof_utc=2026-12-03T16:55:00+00:00" in caplog.text
    assert "proxy_age_minutes=5.0" in caplog.text
    assert "source_pair_skew_minutes=3.0" in caplog.text


def test_pipeline_history_persistence_failure_blocks_webhook_dispatch(
    monkeypatch: pytest.MonkeyPatch,
):
    _, persisted_batches, _, webhook_calls = _install_core_stubs(monkeypatch)

    def fail_alert_history(alerts):
        raise OSError("simulated alert history failure")

    monkeypatch.setattr(pipeline, "log_alerts", fail_alert_history)

    assert pipeline.run_eod_pipeline(dispatch_webhooks=True) is False
    assert len(persisted_batches) == 1
    assert webhook_calls == []



@pytest.mark.parametrize("symbol", ["NAS100", "XAUUSD"])
def test_no_alert_brief_names_the_instrument(symbol: str):
    brief = format_daily_swing_brief(_summary(symbol), [])

    assert f"No immediate threshold breaches for {symbol} in this snapshot" in brief


def test_pipeline_reconciles_mixed_alert_status_by_instrument(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    _install_core_stubs(monkeypatch)

    def mixed_alerts(summary: SwingLevelSummary):
        if summary.target_symbol == "XAUUSD":
            return []
        return [
            SwingAlert(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                target_symbol=summary.target_symbol,
                severity="ACTIONABLE",
                trigger_type="TEST_ACTIONABLE",
                message="simulated actionable NAS100 alert",
            )
        ]

    monkeypatch.setattr(pipeline, "evaluate_swing_alerts", mixed_alerts)
    monkeypatch.setattr(pipeline, "run_swing_regime_backtest", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "evaluate_historical_wall_reactions", lambda *args, **kwargs: None)

    caplog.set_level(logging.INFO, logger="swing_pipeline")
    assert pipeline.run_eod_pipeline() is True
    assert (
        "Alert batch status: triggered=[NAS100:1[ACTIONABLE=1]]; "
        "no_threshold_breaches=[XAUUSD]"
    ) in caplog.text


def test_alert_batch_status_reports_all_clear_only_when_no_symbol_triggers():
    prepared = {
        "NAS100": (_summary("NAS100"), [], "NAS100 brief"),
        "XAUUSD": (_summary("XAUUSD"), [], "Gold brief"),
    }

    assert pipeline._format_alert_batch_status(prepared) == (
        "Alert batch status: triggered=[none]; "
        "no_threshold_breaches=[NAS100,XAUUSD]"
    )
