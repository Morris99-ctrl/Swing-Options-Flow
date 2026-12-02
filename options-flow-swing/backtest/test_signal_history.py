from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pytest

import backtest.paper_journal as journal


@dataclass
class SignalSummaryStub:
    target_symbol: str
    snapshot_date: str
    revision: int


def _read_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_daily_signal_snapshot_rerun_replaces_same_instrument_and_date(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"

    journal.log_daily_signal_snapshot(
        SignalSummaryStub("XAUUSD", "2026-12-02", 1), path
    )
    journal.log_daily_signal_snapshot(
        SignalSummaryStub("XAUUSD", "2026-12-02", 2), path
    )

    records = _read_records(path)
    assert len(records) == 1
    assert records[0]["target_symbol"] == "XAUUSD"
    assert records[0]["snapshot_date"] == "2026-12-02"
    assert records[0]["revision"] == 2
    assert records[0]["logged_at_utc"]


def test_daily_signal_snapshot_preserves_other_instruments_and_dates(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"

    journal.log_daily_signal_snapshot(
        SignalSummaryStub("NAS100", "2026-12-02", 1), path
    )
    journal.log_daily_signal_snapshot(
        SignalSummaryStub("XAUUSD", "2026-12-02", 1), path
    )
    journal.log_daily_signal_snapshot(
        SignalSummaryStub("NAS100", "2026-12-03", 1), path
    )
    journal.log_daily_signal_snapshot(
        SignalSummaryStub("XAUUSD", "2026-12-02", 2), path
    )

    records = _read_records(path)
    keys = [(item["target_symbol"], item["snapshot_date"]) for item in records]

    assert keys == [
        ("NAS100", "2026-12-02"),
        ("XAUUSD", "2026-12-02"),
        ("NAS100", "2026-12-03"),
    ]
    assert records[1]["revision"] == 2


def test_daily_signal_snapshot_collapses_existing_duplicate_keys(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"
    prior_records = [
        {"target_symbol": "XAUUSD", "snapshot_date": "2026-12-02", "revision": 1},
        {"target_symbol": "NAS100", "snapshot_date": "2026-12-02", "revision": 7},
        {"target_symbol": "XAUUSD", "snapshot_date": "2026-12-02", "revision": 2},
    ]
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in prior_records),
        encoding="utf-8",
    )

    journal.log_daily_signal_snapshot(
        SignalSummaryStub("XAUUSD", "2026-12-02", 3), path
    )

    records = _read_records(path)
    assert len(records) == 2
    assert records[0]["target_symbol"] == "XAUUSD"
    assert records[0]["revision"] == 3
    assert records[1]["target_symbol"] == "NAS100"
    assert records[1]["revision"] == 7


def test_daily_signal_snapshot_malformed_json_fails_without_changing_history(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"
    original = (
        '{"target_symbol":"NAS100","snapshot_date":"2026-12-02","revision":1}\n'
        '{"broken":\n'
    )
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="malformed JSON"):
        journal.log_daily_signal_snapshot(
            SignalSummaryStub("XAUUSD", "2026-12-02", 2), path
        )

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_daily_signal_snapshot_unkeyed_json_fails_without_changing_history(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"
    original = json.dumps({"symbol": "NAS100", "revision": 1}) + "\n"
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="lacks a valid"):
        journal.log_daily_signal_snapshot(
            SignalSummaryStub("XAUUSD", "2026-12-02", 2), path
        )

    assert path.read_text(encoding="utf-8") == original


def test_daily_signal_snapshot_atomic_replace_failure_preserves_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    path = tmp_path / "daily_swing_signals.jsonl"
    original = json.dumps(
        {"target_symbol": "NAS100", "snapshot_date": "2026-12-02", "revision": 1}
    ) + "\n"
    path.write_text(original, encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(journal.os, "replace", fail_replace)

    with pytest.raises(OSError, match="simulated atomic replace failure"):
        journal.log_daily_signal_snapshot(
            SignalSummaryStub("XAUUSD", "2026-12-02", 2), path
        )

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


# Alert-history daily idempotency tests.
from signals.alerts import SwingAlert, log_alerts


def _alert(
    target_symbol: str,
    timestamp_utc: str,
    trigger_type: str,
    message: str,
    severity: str = "ACTIONABLE",
) -> SwingAlert:
    return SwingAlert(
        timestamp_utc=timestamp_utc,
        target_symbol=target_symbol,
        severity=severity,
        trigger_type=trigger_type,
        message=message,
    )


def test_alert_history_rerun_replaces_same_daily_trigger(tmp_path: Path):
    path = tmp_path / "alert_history.jsonl"

    log_alerts(
        [_alert("NAS100", "2026-12-02T10:00:00+00:00", "GAMMA_FLIP_PROXIMITY", "first")],
        path,
    )
    log_alerts(
        [_alert("NAS100", "2026-12-02T16:30:00+00:00", "GAMMA_FLIP_PROXIMITY", "updated")],
        path,
    )

    records = _read_records(path)
    assert len(records) == 1
    assert records[0]["target_symbol"] == "NAS100"
    assert records[0]["event_date_utc"] == "2026-12-02"
    assert records[0]["trigger_type"] == "GAMMA_FLIP_PROXIMITY"
    assert records[0]["message"] == "updated"
    assert records[0]["timestamp_utc"] == "2026-12-02T16:30:00+00:00"


def test_alert_history_preserves_other_triggers_symbols_and_utc_dates(tmp_path: Path):
    path = tmp_path / "alert_history.jsonl"

    log_alerts(
        [
            _alert("NAS100", "2026-12-02T10:00:00+00:00", "GAMMA_FLIP_PROXIMITY", "nas flip"),
            _alert("NAS100", "2026-12-02T10:01:00+00:00", "PUT_WALL_ZONE", "nas put"),
            _alert("XAUUSD", "2026-12-02T10:02:00+00:00", "GAMMA_FLIP_PROXIMITY", "gold flip"),
            _alert("NAS100", "2026-12-03T00:01:00+00:00", "GAMMA_FLIP_PROXIMITY", "next day"),
        ],
        path,
    )

    records = _read_records(path)
    keys = [
        (item["target_symbol"], item["event_date_utc"], item["trigger_type"])
        for item in records
    ]
    assert keys == [
        ("NAS100", "2026-12-02", "GAMMA_FLIP_PROXIMITY"),
        ("NAS100", "2026-12-02", "PUT_WALL_ZONE"),
        ("XAUUSD", "2026-12-02", "GAMMA_FLIP_PROXIMITY"),
        ("NAS100", "2026-12-03", "GAMMA_FLIP_PROXIMITY"),
    ]


def test_alert_history_uses_utc_date_when_timestamp_has_non_utc_offset(tmp_path: Path):
    path = tmp_path / "alert_history.jsonl"

    log_alerts(
        [_alert("NAS100", "2026-12-03T02:00:00+03:00", "PUT_WALL_ZONE", "nairobi date")],
        path,
    )

    record = _read_records(path)[0]
    assert record["event_date_utc"] == "2026-12-02"


def test_alert_history_collapses_existing_duplicates_for_same_daily_trigger(tmp_path: Path):
    path = tmp_path / "alert_history.jsonl"
    prior = [
        {
            "timestamp_utc": "2026-12-02T10:00:00+00:00",
            "target_symbol": "NAS100",
            "severity": "WATCH",
            "trigger_type": "PUT_WALL_ZONE",
            "message": "old 1",
        },
        {
            "timestamp_utc": "2026-12-02T10:05:00+00:00",
            "target_symbol": "NAS100",
            "severity": "WATCH",
            "trigger_type": "CALL_WALL_ZONE",
            "message": "other trigger",
        },
        {
            "timestamp_utc": "2026-12-02T11:00:00+00:00",
            "target_symbol": "NAS100",
            "severity": "ACTIONABLE",
            "trigger_type": "PUT_WALL_ZONE",
            "message": "old 2",
        },
    ]
    path.write_text("".join(json.dumps(item) + "\n" for item in prior), encoding="utf-8")

    log_alerts(
        [_alert("NAS100", "2026-12-02T12:00:00+00:00", "PUT_WALL_ZONE", "latest")],
        path,
    )

    records = _read_records(path)
    assert len(records) == 2
    assert records[0]["trigger_type"] == "PUT_WALL_ZONE"
    assert records[0]["message"] == "latest"
    assert records[1]["trigger_type"] == "CALL_WALL_ZONE"


def test_alert_history_malformed_json_fails_without_changing_original(tmp_path: Path):
    path = tmp_path / "alert_history.jsonl"
    original = (
        '{"timestamp_utc":"2026-12-02T10:00:00+00:00","target_symbol":"NAS100",'
        '"severity":"WATCH","trigger_type":"PUT_WALL_ZONE","message":"old"}\n'
        '{"broken":\n'
    )
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="malformed JSON"):
        log_alerts(
            [_alert("XAUUSD", "2026-12-02T12:00:00+00:00", "CALL_WALL_ZONE", "new")],
            path,
        )

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []


def test_alert_history_rejects_unkeyed_or_timezone_naive_records(tmp_path: Path):
    path = tmp_path / "alert_history.jsonl"

    with pytest.raises(ValueError, match="timezone offset"):
        log_alerts(
            [_alert("NAS100", "2026-12-02T10:00:00", "PUT_WALL_ZONE", "naive")],
            path,
        )
    assert not path.exists()

    path.write_text(
        json.dumps({"timestamp_utc":"2026-12-02T10:00:00+00:00","target_symbol":"NAS100"}) + "\n",
        encoding="utf-8",
    )
    original = path.read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="trigger_type"):
        log_alerts(
            [_alert("XAUUSD", "2026-12-02T12:00:00+00:00", "CALL_WALL_ZONE", "new")],
            path,
        )
    assert path.read_text(encoding="utf-8") == original


def test_alert_history_atomic_replace_failure_preserves_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    path = tmp_path / "alert_history.jsonl"
    original_record = _alert(
        "NAS100", "2026-12-02T10:00:00+00:00", "PUT_WALL_ZONE", "original"
    )
    log_alerts([original_record], path)
    original = path.read_text(encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated alert-history replace failure")

    monkeypatch.setattr("signals.alerts.os.replace", fail_replace)

    with pytest.raises(OSError, match="simulated alert-history replace failure"):
        log_alerts(
            [_alert("NAS100", "2026-12-02T11:00:00+00:00", "PUT_WALL_ZONE", "replacement")],
            path,
        )

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []



def test_daily_signal_snapshot_batch_upserts_all_instruments_atomically(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"
    journal.log_daily_signal_snapshots(
        [
            SignalSummaryStub("NAS100", "2026-12-02", 1),
            SignalSummaryStub("XAUUSD", "2026-12-01", 8),
        ],
        path,
    )

    journal.log_daily_signal_snapshots(
        [
            SignalSummaryStub("NAS100", "2026-12-02", 2),
            SignalSummaryStub("XAUUSD", "2026-12-02", 1),
        ],
        path,
    )

    records = _read_records(path)
    keys = [(item["target_symbol"], item["snapshot_date"]) for item in records]
    assert keys == [
        ("NAS100", "2026-12-02"),
        ("XAUUSD", "2026-12-01"),
        ("XAUUSD", "2026-12-02"),
    ]
    assert records[0]["revision"] == 2


def test_daily_signal_snapshot_batch_collapses_duplicate_input_keys(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"
    journal.log_daily_signal_snapshots(
        [
            SignalSummaryStub("NAS100", "2026-12-02", 1),
            SignalSummaryStub("NAS100", "2026-12-02", 2),
        ],
        path,
    )

    records = _read_records(path)
    assert len(records) == 1
    assert records[0]["revision"] == 2


def test_daily_signal_snapshot_batch_malformed_history_preserves_original(tmp_path: Path):
    path = tmp_path / "daily_swing_signals.jsonl"
    original = (
        '{"target_symbol":"NAS100","snapshot_date":"2026-12-02","revision":1}\\n'
        '{"broken":\\n'
    )
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="malformed JSON"):
        journal.log_daily_signal_snapshots(
            [
                SignalSummaryStub("NAS100", "2026-12-02", 2),
                SignalSummaryStub("XAUUSD", "2026-12-02", 1),
            ],
            path,
        )

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob(f".{path.name}.*.tmp")) == []
