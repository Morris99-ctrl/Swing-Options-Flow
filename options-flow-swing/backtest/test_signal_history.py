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
