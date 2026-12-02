from __future__ import annotations

import pandas as pd
import pytest

import enrich.proxy_mapper as proxy_mod


def _sample_history() -> pd.DataFrame:
    return pd.DataFrame(
        {"Close": [2000.0]},
        index=pd.DatetimeIndex(["2026-12-02T16:00:00Z"]),
    )


def test_intraday_history_retries_transient_provider_error(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[str, dict]] = []
    delays: list[float] = []
    expected = _sample_history()

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            calls.append((self.symbol, kwargs))
            if len(calls) == 1:
                raise OSError("temporary SSL connection reset")
            return expected

    monkeypatch.setattr(proxy_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(proxy_mod.time, "sleep", delays.append)

    actual = proxy_mod._fetch_intraday_history_with_retry("GCG27.CMX")

    assert actual.equals(expected)
    assert len(calls) == 2
    assert [symbol for symbol, _ in calls] == ["GCG27.CMX", "GCG27.CMX"]
    assert all(call[1]["interval"] == "5m" for call in calls)
    assert delays == [1.0]


def test_intraday_history_retries_empty_response_then_succeeds(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    delays: list[float] = []
    expected = _sample_history()

    class FakeTicker:
        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            if len(calls) == 1:
                return pd.DataFrame()
            return expected

    monkeypatch.setattr(proxy_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(proxy_mod.time, "sleep", delays.append)

    actual = proxy_mod._fetch_intraday_history_with_retry("GCG27.CMX")

    assert actual.equals(expected)
    assert calls == ["GCG27.CMX", "GCG27.CMX"]
    assert delays == [1.0]


def test_intraday_history_stops_after_three_empty_responses(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    delays: list[float] = []

    class EmptyTicker:
        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr(proxy_mod.yf, "Ticker", EmptyTicker)
    monkeypatch.setattr(proxy_mod.time, "sleep", delays.append)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        proxy_mod._fetch_intraday_history_with_retry("GCG27.CMX")

    assert calls == ["GCG27.CMX", "GCG27.CMX", "GCG27.CMX"]
    assert delays == [1.0, 2.0]


def test_intraday_history_stops_after_three_provider_exceptions(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    delays: list[float] = []

    class FailingTicker:
        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            raise ConnectionError("provider unavailable")

    monkeypatch.setattr(proxy_mod.yf, "Ticker", FailingTicker)
    monkeypatch.setattr(proxy_mod.time, "sleep", delays.append)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        proxy_mod._fetch_intraday_history_with_retry("GCG27.CMX")

    assert calls == ["GCG27.CMX", "GCG27.CMX", "GCG27.CMX"]
    assert delays == [1.0, 2.0]
