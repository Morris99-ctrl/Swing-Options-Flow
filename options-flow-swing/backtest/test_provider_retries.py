from __future__ import annotations

import pandas as pd
import pytest

import enrich.proxy_mapper as proxy_mod
from provider_diagnostics import diagnose_provider_failure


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



def _sample_daily_history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": [99.0, 100.0],
            "High": [101.0, 102.0],
            "Low": [98.0, 99.0],
            "Close": [100.0, 101.0],
            "Volume": [1000, 1200],
        },
        index=pd.DatetimeIndex(["2026-12-01", "2026-12-02"]),
    )


def test_daily_history_retries_transient_provider_error(monkeypatch: pytest.MonkeyPatch):
    import backtest.swing_backtest as bt_mod

    calls: list[tuple[str, dict]] = []
    delays: list[float] = []
    expected = _sample_daily_history()

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            calls.append((self.symbol, kwargs))
            if len(calls) == 1:
                raise ConnectionError("temporary Yahoo DNS failure")
            return expected

    monkeypatch.setattr(bt_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(bt_mod.time, "sleep", delays.append)

    actual = bt_mod._fetch_proxy_daily_history("GLD", lookback_period="1y")

    assert not actual.empty
    assert list(actual["Close"]) == [100.0, 101.0]
    assert list(actual["date_str"]) == ["2026-12-01", "2026-12-02"]
    assert len(calls) == 2
    assert [symbol for symbol, _ in calls] == ["GLD", "GLD"]
    assert all(call[1]["period"] == "1y" for call in calls)
    assert all(call[1]["interval"] == "1d" for call in calls)
    assert all(call[1]["raise_errors"] is True for call in calls)
    assert delays == [1.0]


def test_daily_history_retries_empty_response_then_succeeds(monkeypatch: pytest.MonkeyPatch):
    import backtest.swing_backtest as bt_mod

    calls: list[str] = []
    delays: list[float] = []
    expected = _sample_daily_history()

    class FakeTicker:
        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            if len(calls) == 1:
                return pd.DataFrame()
            return expected

    monkeypatch.setattr(bt_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(bt_mod.time, "sleep", delays.append)

    actual = bt_mod._fetch_proxy_daily_history("GLD", lookback_period="1y")

    assert not actual.empty
    assert calls == ["GLD", "GLD"]
    assert delays == [1.0]


def test_daily_history_stops_after_three_empty_responses(monkeypatch: pytest.MonkeyPatch):
    import backtest.swing_backtest as bt_mod

    calls: list[str] = []
    delays: list[float] = []

    class EmptyTicker:
        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            return pd.DataFrame()

    monkeypatch.setattr(bt_mod.yf, "Ticker", EmptyTicker)
    monkeypatch.setattr(bt_mod.time, "sleep", delays.append)

    actual = bt_mod._fetch_proxy_daily_history("GLD", lookback_period="1y")

    assert actual.empty
    assert calls == ["GLD", "GLD", "GLD"]
    assert delays == [1.0, 2.0]



def _sample_proxy_daily_history(asof: str = "2026-12-02T19:55:00Z") -> pd.DataFrame:
    return pd.DataFrame(
        {"Close": [335.25]},
        index=pd.DatetimeIndex([asof]),
    )


def test_proxy_spot_retry_recovers_transient_provider_error(monkeypatch: pytest.MonkeyPatch):
    import ingest.chain_fetcher as chain_mod
    from datetime import datetime, timezone

    calls: list[tuple[str, dict]] = []
    instances = []
    delays: list[float] = []
    expected = _sample_proxy_daily_history()

    class FakeTicker:
        fast_info = {}

        def __init__(self, symbol: str):
            self.symbol = symbol
            instances.append(self)

        def history(self, **kwargs):
            calls.append((self.symbol, kwargs))
            if len(calls) == 1:
                raise ConnectionError("temporary Yahoo DNS failure")
            return expected

    monkeypatch.setattr(chain_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(chain_mod.time, "sleep", delays.append)

    now = datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc)
    price, source_time, ticker = chain_mod._get_proxy_spot_with_retry(
        "GLD",
        now_utc=now,
    )

    assert price == pytest.approx(335.25)
    assert source_time == pd.Timestamp("2026-12-02T19:55:00Z")
    assert ticker is instances[-1]
    assert len(instances) == 2
    assert [symbol for symbol, _ in calls] == ["GLD", "GLD"]
    assert all(kwargs["period"] == "5d" for _, kwargs in calls)
    assert all(kwargs["interval"] == "1d" for _, kwargs in calls)
    assert all(kwargs["raise_errors"] is True for _, kwargs in calls)
    assert delays == [1.0]


def test_proxy_spot_retry_recovers_empty_history_response(monkeypatch: pytest.MonkeyPatch):
    import ingest.chain_fetcher as chain_mod
    from datetime import datetime, timezone

    calls: list[str] = []
    delays: list[float] = []
    expected = _sample_proxy_daily_history()

    class FakeTicker:
        fast_info = {}

        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            if len(calls) == 1:
                return pd.DataFrame()
            return expected

    monkeypatch.setattr(chain_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(chain_mod.time, "sleep", delays.append)

    price, source_time, _ = chain_mod._get_proxy_spot_with_retry(
        "GLD",
        now_utc=datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc),
    )

    assert price == pytest.approx(335.25)
    assert source_time == pd.Timestamp("2026-12-02T19:55:00Z")
    assert calls == ["GLD", "GLD"]
    assert delays == [1.0]


def test_proxy_spot_retry_stops_after_three_provider_failures(monkeypatch: pytest.MonkeyPatch):
    import ingest.chain_fetcher as chain_mod
    from datetime import datetime, timezone

    calls: list[str] = []
    delays: list[float] = []

    class FailingTicker:
        fast_info = {}

        def __init__(self, symbol: str):
            calls.append(symbol)

        def history(self, **kwargs):
            raise ConnectionError("Yahoo DNS unavailable")

    monkeypatch.setattr(chain_mod.yf, "Ticker", FailingTicker)
    monkeypatch.setattr(chain_mod.time, "sleep", delays.append)

    with pytest.raises(RuntimeError, match="after 3 attempts"):
        chain_mod._get_proxy_spot_with_retry(
            "GLD",
            now_utc=datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc),
        )

    assert calls == ["GLD", "GLD", "GLD"]
    assert delays == [1.0, 2.0]



@pytest.mark.parametrize(
    ("error", "reason", "expected_category"),
    [
        (ConnectionError("temporary Yahoo connection reset"), None, "dns_network"),
        (OSError("getaddrinfo failed"), None, "dns_network"),
        (RuntimeError("Yahoo crumb request returned HTTP 403"), None, "authentication"),
        (RuntimeError("429 Too Many Requests"), None, "rate_limit"),
        (RuntimeError("Yahoo returned an empty daily history response"), None, "empty_response"),
        (RuntimeError("history response missing Close column"), None, "invalid_data"),
        (RuntimeError("price timestamp is stale"), None, "stale_data"),
        (RuntimeError("unexpected provider failure"), None, "provider_error"),
    ],
)
def test_provider_failure_diagnostics_classify_common_failures(
    error: Exception,
    reason: str | None,
    expected_category: str,
):
    diagnostic = diagnose_provider_failure(error, reason=reason)

    assert diagnostic.category == expected_category
    assert diagnostic.summary
    assert diagnostic.exception_type == type(error).__name__


def test_provider_failure_diagnostic_never_returns_raw_provider_message():
    secret = "PRIVATE_COOKIE_VALUE"
    error = RuntimeError(f"Yahoo authentication failed with cookie={secret}")

    diagnostic = diagnose_provider_failure(error)

    assert diagnostic.category == "authentication"
    assert secret not in diagnostic.summary
    assert secret not in repr(diagnostic)


def test_daily_history_retry_logs_category_without_raw_provider_message(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    import backtest.swing_backtest as bt_mod
    import logging

    calls = 0
    expected = _sample_daily_history()
    secret = "PRIVATE_REQUEST_TOKEN"

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ConnectionError(f"temporary DNS failure token={secret}")
            return expected

    monkeypatch.setattr(bt_mod.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(bt_mod.time, "sleep", lambda _seconds: None)

    with caplog.at_level(logging.WARNING):
        actual = bt_mod._fetch_proxy_daily_history("GLD", lookback_period="1y")

    assert not actual.empty
    assert "failure_category=dns_network" in caplog.text
    assert "PRIVATE_REQUEST_TOKEN" not in caplog.text
    assert f"token={secret}" not in caplog.text
