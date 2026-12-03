
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import duckdb
import pandas as pd
import pytest

from enrich.data_quality import (
    DataQualityError,
    validate_ingestion_snapshot,
    validate_option_chain_df,
    validate_strike_gex_df,
)
from enrich.greeks_and_gex import (
    aggregate_strike_gex,
    enrich_chain_df,
    enrich_contracts_to_strike_gex,
    resolve_non_zero_oi_snapshot,
)


def _sample_raw_chain_df(oi_call: int = 1200, oi_put: int = 2400, spot: float = 332.75) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "snapshot_date": "2026-11-29",
                "symbol": "XAUUSD",
                "proxy_symbol": "GLD",
                "option_type": "C",
                "expiry": "2026-12-18",
                "strike": 335.0,
                "spot_price": spot,
                "openInterest": oi_call,
                "volume": 150,
                "impliedVolatility": 0.24,
            },
            {
                "snapshot_date": "2026-11-29",
                "symbol": "XAUUSD",
                "proxy_symbol": "GLD",
                "option_type": "P",
                "expiry": "2026-12-18",
                "strike": 330.0,
                "spot_price": spot,
                "openInterest": oi_put,
                "volume": 320,
                "impliedVolatility": 0.26,
            },
        ]
    )


def test_single_letter_option_types_produce_nonzero_gex():
    raw_df = _sample_raw_chain_df()
    enriched = enrich_chain_df(raw_df, proxy_symbol="GLD", snapshot_date="2026-11-29")
    strike_gex = aggregate_strike_gex(enriched, proxy_symbol="GLD", snapshot_date="2026-11-29")

    assert not strike_gex.empty
    assert "spot_price" in strike_gex.columns
    assert "proxy_spot" in strike_gex.columns
    assert strike_gex["spot_price"].iloc[0] == pytest.approx(332.75)

    call_row = strike_gex.loc[strike_gex["strike"] == 335.0].iloc[0]
    put_row = strike_gex.loc[strike_gex["strike"] == 330.0].iloc[0]

    assert call_row["call_oi"] == 1200
    assert call_row["call_gex"] > 0
    assert put_row["put_oi"] == 2400
    assert put_row["put_gex"] < 0
    assert (strike_gex["net_gex"] != 0).any()


def test_resolve_non_zero_oi_snapshot_falls_back_to_prior_date(tmp_path: Path):
    db_file = tmp_path / "test_flow.duckdb"
    con = duckdb.connect(str(db_file))
    try:
        con.execute(
            """
            CREATE TABLE raw_option_chains (
                snapshot_date VARCHAR,
                symbol VARCHAR,
                proxy_symbol VARCHAR,
                option_type VARCHAR,
                expiry VARCHAR,
                strike DOUBLE,
                spot_price DOUBLE,
                openInterest DOUBLE,
                volume DOUBLE,
                impliedVolatility DOUBLE
            )
            """
        )
        prior_df = _sample_raw_chain_df(oi_call=500, oi_put=900, spot=332.75)
        latest_zero_df = _sample_raw_chain_df(oi_call=0, oi_put=0, spot=332.75)
        latest_zero_df["snapshot_date"] = "2026-11-30"

        con.register("prior_df", prior_df)
        con.register("latest_zero_df", latest_zero_df)
        con.execute("INSERT INTO raw_option_chains SELECT * FROM prior_df")
        con.execute("INSERT INTO raw_option_chains SELECT * FROM latest_zero_df")

        eff_date, contracts_df = resolve_non_zero_oi_snapshot(
            con=con,
            symbols=["XAUUSD", "GLD"],
            latest_snapshot_date="2026-11-30",
        )
        assert eff_date == "2026-11-29"
        assert not contracts_df.empty

        strike_gex = enrich_contracts_to_strike_gex(
            contracts_df=contracts_df,
            proxy_symbol="GLD",
            snapshot_date=eff_date,
        )
        report = validate_strike_gex_df(strike_gex, strict=True)
        assert report.is_valid
        assert report.total_open_interest == 1400.0
    finally:
        con.close()


def test_data_quality_gate_flags_zero_oi_and_rejects_empty():
    zero_df = _sample_raw_chain_df(oi_call=0, oi_put=0)
    report = validate_option_chain_df(zero_df, strict=False)
    assert report.is_valid
    assert report.total_open_interest == 0.0
    assert any("open interest" in w.lower() for w in report.warnings)

    with pytest.raises(DataQualityError):
        validate_option_chain_df(pd.DataFrame(), strict=True)

def test_atomic_parquet_write_and_fallback_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import enrich.greeks_and_gex as gex_mod

    db_file = tmp_path / "fallback_audit.duckdb"
    profiles_dir = tmp_path / "gex_profiles"
    monkeypatch.setattr(gex_mod, "GEX_PROFILES_DIR", profiles_dir)

    con = duckdb.connect(str(db_file))
    try:
        con.execute(
            """
            CREATE TABLE raw_option_chains (
                snapshot_date VARCHAR,
                symbol VARCHAR,
                proxy_symbol VARCHAR,
                option_type VARCHAR,
                expiry VARCHAR,
                strike DOUBLE,
                spot_price DOUBLE,
                openInterest DOUBLE,
                volume DOUBLE,
                impliedVolatility DOUBLE
            )
            """
        )
        prior_df = _sample_raw_chain_df(oi_call=600, oi_put=800, spot=332.75)
        latest_zero_df = _sample_raw_chain_df(oi_call=0, oi_put=0, spot=332.75)
        latest_zero_df["snapshot_date"] = "2026-11-30"

        con.register("prior_df", prior_df)
        con.register("latest_zero_df", latest_zero_df)
        con.execute("INSERT INTO raw_option_chains SELECT * FROM prior_df")
        con.execute("INSERT INTO raw_option_chains SELECT * FROM latest_zero_df")
    finally:
        con.close()

    run_con = duckdb.connect(str(db_file), read_only=True)
    try:
        eff_date, contracts_df = resolve_non_zero_oi_snapshot(
            con=run_con,
            symbols=["XAUUSD", "GLD"],
            latest_snapshot_date="2026-11-30",
        )
    finally:
        run_con.close()

    strike_gex = enrich_contracts_to_strike_gex(
        contracts_df=contracts_df,
        proxy_symbol="GLD",
        snapshot_date=eff_date,
        requested_snapshot_date="2026-11-30",
    )

    assert eff_date == "2026-11-29"
    assert list(strike_gex["requested_snapshot_date"].unique()) == ["2026-11-30"]
    assert list(strike_gex["is_fallback_snapshot"].unique()) == [True]

    gex_mod._save_strike_gex_parquet(strike_gex, eff_date, "XAUUSD")

    out_dir = profiles_dir / "snapshot_date=2026-11-29" / "symbol=XAUUSD"
    parquet_file = out_dir / "strike_gex.parquet"
    assert parquet_file.exists()
    assert list(out_dir.glob("*.tmp.parquet")) == []

    persisted = pd.read_parquet(parquet_file)
    assert list(persisted["requested_snapshot_date"].unique()) == ["2026-11-30"]
    assert list(persisted["is_fallback_snapshot"].unique()) == [True]

def test_swing_regime_backtest_point_in_time_and_fallback_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import backtest.swing_backtest as bt_mod

    raw_root = tmp_path / "raw_chains"
    for snap_date, is_fallback, call_oi, put_oi in [
        ("2026-11-16", False, 1000, 500),
        ("2026-11-18", True, 500, 1200),
        ("2026-11-26", False, 1500, 400),  # After as_of_date="2026-11-24"
    ]:
        part_dir = raw_root / f"snapshot_date={snap_date}" / "symbol=XAUUSD"
        part_dir.mkdir(parents=True, exist_ok=True)
        df = _sample_raw_chain_df(oi_call=call_oi, oi_put=put_oi, spot=332.75)
        df["snapshot_date"] = snap_date
        df["requested_snapshot_date"] = "2026-11-19" if is_fallback else snap_date
        df["is_fallback_snapshot"] = is_fallback
        df.to_parquet(part_dir / "chain.parquet", index=False)

    def _fake_load_snapshots(
        target_symbol: str,
        root_dir: Path = raw_root,
        as_of_date: str | None = None,
    ) -> list[tuple[str, pd.DataFrame]]:
        cutoff = pd.to_datetime(as_of_date).strftime("%Y-%m-%d") if as_of_date else None
        loaded: list[tuple[str, pd.DataFrame]] = []
        for chain_file in sorted(raw_root.glob(f"snapshot_date=*/symbol={target_symbol}/chain.parquet")):
            snap_date_str = pd.to_datetime(
                chain_file.parent.parent.name.replace("snapshot_date=", "")
            ).strftime("%Y-%m-%d")
            if cutoff is not None and snap_date_str > cutoff:
                continue
            df = pd.read_parquet(chain_file)
            if not df.empty:
                loaded.append((snap_date_str, df))
        return loaded

    monkeypatch.setattr(bt_mod, "load_historical_chain_snapshots", _fake_load_snapshots)
    loaded = bt_mod.load_historical_chain_snapshots(
        "XAUUSD",
        root_dir=raw_root,
        as_of_date="2026-11-24",
    )
    assert [snap_date for snap_date, _ in loaded] == ["2026-11-16", "2026-11-18"]
    assert bt_mod._is_fallback_snapshot(loaded[1][1], loaded[1][0]) is True

def test_enrichment_run_manifest_audit_trail(tmp_path: Path):
    from enrich.run_manifest import (
        append_run_manifest,
        build_enrichment_run_record,
        load_run_manifest,
    )

    manifest_file = tmp_path / "audit" / "enrichment_runs.jsonl"
    raw_df = _sample_raw_chain_df(oi_call=700, oi_put=900, spot=332.75)
    strike_gex = enrich_contracts_to_strike_gex(
        contracts_df=raw_df,
        proxy_symbol="GLD",
        snapshot_date="2026-11-29",
        requested_snapshot_date="2026-11-30",
    )
    strike_gex["underlying_asof_utc"] = "2026-11-30T12:00:00+00:00"
    strike_gex["chain_fetched_at_utc"] = "2026-11-30T18:00:00+00:00"
    strike_gex["quote_oi_coverage_pct"] = 87.5

    record = build_enrichment_run_record(
        target_symbol="XAUUSD",
        proxy_symbol="GLD",
        requested_snapshot_date="2026-11-30",
        effective_snapshot_date="2026-11-29",
        strike_gex=strike_gex,
        quality_warnings=["Fallback used due to 0 OI on 2026-11-30"],
    )
    append_run_manifest(record, manifest_path=manifest_file)

    audit_df = load_run_manifest(manifest_path=manifest_file)
    assert len(audit_df) == 1
    assert audit_df["target_symbol"].iloc[0] == "XAUUSD"
    assert audit_df["requested_snapshot_date"].iloc[0] == "2026-11-30"
    assert audit_df["effective_snapshot_date"].iloc[0] == "2026-11-29"
    assert bool(audit_df["is_fallback_snapshot"].iloc[0]) is True
    assert float(audit_df["total_open_interest"].iloc[0]) == 1600.0
    assert audit_df["status"].iloc[0] == "SUCCESS"
    assert audit_df["underlying_asof_utc"].iloc[0] == "2026-11-30T12:00:00+00:00"
    assert audit_df["chain_fetched_at_utc"].iloc[0] == "2026-11-30T18:00:00+00:00"
    assert audit_df["quote_oi_coverage_pct"].iloc[0] == pytest.approx(87.5)
    assert float(audit_df["underlying_age_hours"].iloc[0]) >= 0.0


def test_save_contracts_creates_option_contracts_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import ingest.chain_fetcher as chain_mod
    save_contracts_to_storage = chain_mod.save_contracts_to_storage
    monkeypatch.setattr(chain_mod, "RAW_CHAINS_DIR", tmp_path / "raw")

    db_file = tmp_path / "flow.duckdb"
    now = pd.Timestamp.now(tz="UTC")
    contracts = pd.DataFrame(
        [
            {
                "symbol": "XAUUSD",
                "proxy_symbol": "GLD",
                "snapshot_date": "2026-11-30",
                "expiration": "2026-12-18",
                "dte": 18,
                "option_type": "CALL",
                "strike": 335.0,
                "spot_price": 332.75,
                "open_interest": 1200,
                "volume": 400,
                "implied_volatility": 0.24,
                "bid": 2.0,
                "ask": 2.2,
                "underlying_asof_utc": now - timedelta(hours=1),
                "chain_fetched_at_utc": now,
            }
        ]
    )

    invalid_contracts = contracts.drop(columns=["underlying_asof_utc"])
    with pytest.raises(DataQualityError, match="underlying market timestamp"):
        save_contracts_to_storage(invalid_contracts, target_symbol="XAUUSD", db_path=db_file)

    save_contracts_to_storage(contracts, target_symbol="XAUUSD", db_path=db_file)
    con = duckdb.connect(str(db_file), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        assert "option_contracts" in tables
        row = con.execute(
            "SELECT symbol, snapshot_date, strike, open_interest FROM option_contracts"
        ).fetchone()
        assert row == ("GLD", "2026-11-30", 335.0, 1200)
    finally:
        con.close()


def test_save_contracts_migrates_legacy_parquet_view_and_preserves_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import ingest.chain_fetcher as chain_mod

    raw_root = tmp_path / "raw"
    monkeypatch.setattr(chain_mod, "RAW_CHAINS_DIR", raw_root)

    historical_dir = raw_root / "snapshot_date=2026-11-29" / "symbol=XAUUSD"
    historical_dir.mkdir(parents=True)
    historical_file = historical_dir / "chain.parquet"
    historical = pd.DataFrame(
        [
            {
                "symbol": "XAUUSD",
                "proxy_symbol": "GLD",
                "snapshot_date": "2026-11-29",
                "expiry": "2026-12-18",
                "dte": 19,
                "option_type": "CALL",
                "strike": 330.0,
                "spot_price": 332.75,
                "open_interest": 900,
                "volume": 100,
                "implied_volatility": 0.22,
            }
        ]
    )
    historical.to_parquet(historical_file, index=False)

    db_file = tmp_path / "legacy_view.duckdb"
    parquet_glob = (raw_root / "**" / "*.parquet").as_posix().replace("'", "''")
    con = duckdb.connect(str(db_file))
    try:
        con.execute(
            "CREATE VIEW raw_option_chains AS "
            f"SELECT * FROM read_parquet('{parquet_glob}', union_by_name=true)"
        )
        assert con.execute("SELECT COUNT(*) FROM raw_option_chains").fetchone()[0] == 1
        object_type = con.execute(
            """
            SELECT table_type
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = 'raw_option_chains'
            """
        ).fetchone()[0]
        assert object_type == "VIEW"
    finally:
        con.close()

    now = pd.Timestamp.now(tz="UTC")
    incoming = pd.DataFrame(
        [
            {
                "symbol": "XAUUSD",
                "proxy_symbol": "GLD",
                "snapshot_date": "2026-11-30",
                "expiration": "2026-12-18",
                "dte": 18,
                "option_type": "CALL",
                "strike": 335.0,
                "spot_price": 332.75,
                "open_interest": 1200,
                "volume": 400,
                "implied_volatility": 0.24,
                "bid": 2.0,
                "ask": 2.2,
                "underlying_asof_utc": now - timedelta(hours=1),
                "chain_fetched_at_utc": now,
            }
        ]
    )

    chain_mod.save_contracts_to_storage(
        incoming,
        target_symbol="XAUUSD",
        db_path=db_file,
    )

    con = duckdb.connect(str(db_file), read_only=True)
    try:
        object_type = con.execute(
            """
            SELECT table_type
            FROM information_schema.tables
            WHERE table_schema = 'main' AND table_name = 'raw_option_chains'
            """
        ).fetchone()[0]
        assert object_type == "BASE TABLE"

        rows = con.execute(
            """
            SELECT CAST(snapshot_date AS VARCHAR), expiration, expiry, strike, open_interest
            FROM raw_option_chains
            ORDER BY snapshot_date
            """
        ).fetchall()
        assert rows == [
            ("2026-11-29", "2026-12-18", "2026-12-18", 330.0, 900.0),
            ("2026-11-30", "2026-12-18", "2026-12-18", 335.0, 1200.0),
        ]
    finally:
        con.close()

    assert historical_file.exists()
    assert (raw_root / "snapshot_date=2026-11-30" / "symbol=XAUUSD" / "chain.parquet").exists()


def test_paper_trade_rejects_invalid_directional_levels():
    from backtest.paper_journal import open_paper_trade
    from signals.swing_levels import SwingLevelSummary

    summary = SwingLevelSummary(
        target_symbol="NAS100",
        proxy_symbol="QQQ",
        snapshot_date="2026-11-30",
        proxy_spot=663.75,
        broker_spot_est=26750.0,
        conversion_ratio=40.30,
        total_net_gex_m=1.0,
        regime="POSITIVE_GAMMA (Range / Mean Reversion)",
        put_call_oi_ratio=0.8,
        call_wall_proxy=670.0,
        call_wall_broker=27000.0,
        put_wall_proxy=650.0,
        put_wall_broker=26200.0,
        gamma_flip_proxy=None,
        gamma_flip_broker=None,
        top_gex_magnet_proxy=670.0,
        top_gex_magnet_broker=27000.0,
    )

    with pytest.raises(ValueError, match="LONG stop loss"):
        open_paper_trade(
            summary=summary,
            direction="LONG",
            entry_broker_price=3675.0,
            stop_broker_price=3680.0,
            target_broker_price=3700.0,
            csv_path=Path("unused.csv"),
        )

    with pytest.raises(ValueError, match="SHORT target"):
        open_paper_trade(
            summary=summary,
            direction="SHORT",
            entry_broker_price=3675.0,
            stop_broker_price=3700.0,
            target_broker_price=3680.0,
            csv_path=Path("unused.csv"),
        )


def test_gold_paper_journal_rejects_gc_equivalent_levels(tmp_path: Path):
    from backtest.paper_journal import open_paper_trade
    from signals.swing_levels import SwingLevelSummary

    summary = SwingLevelSummary(
        target_symbol="XAUUSD",
        proxy_symbol="GLD",
        snapshot_date="2026-12-02",
        proxy_spot=360.0,
        broker_spot_est=4000.0,
        conversion_ratio=11.1111,
        total_net_gex_m=-12.0,
        regime="NEGATIVE_GAMMA (Trend / Expansion)",
        put_call_oi_ratio=1.2,
        call_wall_proxy=370.0,
        call_wall_broker=4111.11,
        put_wall_proxy=350.0,
        put_wall_broker=3888.89,
        gamma_flip_proxy=360.0,
        gamma_flip_broker=4000.0,
        top_gex_magnet_proxy=370.0,
        top_gex_magnet_broker=4111.11,
        reference_symbol="GCG27.CMX",
    )

    with pytest.raises(ValueError, match="disabled in futures-native mode"):
        open_paper_trade(
            summary=summary,
            direction="LONG",
            entry_broker_price=4000.0,
            stop_broker_price=3900.0,
            target_broker_price=4100.0,
            csv_path=tmp_path / "should_not_be_created.csv",
        )


def test_swing_profile_builder_returns_weighted_gex(tmp_path: Path):
    from enrich.swing_profile_builder import build_enriched_strike_profile

    db_file = tmp_path / "flow.duckdb"
    con = duckdb.connect(str(db_file))
    try:
        con.execute(
            """
            CREATE TABLE option_contracts (
                symbol VARCHAR,
                proxy_symbol VARCHAR,
                snapshot_date VARCHAR,
                expiration VARCHAR,
                dte DOUBLE,
                option_type VARCHAR,
                strike DOUBLE,
                spot_price DOUBLE,
                open_interest DOUBLE,
                volume DOUBLE,
                impliedVolatility DOUBLE
            )
            """
        )
        con.execute(
            """
            INSERT INTO option_contracts VALUES
            ('GLD','GLD','2026-11-30','2026-12-18',18,'CALL',335.0,332.75,1200,400,0.24),
            ('GLD','GLD','2026-11-30','2026-12-18',18,'PUT',330.0,332.75,2400,320,0.26)
            """
        )
    finally:
        con.close()

    strike_gex = pd.DataFrame(
        [
            {"strike": 330.0, "call_oi": 0, "put_oi": 2400, "total_oi": 2400, "net_gex": -100.0},
            {"strike": 335.0, "call_oi": 1200, "put_oi": 0, "total_oi": 1200, "net_gex": 100.0},
        ]
    )
    bundle = build_enriched_strike_profile(
        strike_gex=strike_gex,
        target_symbol="XAUUSD",
        proxy_symbol="GLD",
        proxy_spot=332.75,
        snapshot_date="2026-11-30",
        db_path=db_file,
    )
    assert "swing_gex" in bundle.strike_df.columns
    assert bundle.strike_df["swing_gex"].notna().all()


def _valid_live_snapshot(now: datetime) -> pd.DataFrame:
    df = _sample_raw_chain_df()
    df["bid"] = [2.0, 2.5]
    df["ask"] = [2.2, 2.8]
    df["underlying_asof_utc"] = pd.Timestamp(now - timedelta(hours=1))
    df["chain_fetched_at_utc"] = pd.Timestamp(now - timedelta(minutes=1))
    return df


def test_live_snapshot_validator_accepts_fresh_timestamped_data_and_rejects_stale_data():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    fresh = _valid_live_snapshot(now)
    report = validate_ingestion_snapshot(fresh, now_utc=now)
    assert report.is_valid, report.errors

    stale = fresh.copy()
    stale["underlying_asof_utc"] = pd.Timestamp(now - timedelta(hours=100))
    report = validate_ingestion_snapshot(stale, now_utc=now)
    assert not report.is_valid
    assert any("stale" in error.lower() for error in report.errors)


def test_live_snapshot_validator_rejects_missing_source_timestamps_and_bad_spot():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    missing_time = _sample_raw_chain_df()
    missing_time["chain_fetched_at_utc"] = pd.Timestamp(now)
    report = validate_ingestion_snapshot(missing_time, now_utc=now)
    assert not report.is_valid
    assert any("underlying market timestamp" in error.lower() for error in report.errors)

    invalid_spot = _valid_live_snapshot(now)
    invalid_spot["spot_price"] = 0.0
    report = validate_ingestion_snapshot(invalid_spot, now_utc=now)
    assert not report.is_valid
    assert any("spot prices" in error.lower() for error in report.errors)

    mixed_timestamps = _valid_live_snapshot(now)
    mixed_timestamps.loc[mixed_timestamps.index[0], "underlying_asof_utc"] = pd.Timestamp(
        now + timedelta(hours=1)
    )
    report = validate_ingestion_snapshot(mixed_timestamps, now_utc=now)
    assert not report.is_valid
    assert any("future" in error.lower() for error in report.errors)


def test_proxy_reference_history_retries_dns_with_a_fresh_session(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc)
    sessions = []
    sleep_calls = []

    class FakeTicker:
        def __init__(self, symbol: str, session_number: int):
            self.symbol = symbol
            self.session_number = session_number

        def history(self, **kwargs):
            assert self.symbol == "QQQ"
            if self.session_number == 1:
                raise OSError("Temporary failure in name resolution")
            return pd.DataFrame(
                {"Close": [600.0]},
                index=pd.DatetimeIndex([pd.Timestamp(now - timedelta(minutes=5))]),
            )

    def fake_ticker(symbol: str):
        session = FakeTicker(symbol, len(sessions) + 1)
        sessions.append(session)
        return session

    monkeypatch.setattr(proxy_mod.yf, "Ticker", fake_ticker)
    monkeypatch.setattr(proxy_mod.time, "sleep", sleep_calls.append)
    caplog.set_level(20, logger="enrich.proxy_mapper")

    quote = proxy_mod._latest_close("QQQ", now_utc=now)

    assert quote is not None
    assert quote.price == pytest.approx(600.0)
    assert quote.asof_utc == pd.Timestamp(now - timedelta(minutes=5))
    assert quote.interval == "5m"
    assert len(sessions) == 2
    assert sleep_calls == [1.0]
    assert "failure_categories=dns_network" in caplog.text
    assert "Recovered proxy reference history for QQQ on attempt 2/3" in caplog.text


def test_proxy_reference_history_exhausted_dns_retries_never_uses_stale_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc)
    sessions = []
    sleep_calls = []

    class UnavailableTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            raise OSError("Temporary failure in name resolution")

    def fake_ticker(symbol: str):
        session = UnavailableTicker(symbol)
        sessions.append(session)
        return session

    monkeypatch.setattr(proxy_mod.yf, "Ticker", fake_ticker)
    monkeypatch.setattr(proxy_mod.time, "sleep", sleep_calls.append)
    caplog.set_level(30, logger="enrich.proxy_mapper")

    quote = proxy_mod._latest_close("QQQ", now_utc=now)

    assert quote is None
    assert len(sessions) == 3
    assert sleep_calls == [1.0, 2.0]
    assert "after 3 fresh-session attempts" in caplog.text
    assert "failure_categories=dns_network" in caplog.text


def test_proxy_reference_history_uses_the_interval_that_supplied_the_valid_close(
    monkeypatch: pytest.MonkeyPatch,
):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc)
    interval_calls = []

    class IntervalFallbackTicker:
        def history(self, **kwargs):
            interval = kwargs["interval"]
            interval_calls.append(interval)
            source_time = (
                pd.Timestamp(now - timedelta(days=5))
                if interval == "5m"
                else pd.Timestamp(now - timedelta(minutes=20))
            )
            return pd.DataFrame(
                {"Close": [600.0]},
                index=pd.DatetimeIndex([source_time]),
            )

    monkeypatch.setattr(proxy_mod.yf, "Ticker", lambda symbol: IntervalFallbackTicker())

    quote = proxy_mod._latest_close("QQQ", now_utc=now)

    assert quote is not None
    assert quote.price == pytest.approx(600.0)
    assert quote.asof_utc == pd.Timestamp(now - timedelta(minutes=20))
    assert quote.interval == "1h"
    assert interval_calls == ["5m", "1h"]


@pytest.mark.parametrize("missing_timestamp", [False, True], ids=["stale", "missing"])
def test_proxy_reference_history_rejects_stale_or_missing_source_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    missing_timestamp: bool,
):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc)
    source_time = pd.NaT if missing_timestamp else pd.Timestamp(now - timedelta(days=5))
    sessions = []

    class InvalidTimestampTicker:
        def history(self, **kwargs):
            return pd.DataFrame(
                {"Close": [600.0]},
                index=pd.DatetimeIndex([source_time]),
            )

    def fake_ticker(symbol: str):
        sessions.append(symbol)
        return InvalidTimestampTicker()

    monkeypatch.setattr(proxy_mod.yf, "Ticker", fake_ticker)
    monkeypatch.setattr(proxy_mod.time, "sleep", lambda _: None)
    caplog.set_level(30, logger="enrich.proxy_mapper")

    quote = proxy_mod._latest_close("QQQ", now_utc=now)

    assert quote is None
    assert len(sessions) == 3
    expected_category = "invalid_data" if missing_timestamp else "stale_data"
    assert f"failure_categories={expected_category}" in caplog.text


def test_nas100_calibration_preserves_ndx_and_qqq_source_metadata(
    monkeypatch: pytest.MonkeyPatch,
):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 3, 17, 0, tzinfo=timezone.utc)
    source_times = {
        "QQQ": pd.Timestamp("2026-12-03T16:55:00Z"),
        "^NDX": pd.Timestamp("2026-12-03T16:52:00Z"),
    }
    prices = {"QQQ": 673.54, "^NDX": 27679.60}

    class TimestampedTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            assert kwargs["raise_errors"] is True
            return pd.DataFrame(
                {"Close": [prices[self.symbol]]},
                index=pd.DatetimeIndex([source_times[self.symbol]]),
            )

    monkeypatch.setattr(proxy_mod.yf, "Ticker", TimestampedTicker)

    calibration = proxy_mod.fetch_live_calibration(
        target_symbol="NAS100",
        proxy_symbol="QQQ",
        now_utc=now,
    )

    assert calibration.reference_symbol == "NAS100"
    assert calibration.reference_source_symbol == "^NDX"
    assert calibration.reference_price == pytest.approx(27679.60)
    assert calibration.proxy_spot == pytest.approx(673.54)
    assert calibration.reference_asof_utc == "2026-12-03T16:52:00+00:00"
    assert calibration.proxy_asof_utc == "2026-12-03T16:55:00+00:00"
    assert calibration.reference_age_minutes == pytest.approx(8.0)
    assert calibration.proxy_age_minutes == pytest.approx(5.0)
    assert calibration.reference_interval == "5m"
    assert calibration.proxy_interval == "5m"
    assert calibration.source_pair_skew_minutes == pytest.approx(3.0)
    assert calibration.calibration_method == "INDEX_REFERENCE"


def test_proxy_spot_fetch_has_no_synthetic_fallback():
    from ingest.chain_fetcher import _get_proxy_spot

    class EmptyTicker:
        fast_info = {}

        def history(self, **kwargs):
            return pd.DataFrame()

    with pytest.raises(RuntimeError, match="No valid timestamped market price"):
        _get_proxy_spot(EmptyTicker(), "GLD")


def test_proxy_spot_fetch_rejects_stale_fast_info():
    from ingest.chain_fetcher import _get_proxy_spot

    now = datetime.now(timezone.utc)

    class StaleTicker:
        fast_info = {
            "last_price": 100.0,
            "last_trade_time": (now - timedelta(hours=100)).timestamp(),
        }

        def history(self, **kwargs):
            return pd.DataFrame()

    with pytest.raises(RuntimeError, match="stale"):
        _get_proxy_spot(StaleTicker(), "GLD", now_utc=now)


def test_fetch_proxy_chain_enforces_dte_and_strike_filters(monkeypatch: pytest.MonkeyPatch):
    from types import SimpleNamespace
    import ingest.chain_fetcher as chain_mod

    today = datetime.now(timezone.utc).date()
    now = datetime.now(timezone.utc)
    eligible_expiry = (today + timedelta(days=14)).isoformat()
    too_soon_expiry = (today + timedelta(days=1)).isoformat()
    too_late_expiry = (today + timedelta(days=70)).isoformat()

    class FakeTicker:
        fast_info = {"last_price": 100.0, "last_trade_time": now.timestamp()}
        options = [too_soon_expiry, eligible_expiry, too_late_expiry]

        def history(self, **kwargs):
            return pd.DataFrame()

        def option_chain(self, expiry):
            rows = []
            for strike in (80.0, 100.0, 110.0, 120.0):
                rows.append(
                    {
                        "contractSymbol": f"TEST-{expiry}-{strike}",
                        "strike": strike,
                        "lastTradeDate": now,
                        "lastPrice": 2.0,
                        "bid": 1.9,
                        "ask": 2.1,
                        "volume": 100,
                        "openInterest": 500,
                        "impliedVolatility": 0.25,
                        "currency": "USD",
                    }
                )
            return SimpleNamespace(calls=pd.DataFrame(rows), puts=pd.DataFrame(rows))

    monkeypatch.setattr(chain_mod.yf, "Ticker", lambda symbol: FakeTicker())
    monkeypatch.setattr(
        chain_mod,
        "SWING_INSTRUMENTS",
        {
            "TEST": {
                "primary_proxy": "TEST",
                "min_dte": 5,
                "max_dte": 30,
                "strike_range_pct": 0.10,
            }
        },
    )

    result = chain_mod.fetch_proxy_chain(
        proxy_symbol="TEST",
        target_symbol="TEST",
        snapshot_date=today.isoformat(),
    )
    assert set(result["expiration"]) == {eligible_expiry}
    assert set(result["strike"]) == {100.0, 110.0}
    assert result["underlying_asof_utc"].notna().all()
    assert result["chain_fetched_at_utc"].notna().all()
    assert result["quote_is_valid"].all()


@pytest.mark.parametrize(
    ("oi_columns", "expected_fragments"),
    [
        (
            {"openInterest": [0, 0]},
            [
                "field=openInterest",
                "field_present=yes",
                "contracts=2",
                "positive=0",
                "zero=2",
                "missing=0",
                "invalid=0",
                "total=0.00",
            ],
        ),
        (
            {"openInterest": [None, None]},
            [
                "field=openInterest",
                "field_present=yes",
                "contracts=2",
                "positive=0",
                "zero=0",
                "missing=2",
                "invalid=0",
                "total=0.00",
            ],
        ),
        (
            {"open_interest": [125, None, "not-reported"]},
            [
                "field=open_interest",
                "contracts=3",
                "positive=1",
                "zero=0",
                "missing=1",
                "invalid=1",
                "total=125.00",
            ],
        ),
        (
            {},
            [
                "field=ABSENT",
                "field_present=no",
                "contracts=2",
                "positive=0",
                "zero=0",
                "missing=2",
                "invalid=0",
                "total=0.00",
            ],
        ),
    ],
)
def test_open_interest_diagnostics_distinguish_zero_missing_invalid_and_absent_fields(
    oi_columns: dict[str, list],
    expected_fragments: list[str],
):
    import ingest.chain_fetcher as chain_mod

    row_count = len(next(iter(oi_columns.values()))) if oi_columns else 2
    frame = pd.DataFrame({"strike": [100.0] * row_count, **oi_columns})
    now = datetime(2026, 12, 3, 7, 49, tzinfo=timezone.utc)

    diagnostics = chain_mod._format_open_interest_diagnostics(frame, now_utc=now)

    for fragment in expected_fragments:
        assert fragment in diagnostics
    if "us_equity_clock_hint=UNAVAILABLE_TIMEZONE_DATA" in diagnostics:
        assert "new_york_time=unavailable" in diagnostics
        assert "timezone_error=" in diagnostics
    else:
        assert "us_equity_clock_hint=PRE_MARKET_CLOCK" in diagnostics
        assert "new_york_time=2026-12-03T02:49-05:00" in diagnostics
    assert "holiday_calendar=not_checked" in diagnostics


def test_fetch_proxy_chain_zero_oi_rejection_includes_provider_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
):
    from types import SimpleNamespace
    import ingest.chain_fetcher as chain_mod

    today = datetime.now(timezone.utc).date()
    now = datetime.now(timezone.utc)
    expiry = (today + timedelta(days=14)).isoformat()

    class ZeroOITicker:
        fast_info = {"last_price": 100.0, "last_trade_time": now.timestamp()}
        options = [expiry]

        def history(self, **kwargs):
            return pd.DataFrame()

        def option_chain(self, requested_expiry):
            assert requested_expiry == expiry
            rows = [
                {
                    "contractSymbol": f"TEST-{requested_expiry}-CONTRACT",
                    "strike": 100.0,
                    "lastTradeDate": now,
                    "lastPrice": 2.0,
                    "bid": 1.9,
                    "ask": 2.1,
                    "volume": 100,
                    "openInterest": 0,
                    "impliedVolatility": 0.25,
                    "currency": "USD",
                }
            ]
            return SimpleNamespace(
                calls=pd.DataFrame(rows),
                puts=pd.DataFrame(rows),
            )

    monkeypatch.setattr(chain_mod.yf, "Ticker", lambda symbol: ZeroOITicker())
    monkeypatch.setattr(
        chain_mod,
        "SWING_INSTRUMENTS",
        {
            "TEST": {
                "primary_proxy": "TEST",
                "min_dte": 5,
                "max_dte": 30,
                "strike_range_pct": 0.10,
            }
        },
    )

    with pytest.raises(DataQualityError, match="zero total open interest") as exc_info:
        chain_mod.fetch_proxy_chain(
            proxy_symbol="TEST",
            target_symbol="TEST",
            snapshot_date=today.isoformat(),
        )

    message = str(exc_info.value)
    assert "open_interest_diagnostics=[" in message
    assert "field=openInterest" in message
    assert "field_present=yes" in message
    assert "contracts=2" in message
    assert "positive=0" in message
    assert "zero=2" in message
    assert "missing=0" in message
    assert "total=0.00" in message
    assert "us_equity_clock_hint=" in message
    assert "holiday_calendar=not_checked" in message


def test_enrichment_refuses_synthetic_spot_iv_and_tenor_inputs():
    from enrich.greeks_and_gex import enrich_chain_df

    no_spot = _sample_raw_chain_df().drop(columns=["spot_price"])
    with pytest.raises(ValueError, match="Missing valid underlying spot"):
        enrich_chain_df(no_spot, proxy_symbol="GLD")

    no_iv = _sample_raw_chain_df().drop(columns=["impliedVolatility"])
    with pytest.raises(ValueError, match="neither valid implied volatility"):
        enrich_chain_df(no_iv, proxy_symbol="GLD")

    no_tenor = _sample_raw_chain_df().drop(columns=["expiry"])
    with pytest.raises(ValueError, match="Missing DTE/expiration"):
        enrich_chain_df(no_tenor, proxy_symbol="GLD")

def test_proxy_spot_fetch_never_borrows_history_timestamp_for_fast_price():
    from ingest.chain_fetcher import _get_proxy_spot

    now = datetime.now(timezone.utc)

    class FastPriceWithoutTimeTicker:
        fast_info = {"last_price": 999.0}

        def history(self, **kwargs):
            return pd.DataFrame(
                {"Close": [101.0]},
                index=pd.DatetimeIndex([pd.Timestamp(now - timedelta(minutes=10))]),
            )

    price, source_time = _get_proxy_spot(
        FastPriceWithoutTimeTicker(),
        "GLD",
        now_utc=now,
    )
    assert price == pytest.approx(101.0)
    assert source_time == pd.Timestamp(now - timedelta(minutes=10))


def test_proxy_spot_fetch_falls_back_to_fresh_history_when_fast_quote_is_stale():
    from ingest.chain_fetcher import _get_proxy_spot

    now = datetime.now(timezone.utc)

    class StaleFastInfoTicker:
        fast_info = {
            "last_price": 999.0,
            "last_trade_time": (now - timedelta(hours=120)).timestamp(),
        }

        def history(self, **kwargs):
            return pd.DataFrame(
                {"Close": [101.0]},
                index=pd.DatetimeIndex([pd.Timestamp(now - timedelta(minutes=10))]),
            )

    price, source_time = _get_proxy_spot(
        StaleFastInfoTicker(),
        "GLD",
        now_utc=now,
    )
    assert price == pytest.approx(101.0)
    assert source_time == pd.Timestamp(now - timedelta(minutes=10))


def test_ingestion_validator_uses_open_interest_weighted_quote_coverage():
    now = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
    df = _valid_live_snapshot(now)
    # Only the smaller call OI line has a valid bid/ask; 33.3% of total OI is covered.
    df.loc[df["option_type"].astype(str).str.upper().isin({"P", "PUT"}), ["bid", "ask"]] = [0.0, 0.0]
    report = validate_ingestion_snapshot(df, now_utc=now)
    assert not report.is_valid
    assert any("valid bid-ask quote" in error for error in report.errors)

    # Last-trade timestamps are intentionally not required to validate the bid/ask shape.
    valid = _valid_live_snapshot(now)
    report = validate_ingestion_snapshot(valid, now_utc=now)
    assert report.is_valid, report.errors


def test_gold_basis_helper_never_infers_spot_from_gld_multiplier(monkeypatch: pytest.MonkeyPatch):
    import ingest.cme_gold_fetcher as gold_mod

    now = pd.Timestamp.now(tz="UTC")

    def fake_close(symbol: str):
        return (2000.0, now) if symbol == gold_mod.GOLD_FUTURES_SYMBOL else (180.0, now)

    monkeypatch.setattr(gold_mod, "_latest_close", fake_close)
    uncalibrated = gold_mod.get_live_gold_basis()
    assert uncalibrated.gc_front_price == pytest.approx(2000.0)
    assert uncalibrated.gld_price == pytest.approx(180.0)
    assert uncalibrated.xau_spot_est is None
    assert uncalibrated.gc_minus_xau_basis is None
    assert uncalibrated.gld_to_xau_ratio is None

    calibrated = gold_mod.get_live_gold_basis(manual_gc_minus_xau_basis=12.5)
    assert calibrated.xau_spot_est == pytest.approx(1987.5)
    assert calibrated.gc_minus_xau_basis == pytest.approx(12.5)
    assert calibrated.gld_to_xau_ratio == pytest.approx(round(1987.5 / 180.0, 4))


@pytest.mark.filterwarnings("error:The 'generic' unit for NumPy timedelta is deprecated:DeprecationWarning")
def test_xau_proxy_calibration_maps_gld_options_to_explicit_gc_contract(monkeypatch: pytest.MonkeyPatch):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 2, 16, 2, tzinfo=timezone.utc)
    starts = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-12-02T15:50:00Z"),
            pd.Timestamp("2026-12-02T15:55:00Z"),
        ]
    )

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            assert kwargs["interval"] == "5m"
            if self.symbol == "GCG27.CMX":
                return pd.DataFrame({"Close": [1990.0, 2000.0]}, index=starts)
            if self.symbol == "GLD":
                return pd.DataFrame({"Close": [179.0, 180.0]}, index=starts)
            raise AssertionError(f"Unexpected ticker: {self.symbol}")

    monkeypatch.setattr(proxy_mod.yf, "Ticker", FakeTicker)
    cal = proxy_mod.fetch_live_calibration(
        target_symbol="XAUUSD",
        proxy_symbol="GLD",
        futures_symbol="GCG27.CMX",
        now_utc=now,
    )

    assert cal.reference_price == pytest.approx(2000.0)
    assert cal.broker_spot == pytest.approx(2000.0)  # backward-compatible alias; not XAUUSD spot
    assert cal.proxy_spot == pytest.approx(180.0)
    assert cal.ratio == pytest.approx(2000.0 / 180.0)
    assert cal.reference_symbol == "GCG27.CMX"
    assert cal.reference_asof_utc == "2026-12-02T16:00:00+00:00"
    assert cal.proxy_asof_utc == "2026-12-02T16:00:00+00:00"
    assert cal.reference_age_minutes == pytest.approx(2.0)
    assert cal.proxy_age_minutes == pytest.approx(2.0)
    assert cal.reference_source_symbol == "GCG27.CMX"
    assert cal.reference_interval == "5m"
    assert cal.proxy_interval == "5m"
    assert cal.source_pair_skew_minutes == pytest.approx(0.0)
    assert cal.calibration_method == "GLD_TO_GC_FUTURES_EQUIVALENT"


def test_nas100_source_metadata_flows_into_swing_summary_and_daily_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    from types import SimpleNamespace
    import json

    import signals.swing_levels as levels_mod
    from backtest.paper_journal import log_daily_signal_snapshots
    from enrich.proxy_mapper import ProxyCalibration

    calibration = ProxyCalibration(
        target_symbol="NAS100",
        proxy_symbol="QQQ",
        reference_price=27679.60,
        proxy_spot=673.54,
        ratio=27679.60 / 673.54,
        reference_symbol="NAS100",
        calibrated_at_utc="2026-12-03T17:00:00+00:00",
        reference_asof_utc="2026-12-03T16:52:00+00:00",
        proxy_asof_utc="2026-12-03T16:55:00+00:00",
        reference_age_minutes=8.0,
        proxy_age_minutes=5.0,
        calibration_method="INDEX_REFERENCE",
        reference_source_symbol="^NDX",
        reference_interval="1h",
        proxy_interval="5m",
        source_pair_skew_minutes=3.0,
    )
    monkeypatch.setattr(
        levels_mod,
        "SWING_INSTRUMENTS",
        {"NAS100": SimpleNamespace(primary_proxy="QQQ", futures_proxy=None)},
    )
    monkeypatch.setattr(levels_mod, "fetch_live_calibration", lambda **_: calibration)

    strike_gex = pd.DataFrame(
        {
            "snapshot_date": ["2026-12-03", "2026-12-03"],
            "spot_price": [673.54, 673.54],
            "call_oi": [100, 200],
            "put_oi": [300, 100],
            "net_gex": [-1_000_000.0, 2_000_000.0],
            "strike": [670.0, 680.0],
        }
    )

    summary = levels_mod.compute_swing_levels(strike_gex, "NAS100")

    assert summary.reference_source_symbol == "^NDX"
    assert summary.reference_interval == "1h"
    assert summary.proxy_interval == "5m"
    assert summary.source_pair_skew_minutes == pytest.approx(3.0)
    assert summary.reference_asof_utc == "2026-12-03T16:52:00+00:00"
    assert summary.proxy_asof_utc == "2026-12-03T16:55:00+00:00"

    history_path = tmp_path / "daily_swing_signals.jsonl"
    log_daily_signal_snapshots([summary], history_path)
    record = json.loads(history_path.read_text(encoding="utf-8").strip())
    assert record["reference_source_symbol"] == "^NDX"
    assert record["reference_interval"] == "1h"
    assert record["proxy_interval"] == "5m"
    assert record["source_pair_skew_minutes"] == pytest.approx(3.0)


def test_gold_reference_pair_skips_in_progress_five_minute_bars(monkeypatch: pytest.MonkeyPatch):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 2, 15, 7, tzinfo=timezone.utc)
    starts = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-12-02T15:00:00Z"),
            pd.Timestamp("2026-12-02T15:05:00Z"),
        ]
    )

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            if self.symbol == "GCG27.CMX":
                return pd.DataFrame({"Close": [3658.5, 3644.4]}, index=starts)
            if self.symbol == "GLD":
                return pd.DataFrame({"Close": [333.0, 333.5]}, index=starts)
            raise AssertionError(f"Unexpected ticker: {self.symbol}")

    monkeypatch.setattr(proxy_mod.yf, "Ticker", FakeTicker)
    gc, gld, gc_asof, gld_asof = proxy_mod._latest_aligned_gold_reference(
        "GCG27.CMX", "GLD", now_utc=now
    )

    # The 15:05-15:10 candles are still forming at 15:07; use 15:00-15:05.
    assert gc == pytest.approx(3658.5)
    assert gld == pytest.approx(333.0)
    assert gc_asof == pd.Timestamp("2026-12-02T15:05:00Z")
    assert gld_asof == pd.Timestamp("2026-12-02T15:05:00Z")


def test_gold_reference_pair_rejects_stale_completed_bars(monkeypatch: pytest.MonkeyPatch):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 2, 16, 30, tzinfo=timezone.utc)
    index = pd.DatetimeIndex([pd.Timestamp("2026-12-02T16:00:00Z")])

    class FakeTicker:
        def history(self, **kwargs):
            return pd.DataFrame({"Close": [2000.0]}, index=index)

    monkeypatch.setattr(proxy_mod.yf, "Ticker", lambda symbol: FakeTicker())
    with pytest.raises(RuntimeError, match="bars are stale"):
        proxy_mod._latest_aligned_gold_reference("GCG27.CMX", "GLD", now_utc=now)


def test_gold_reference_pair_rejects_unmatched_gc_and_gld_bar_times(monkeypatch: pytest.MonkeyPatch):
    import enrich.proxy_mapper as proxy_mod

    now = datetime(2026, 12, 2, 16, 10, tzinfo=timezone.utc)

    class FakeTicker:
        def __init__(self, symbol: str):
            self.symbol = symbol

        def history(self, **kwargs):
            if self.symbol == "GCG27.CMX":
                idx = pd.DatetimeIndex([pd.Timestamp("2026-12-02T15:50:00Z")])
            else:
                idx = pd.DatetimeIndex([pd.Timestamp("2026-12-02T16:00:00Z")])
            return pd.DataFrame({"Close": [2000.0]}, index=idx)

    monkeypatch.setattr(proxy_mod.yf, "Ticker", FakeTicker)
    with pytest.raises(RuntimeError, match="No timestamp-aligned"):
        proxy_mod._latest_aligned_gold_reference("GCG27.CMX", "GLD", now_utc=now)


def test_xau_calibration_rejects_broker_spot_override_in_futures_native_mode(monkeypatch: pytest.MonkeyPatch):
    import enrich.proxy_mapper as proxy_mod

    with pytest.raises(ValueError, match="futures-native"):
        proxy_mod.fetch_live_calibration(
            target_symbol="XAUUSD",
            proxy_symbol="GLD",
            broker_spot_override=3635.0,
            futures_symbol="GCG27.CMX",
        )


def test_gold_alerts_and_brief_never_label_gc_equivalents_as_xauusd_spot():
    from signals.alerts import evaluate_swing_alerts, format_daily_swing_brief
    from signals.swing_levels import SwingLevelSummary

    summary = SwingLevelSummary(
        target_symbol="XAUUSD",
        proxy_symbol="GLD",
        snapshot_date="2026-12-02",
        proxy_spot=360.0,
        broker_spot_est=4000.0,
        conversion_ratio=4000.0 / 360.0,
        total_net_gex_m=-12.0,
        regime="NEGATIVE_GAMMA (Trend / Expansion)",
        put_call_oi_ratio=1.2,
        call_wall_proxy=370.0,
        call_wall_broker=4111.11,
        put_wall_proxy=350.0,
        put_wall_broker=3888.89,
        gamma_flip_proxy=360.0,
        gamma_flip_broker=4000.0,
        top_gex_magnet_proxy=370.0,
        top_gex_magnet_broker=4111.11,
        reference_symbol="GCG27.CMX",
        reference_asof_utc="2026-12-02T15:55:00+00:00",
        proxy_asof_utc="2026-12-02T15:55:00+00:00",
        reference_age_minutes=4.0,
        proxy_age_minutes=4.0,
        calibration_method="GLD_TO_GC_FUTURES_EQUIVALENT",
    )

    alerts = evaluate_swing_alerts(summary, flip_proximity_pct=0.1)
    assert alerts
    assert "GCG27.CMX futures-equivalent reference" in alerts[0].message
    assert "XAUUSD spot" not in alerts[0].message

    brief = format_daily_swing_brief(summary, alerts)
    assert "GC futures-equivalent ref" in brief
    assert "NOT COMEX GC options GEX and not XAUUSD spot levels" in brief
    assert "GCG27.CMX" in brief
    assert "Broker Spot Ref" not in brief

def test_cme_csv_translation_requires_explicit_basis(tmp_path: Path):
    from ingest.cme_gold_fetcher import load_cme_gold_options_csv

    csv_file = tmp_path / "cme.csv"
    pd.DataFrame(
        [{"strike": 2000.0, "option_type": "CALL", "open_interest": 100, "gamma": 0.01, "gc_front_price": 2010.0}]
    ).to_csv(csv_file, index=False)

    uncalibrated = load_cme_gold_options_csv(csv_file)
    assert pd.isna(uncalibrated["xau_strike"].iloc[0])
    assert pd.isna(uncalibrated["cme_gex_usd"].iloc[0])
    assert uncalibrated["xau_translation_status"].iloc[0] == "UNAVAILABLE_NO_GC_XAU_BASIS"

    calibrated = load_cme_gold_options_csv(csv_file, gc_minus_xau_basis=10.0)
    assert calibrated["xau_strike"].iloc[0] == pytest.approx(1990.0)
    assert calibrated["cme_gex_usd"].iloc[0] > 0

def test_current_enrichment_refuses_prior_snapshot_when_latest_oi_is_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    import enrich.greeks_and_gex as gex_mod

    db_file = tmp_path / "legacy_fallback.duckdb"
    now = pd.Timestamp.now(tz="UTC")
    prior = _sample_raw_chain_df(oi_call=500, oi_put=900, spot=332.75)
    prior["snapshot_date"] = "2026-11-30"
    prior["underlying_asof_utc"] = now - timedelta(hours=2)
    prior["chain_fetched_at_utc"] = now - timedelta(hours=1)
    latest_zero = prior.copy()
    latest_zero["snapshot_date"] = "2026-12-01"
    latest_zero["openInterest"] = 0
    latest_zero["underlying_asof_utc"] = now - timedelta(minutes=30)
    latest_zero["chain_fetched_at_utc"] = now - timedelta(minutes=10)

    monkeypatch.setattr(
        gex_mod,
        "SWING_INSTRUMENTS",
        {"XAUUSD": {"primary_proxy": "GLD"}},
    )

    con = duckdb.connect(str(db_file))
    try:
        con.execute(
            """
            CREATE TABLE raw_option_chains (
                snapshot_date VARCHAR,
                symbol VARCHAR,
                proxy_symbol VARCHAR,
                option_type VARCHAR,
                expiry VARCHAR,
                strike DOUBLE,
                spot_price DOUBLE,
                openInterest DOUBLE,
                volume DOUBLE,
                impliedVolatility DOUBLE,
                underlying_asof_utc TIMESTAMPTZ,
                chain_fetched_at_utc TIMESTAMPTZ
            )
            """
        )
        con.register("prior_rows", prior)
        con.register("latest_rows", latest_zero)
        con.execute("INSERT INTO raw_option_chains SELECT * FROM prior_rows")
        con.execute("INSERT INTO raw_option_chains SELECT * FROM latest_rows")
    finally:
        con.close()

    with pytest.raises(DataQualityError, match="will not be substituted"):
        gex_mod.run_enrichment_for_latest_snapshot(db_path=db_file)



