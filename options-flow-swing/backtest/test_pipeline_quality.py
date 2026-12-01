
from __future__ import annotations

from pathlib import Path
import duckdb
import pandas as pd
import pytest

from enrich.data_quality import DataQualityError, validate_option_chain_df, validate_strike_gex_df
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


def test_save_contracts_creates_option_contracts_table(tmp_path: Path):
    from ingest.chain_fetcher import save_contracts_to_storage

    db_file = tmp_path / "flow.duckdb"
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
            }
        ]
    )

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


def test_paper_trade_rejects_invalid_directional_levels():
    from backtest.paper_journal import open_paper_trade
    from signals.swing_levels import SwingLevelSummary

    summary = SwingLevelSummary(
        target_symbol="XAUUSD",
        proxy_symbol="GLD",
        snapshot_date="2026-11-30",
        proxy_spot=332.75,
        broker_spot_est=3675.0,
        conversion_ratio=11.046,
        total_net_gex_m=1.0,
        regime="POSITIVE_GAMMA (Range / Mean Reversion)",
        put_call_oi_ratio=0.8,
        call_wall_proxy=335.0,
        call_wall_broker=3700.0,
        put_wall_proxy=330.0,
        put_wall_broker=3645.0,
        gamma_flip_proxy=None,
        gamma_flip_broker=None,
        top_gex_magnet_proxy=335.0,
        top_gex_magnet_broker=3700.0,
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
    
        