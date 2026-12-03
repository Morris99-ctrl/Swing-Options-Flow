

from __future__ import annotations
from enrich.run_manifest import append_run_manifest, build_enrichment_run_record

from datetime import datetime, timezone
import math
from pathlib import Path
from typing import Any
import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

from config.settings import (
    MAX_CHAIN_AGE_HOURS,
    MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    SWING_INSTRUMENTS,
)

import os
import uuid

import logging
from enrich.data_quality import DataQualityError, validate_option_chain_df, validate_strike_gex_df

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
GEX_PROFILES_DIR = BASE_DIR / "data" / "processed" / "gex_profiles"
DUCKDB_PATH = BASE_DIR / "data" / "processed" / "options_flow.duckdb"


def _bs_gamma(spot: float, strike: float, t_years: float, iv: float, rate: float = 0.045) -> float:
    """Computes Black-Scholes option gamma for a single contract."""
    if spot <= 0.0 or strike <= 0.0 or t_years <= 0.0 or iv <= 0.0:
        return 0.0
    sqrt_t = math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * iv * iv) * t_years) / (iv * sqrt_t)
    return float(norm.pdf(d1) / (spot * iv * sqrt_t))


def _get_proxy_symbol(target_symbol: str, cfg: Any) -> str:
    """Extracts the primary option proxy symbol (`GLD`, `QQQ`) from a config dict or dataclass."""
    if isinstance(cfg, dict):
        return str(cfg.get("primary_proxy") or cfg.get("proxy") or target_symbol)
    val = getattr(cfg, "primary_proxy", None) or getattr(cfg, "proxy", None)
    return str(val) if val else str(target_symbol)


def _symbol_candidates(target_symbol: str, proxy_symbol: str) -> list[str]:
    """Returns candidate symbol values stored in `raw_option_chains`."""
    out: list[str] = []
    for sym in (target_symbol, proxy_symbol):
        if sym and str(sym) not in out:
            out.append(str(sym))
    return out


def _sum_open_interest(df: pd.DataFrame) -> float:
    """Safely sums open interest across `"openInterest"` or `"open_interest"`."""
    if df.empty:
        return 0.0
    oi_col = (
        "openInterest"
        if "openInterest" in df.columns
        else ("open_interest" if "open_interest" in df.columns else None)
    )
    if oi_col is None:
        return 0.0
    return float(pd.to_numeric(df[oi_col], errors="coerce").fillna(0.0).sum())


def resolve_non_zero_oi_snapshot(
    con: duckdb.DuckDBPyConnection,
    symbols: list[str],
    latest_snapshot_date: str,
) -> tuple[str, pd.DataFrame]:
    """
    Returns (effective_snapshot_date, contracts_df) from `raw_option_chains`.
    If `latest_snapshot_date` has zero total open interest, falls back to the
    most recent earlier snapshot_date with positive open interest.
    """
    placeholders = ", ".join(["?"] * len(symbols))

    latest_df = con.execute(
        f"""
        SELECT *
        FROM raw_option_chains
        WHERE symbol IN ({placeholders}) AND CAST(snapshot_date AS VARCHAR) = ?
        """,
        [*symbols, str(latest_snapshot_date)],
    ).fetchdf()

    if not latest_df.empty and _sum_open_interest(latest_df) > 0:
        return str(latest_snapshot_date), latest_df

    prior_dates = con.execute(
        f"""
        SELECT DISTINCT CAST(snapshot_date AS VARCHAR) AS snap_str
        FROM raw_option_chains
        WHERE symbol IN ({placeholders}) AND CAST(snapshot_date AS VARCHAR) < ?
        ORDER BY snap_str DESC
        """,
        [*symbols, str(latest_snapshot_date)],
    ).fetchall()

    for (cand_date,) in prior_dates:
        cand_df = con.execute(
            f"""
            SELECT *
            FROM raw_option_chains
            WHERE symbol IN ({placeholders}) AND CAST(snapshot_date AS VARCHAR) = ?
            """,
            [*symbols, str(cand_date)],
        ).fetchdf()
        if not cand_df.empty and _sum_open_interest(cand_df) > 0:
            print(
                f"[INFO] Snapshot {latest_snapshot_date} for {symbols} had 0 OI; "
                f"falling back to non-zero OI snapshot {cand_date}."
            )
            return str(cand_date), cand_df

    return str(latest_snapshot_date), latest_df


def _infer_spot_price(contracts_df: pd.DataFrame, proxy_symbol: str) -> float:
    """Return a real underlying reference from the chain; never infer spot from strikes."""
    for col in ("spot_price", "underlying_price", "proxy_spot", "spot"):
        if col in contracts_df.columns:
            values = pd.to_numeric(contracts_df[col], errors="coerce")
            values = values[values.notna() & np.isfinite(values) & (values > 0)]
            if not values.empty:
                return float(values.iloc[0])
    raise ValueError(
        f"Missing valid underlying spot for {proxy_symbol}; refusing to infer it from option strikes or defaults."
    )


def enrich_chain_df(
    chain_df: pd.DataFrame,
    spot_price: float | None = None,
    snapshot_date: str | None = None,
    proxy_symbol: str = "GLD",
    risk_free_rate: float = 0.045,
) -> pd.DataFrame:
    """
    Contract-level enrichment routine expected by downstream modules (`backtest/swing_backtest.py`, etc.).
    Normalizes camelCase/snake_case columns, computes DTE, IV, Black-Scholes gamma,
    and per-contract dollar GEX (`signed_gex`, `call_gex`, `put_gex`).
    """
    if chain_df is None or chain_df.empty:
        return pd.DataFrame()

    df = chain_df.copy()
    if snapshot_date is not None:
        snap_str = str(snapshot_date)
    elif "snapshot_date" in df.columns and not df["snapshot_date"].dropna().empty:
        snap_str = str(df["snapshot_date"].dropna().iloc[0])
    else:
        raise ValueError("snapshot_date is required; no synthetic historical date is permitted.")

    if spot_price is not None and float(spot_price) > 0:
        spot = float(spot_price)
    else:
        spot = _infer_spot_price(df, proxy_symbol)

    if "spot_price" not in df.columns:
        df["spot_price"] = spot
    else:
        existing_spot = pd.to_numeric(df["spot_price"], errors="coerce")
        df["spot_price"] = np.where(existing_spot.notna() & (existing_spot > 0), existing_spot, spot)

    df["strike"] = pd.to_numeric(df.get("strike", np.nan), errors="coerce")
    oi_col = "openInterest" if "openInterest" in df.columns else "open_interest"
    df["oi_clean"] = pd.to_numeric(df.get(oi_col, 0.0), errors="coerce").fillna(0.0)
    df["open_interest"] = df["oi_clean"]
    df["volume"] = pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0)

    if "gamma" in df.columns:
        existing_gamma = pd.to_numeric(df["gamma"], errors="coerce")
    else:
        existing_gamma = pd.Series(np.nan, index=df.index)

    iv_col = next(
        (c for c in ("impliedVolatility", "implied_volatility", "iv") if c in df.columns),
        None,
    )
    if iv_col is None:
        iv_series = pd.Series(np.nan, index=df.index, dtype=float)
    else:
        iv_series = pd.to_numeric(df[iv_col], errors="coerce")
        if not iv_series.dropna().empty and float(iv_series.dropna().median()) > 3.0:
            iv_series = iv_series / 100.0

    invalid_iv = iv_series.isna() | (~np.isfinite(iv_series)) | (iv_series <= 0) | (iv_series > 3.0)
    positive_oi_missing_iv = (df["oi_clean"] > 0) & invalid_iv
    positive_oi_missing_gamma = positive_oi_missing_iv & (
        existing_gamma.isna() | (~np.isfinite(existing_gamma)) | (existing_gamma <= 0)
    )
    if positive_oi_missing_gamma.any():
        raise ValueError(
            f"Cannot calculate GEX: {int(positive_oi_missing_gamma.sum())} positive-OI contracts "
            "have neither valid implied volatility nor supplied gamma."
        )
    df["iv_clean"] = iv_series.where(~invalid_iv, np.nan)

    if "dte" in df.columns:
        dte_series = pd.to_numeric(df["dte"], errors="coerce")
    else:
        exp_col = "expiry" if "expiry" in df.columns else ("expiration" if "expiration" in df.columns else None)
        if exp_col is None:
            raise ValueError("Missing DTE/expiration input; refusing to substitute a default tenor.")
        ref_dt = pd.to_datetime(snap_str, errors="coerce")
        if pd.isna(ref_dt):
            raise ValueError(f"Invalid snapshot_date for DTE calculation: {snap_str!r}")
        exp_dt = pd.to_datetime(df[exp_col], errors="coerce")
        dte_series = (exp_dt - ref_dt).dt.days

    invalid_dte = dte_series.isna() | (~np.isfinite(dte_series)) | (dte_series <= 0)
    if invalid_dte.any():
        raise ValueError(f"Cannot calculate GEX: {int(invalid_dte.sum())} contracts have invalid/non-positive DTE.")
    df["dte"] = dte_series.astype(float)
    t_years = df["dte"] / 365.0

    computed_gamma = pd.Series(
        [
            _bs_gamma(float(s), float(k), float(t), float(v), risk_free_rate)
            if (pd.notna(s) and s > 0 and pd.notna(k) and k > 0 and pd.notna(t) and t > 0 and pd.notna(v) and v > 0)
            else 0.0
            for s, k, t, v in zip(df["spot_price"], df["strike"], t_years, df["iv_clean"])
        ],
        index=df.index,
    )
    df["gamma"] = np.where(
        existing_gamma.notna() & (existing_gamma > 0),
        existing_gamma,
        computed_gamma,
    )

    opt_type = df.get("option_type", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
    is_call = opt_type.isin({"CALL", "C"})
    is_put = opt_type.isin({"PUT", "P"})

    # Dollar GEX per 1% move: Gamma * OI * 100 * Spot^2 * 0.01 (Calls = +GEX, Puts = -GEX)
    raw_gex_1pct = df["gamma"] * df["oi_clean"] * 100.0 * (df["spot_price"] ** 2) * 0.01
    df["call_gex"] = np.where(is_call, raw_gex_1pct, 0.0)
    df["put_gex"] = np.where(is_put, -raw_gex_1pct, 0.0)
    df["signed_gex"] = df["call_gex"] + df["put_gex"]
    df["snapshot_date"] = snap_str
    return df


def aggregate_strike_gex(
    enriched_df: pd.DataFrame,
    proxy_symbol: str = "GLD",
    snapshot_date: str | None = None,
) -> pd.DataFrame:
    """
    Aggregates contract-level enriched rows into a strike-level GEX and OI DataFrame.
    """
    if enriched_df is None or enriched_df.empty:
        return pd.DataFrame(
            columns=[
                "strike",
                "call_oi",
                "put_oi",
                "total_oi",
                "call_gex",
                "put_gex",
                "net_gex",
                "spot_price",
                "proxy_spot",
                "snapshot_date",
            ]
        )

    df = enriched_df.copy()
    snap_str = str(
        snapshot_date
        or (
            df["snapshot_date"].iloc[0]
            if "snapshot_date" in df.columns and not df["snapshot_date"].dropna().empty
            else "2026-11-29"
        )
    )
    spot = _infer_spot_price(df, proxy_symbol)

    if "signed_gex" not in df.columns:
        df = enrich_chain_df(df, spot_price=spot, snapshot_date=snap_str, proxy_symbol=proxy_symbol)

    df["strike"] = pd.to_numeric(df.get("strike", np.nan), errors="coerce")
    oi_col = (
        "open_interest"
        if "open_interest" in df.columns
        else ("openInterest" if "openInterest" in df.columns else None)
    )
    oi_series = pd.to_numeric(df[oi_col], errors="coerce").fillna(0.0) if oi_col else pd.Series(0.0, index=df.index)

    opt_type = df.get("option_type", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
    is_call = opt_type.isin({"CALL", "C"})
    is_put = opt_type.isin({"PUT", "P"})

    df["_call_oi"] = np.where(is_call, oi_series, 0.0)
    df["_put_oi"] = np.where(is_put, oi_series, 0.0)
    df["_call_gex"] = pd.to_numeric(df.get("call_gex", 0.0), errors="coerce").fillna(0.0)
    df["_put_gex"] = pd.to_numeric(df.get("put_gex", 0.0), errors="coerce").fillna(0.0)
    df["_net_gex"] = pd.to_numeric(df.get("signed_gex", df.get("net_gex", 0.0)), errors="coerce").fillna(0.0)

    valid = df[df["strike"].notna() & (df["strike"] > 0)]
    if valid.empty:
        return pd.DataFrame()

    grouped = (
        valid.groupby("strike", as_index=False)
        .agg(
            call_oi=("_call_oi", "sum"),
            put_oi=("_put_oi", "sum"),
            call_gex=("_call_gex", "sum"),
            put_gex=("_put_gex", "sum"),
            net_gex=("_net_gex", "sum"),
        )
        .sort_values("strike")
        .reset_index(drop=True)
    )

    grouped["call_oi"] = grouped["call_oi"].round().astype(int)
    grouped["put_oi"] = grouped["put_oi"].round().astype(int)
    grouped["total_oi"] = grouped["call_oi"] + grouped["put_oi"]
    grouped["spot_price"] = float(spot)
    grouped["proxy_spot"] = float(spot)
    grouped["snapshot_date"] = snap_str
    return grouped

def enrich_contracts_to_strike_gex(
    contracts_df: pd.DataFrame,
    proxy_symbol: str,
    snapshot_date: str,
    risk_free_rate: float = 0.045,
    requested_snapshot_date: str | None = None,
    strict_quality: bool = False,
) -> pd.DataFrame:
    """Enriches raw contracts, validates input/output quality, and aggregates into strike-level GEX."""
    req_date = str(requested_snapshot_date or snapshot_date)
    chain_report = validate_option_chain_df(contracts_df, strict=strict_quality)
    for warn in chain_report.warnings:
        logger.warning("[%s | snap=%s (req=%s)] chain quality warning: %s", proxy_symbol, snapshot_date, req_date, warn)

    if contracts_df is None or contracts_df.empty or not chain_report.is_valid:
        return pd.DataFrame(
            columns=[
                "strike",
                "call_oi",
                "put_oi",
                "total_oi",
                "call_gex",
                "put_gex",
                "net_gex",
                "spot_price",
                "proxy_spot",
                "snapshot_date",
                "requested_snapshot_date",
                "is_fallback_snapshot",
            ]
        )

    enriched = enrich_chain_df(
        chain_df=contracts_df,
        spot_price=None,
        snapshot_date=snapshot_date,
        proxy_symbol=proxy_symbol,
        risk_free_rate=risk_free_rate,
    )
    strike_gex = aggregate_strike_gex(
        enriched_df=enriched,
        proxy_symbol=proxy_symbol,
        snapshot_date=snapshot_date,
    )
    strike_gex["requested_snapshot_date"] = req_date
    strike_gex["is_fallback_snapshot"] = str(snapshot_date) != req_date

    gex_report = validate_strike_gex_df(strike_gex, strict=strict_quality)
    for warn in gex_report.warnings:
        logger.warning("[%s | snap=%s] strike_gex warning: %s", proxy_symbol, snapshot_date, warn)

    return strike_gex

def _save_strike_gex_parquet(strike_gex: pd.DataFrame, snapshot_date: str, target_symbol: str) -> None:
    """Atomically writes strike_gex.parquet under data/processed/gex_profiles/."""
    if strike_gex.empty:
        return
    out_dir = GEX_PROFILES_DIR / f"snapshot_date={snapshot_date}" / f"symbol={target_symbol}"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / "strike_gex.parquet"
    tmp_path = out_dir / f".strike_gex.{uuid.uuid4().hex}.tmp.parquet"
    try:
        strike_gex.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, final_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def run_enrichment_for_latest_snapshot(db_path: Path = DUCKDB_PATH) -> dict[str, pd.DataFrame]:
    """
    Reads the latest `raw_option_chains` snapshot from DuckDB. If that snapshot
    has zero OI, stale timestamps, or missing source metadata, no prior snapshot is
    substituted for current levels. Valid profiles are persisted and audited.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB database not found at {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
        if "raw_option_chains" not in tables:
            raise FileNotFoundError("Table `raw_option_chains` not found in DuckDB.")

        raw_columns = {row[0] for row in con.execute("DESCRIBE raw_option_chains").fetchall()}
        required_metadata = {"underlying_asof_utc", "chain_fetched_at_utc"}
        missing_metadata = sorted(required_metadata - raw_columns)
        if missing_metadata:
            message = (
                "Refusing legacy/unverified option data: raw_option_chains lacks source timestamp columns "
                f"{missing_metadata}. Refresh option chains to create timestamped snapshots."
            )
            logger.error(message)
            raise DataQualityError(message)

        results: dict[str, pd.DataFrame] = {}
        for target_symbol, cfg in SWING_INSTRUMENTS.items():
            proxy_symbol = _get_proxy_symbol(target_symbol, cfg)
            candidates = _symbol_candidates(target_symbol, proxy_symbol)
            placeholders = ", ".join(["?"] * len(candidates))

            latest_row = con.execute(
                f"""
                SELECT MAX(CAST(snapshot_date AS VARCHAR))
                FROM raw_option_chains
                WHERE symbol IN ({placeholders})
                """,
                candidates,
            ).fetchone()
            latest_date = latest_row[0] if latest_row and latest_row[0] else None
            if not latest_date:
                continue

            requested_date_str = str(latest_date)
            eff_date, contracts_df = resolve_non_zero_oi_snapshot(
                con=con,
                symbols=candidates,
                latest_snapshot_date=requested_date_str,
            )
            if str(eff_date) != requested_date_str:
                raise DataQualityError(
                    f"[{target_symbol}] Latest snapshot {requested_date_str} has zero OI. "
                    f"Prior snapshot {eff_date} will not be substituted for current levels; refresh the chain."
                )
            if contracts_df.empty:
                logger.error("[%s] No contracts available after OI snapshot resolution; refusing profile.", target_symbol)
                continue

            underlying_times = pd.to_datetime(contracts_df["underlying_asof_utc"], errors="coerce", utc=True)
            chain_times = pd.to_datetime(contracts_df["chain_fetched_at_utc"], errors="coerce", utc=True)
            if underlying_times.isna().any() or chain_times.isna().any():
                logger.error("[%s] Snapshot lacks valid source timestamps; refusing profile.", target_symbol)
                continue
            now_utc = pd.Timestamp.now(tz="UTC")
            underlying_age = (now_utc - underlying_times.min()).total_seconds() / 3600.0
            chain_age = (now_utc - chain_times.min()).total_seconds() / 3600.0
            underlying_future_age = (now_utc - underlying_times.max()).total_seconds() / 3600.0
            chain_future_age = (now_utc - chain_times.max()).total_seconds() / 3600.0
            future_limit_hours = MAX_FUTURE_TIMESTAMP_SKEW_MINUTES / 60.0
            if underlying_future_age < -future_limit_hours or chain_future_age < -future_limit_hours:
                logger.error("[%s] Snapshot contains a source timestamp in the future; refusing profile.", target_symbol)
                continue
            if underlying_age > MAX_CHAIN_AGE_HOURS or chain_age > MAX_CHAIN_AGE_HOURS:
                logger.error(
                    "[%s] Snapshot is stale (underlying %.1fh, chain %.1fh; limit %.1fh); refusing profile.",
                    target_symbol, underlying_age, chain_age, MAX_CHAIN_AGE_HOURS,
                )
                continue

            strike_gex = enrich_contracts_to_strike_gex(
                contracts_df=contracts_df,
                proxy_symbol=proxy_symbol,
                snapshot_date=eff_date,
                requested_snapshot_date=requested_date_str,
                strict_quality=True,
            )
            # Preserve source times and quote coverage through aggregation for
            # dashboard display and the enrichment audit trail.
            strike_gex["underlying_asof_utc"] = underlying_times.min().isoformat()
            strike_gex["chain_fetched_at_utc"] = chain_times.max().isoformat()

            oi_values = pd.to_numeric(
                contracts_df.get("open_interest", contracts_df.get("openInterest", 0.0)),
                errors="coerce",
            ).fillna(0.0).clip(lower=0.0)
            total_snapshot_oi = float(oi_values.sum())
            if "quote_is_valid" in contracts_df.columns and total_snapshot_oi > 0:
                valid_quote_mask = contracts_df["quote_is_valid"].fillna(False).astype(bool)
                quote_oi = float(oi_values[valid_quote_mask].sum())
                quote_coverage_pct = 100.0 * quote_oi / total_snapshot_oi
            else:
                quote_coverage_pct = 0.0
            strike_gex["quote_oi_coverage_pct"] = quote_coverage_pct

            quality_warnings = [
                "Provider does not expose dependable per-contract bid/ask quote-update timestamps; "
                "chain_fetched_at_utc is the local download time, not a provider quote timestamp."
            ]
            if quote_coverage_pct < 80.0:
                quality_warnings.append(
                    f"Only {quote_coverage_pct:.1f}% of snapshot open interest has a valid bid-ask quote."
                )

            _save_strike_gex_parquet(strike_gex, requested_date_str, target_symbol)
            results[target_symbol] = strike_gex

            run_record = build_enrichment_run_record(
                target_symbol=target_symbol,
                proxy_symbol=proxy_symbol,
                requested_snapshot_date=requested_date_str,
                effective_snapshot_date=str(eff_date),
                strike_gex=strike_gex,
                quality_warnings=quality_warnings,
            )
            append_run_manifest(run_record)

        return results
    finally:
        con.close()