
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DUCKDB_PATH = BASE_DIR / "data" / "processed" / "options_flow.duckdb"


@dataclass
class SkewRegime:
    rr_25d: float | None          # IV_25d_Call - IV_25d_Put (positive => call skew / upside squeeze risk)
    call_iv_mean: float | None
    put_iv_mean: float | None
    label: str                    # "CALL_SKEW_SQUEEZE", "PUT_SKEW_HEDGING", or "NEUTRAL_SKEW"


def compute_dte_decay_weights(dte: pd.Series, half_life_days: float = 10.0) -> pd.Series:
    """
    Weights near-term / swing-horizon expirations higher than distant LEAPS.
    dte <= 0 gets 1.0; a contract at `half_life_days` gets 0.5 weight.
    """
    dte_clean = pd.to_numeric(dte, errors="coerce").fillna(30.0).clip(lower=0.0)
    lam = math.log(2.0) / max(half_life_days, 1.0)
    return np.exp(-lam * dte_clean)


def attach_oi_deltas_from_duckdb(
    current_contracts: pd.DataFrame,
    snapshot_date: str,
    symbol: str,
    db_path: Path = DUCKDB_PATH,
) -> pd.DataFrame:
    """
    Computes daily ΔOI (change vs. prior snapshot date) per (option_type, strike, expiration)
    and flags fresh institutional positioning (positive ΔOI + volume >= 0.5 * OI).
    """
    df = current_contracts.copy()
    if df.empty or not db_path.exists():
        df["prev_oi"] = 0.0
        df["delta_oi"] = 0.0
        df["delta_oi_pct"] = 0.0
        df["fresh_flow_flag"] = False
        return df

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        prev_dates = con.execute(
            """
            SELECT DISTINCT snapshot_date
            FROM option_contracts
            WHERE symbol = ? AND snapshot_date < ?
            ORDER BY snapshot_date DESC
            LIMIT 1
            """,
            [symbol, snapshot_date],
        ).fetchall()

        if not prev_dates:
            df["prev_oi"] = 0.0
            df["delta_oi"] = 0.0
            df["delta_oi_pct"] = 0.0
            df["fresh_flow_flag"] = False
            return df

        prev_date = prev_dates[0][0]
        prev_df = con.execute(
            """
            SELECT option_type, strike, expiration, SUM(COALESCE(open_interest, 0)) AS prev_oi
            FROM option_contracts
            WHERE symbol = ? AND snapshot_date = ?
            GROUP BY option_type, strike, expiration
            """,
            [symbol, prev_date],
        ).fetchdf()
    finally:
        con.close()

    if prev_df.empty:
        df["prev_oi"] = 0.0
        df["delta_oi"] = 0.0
        df["delta_oi_pct"] = 0.0
        df["fresh_flow_flag"] = False
        return df

    merged = df.merge(
        prev_df,
        on=["option_type", "strike", "expiration"],
        how="left",
    )
    merged["prev_oi"] = pd.to_numeric(merged["prev_oi"], errors="coerce").fillna(0.0)
    oi_now = pd.to_numeric(merged.get("open_interest", 0.0), errors="coerce").fillna(0.0)
    vol_now = pd.to_numeric(merged.get("volume", 0.0), errors="coerce").fillna(0.0)

    merged["delta_oi"] = oi_now - merged["prev_oi"]
    merged["delta_oi_pct"] = np.where(
        merged["prev_oi"] > 0,
        (merged["delta_oi"] / merged["prev_oi"]) * 100.0,
        np.where(oi_now > 0, 100.0, 0.0),
    )
    merged["fresh_flow_flag"] = (merged["delta_oi"] > 0) & (vol_now >= 0.5 * oi_now.clip(lower=1.0))
    return merged


def estimate_25d_skew_and_swing_gex(contracts_df: pd.DataFrame, spot: float) -> tuple[pd.DataFrame, SkewRegime]:
    """
    1. Computes DTE-decayed GEX (`swing_gex`) alongside raw `net_gex`.
    2. Aggregates strike-level `delta_call_oi`, `delta_put_oi`, and `fresh_flow_strikes`.
    3. Estimates 25-delta-like risk reversal (~5% OTM calls vs ~5% OTM puts) from impliedVolatility.
    """
    df = contracts_df.copy()
    if "dte" not in df.columns and "expiration" in df.columns:
        exp_dt = pd.to_datetime(df["expiration"], errors="coerce")
        ref_dt = pd.to_datetime(df.get("snapshot_date", pd.Timestamp.utcnow().date()))
        df["dte"] = (exp_dt - ref_dt).dt.days.clip(lower=0)

    df["dte_weight"] = compute_dte_decay_weights(df.get("dte", 21.0), half_life_days=10.0)
    base_gex = pd.to_numeric(df.get("signed_gex", df.get("gex", 0.0)), errors="coerce").fillna(0.0)
    df["swing_gex"] = base_gex * df["dte_weight"]

    # Skew estimate using OTM strikes near ±5% of spot (or delta if present)
    iv_col = "impliedVolatility" if "impliedVolatility" in df.columns else "iv"
    rr_25d: float | None = None
    call_iv_mean: float | None = None
    put_iv_mean: float | None = None
    skew_label = "NEUTRAL_SKEW"

    if iv_col in df.columns and spot > 0:
        valid_iv = df[(pd.to_numeric(df[iv_col], errors="coerce") > 0.01) & (pd.to_numeric(df[iv_col], errors="coerce") < 3.0)]
        calls_otm = valid_iv[
            (valid_iv["option_type"].str.upper() == "CALL")
            & (valid_iv["strike"].between(spot * 1.03, spot * 1.10))
        ]
        puts_otm = valid_iv[
            (valid_iv["option_type"].str.upper() == "PUT")
            & (valid_iv["strike"].between(spot * 0.90, spot * 0.97))
        ]
        if not calls_otm.empty and not puts_otm.empty:
            call_iv_mean = float(pd.to_numeric(calls_otm[iv_col]).mean())
            put_iv_mean = float(pd.to_numeric(puts_otm[iv_col]).mean())
            rr_25d = round(call_iv_mean - put_iv_mean, 4)
            if rr_25d >= 0.025:
                skew_label = "CALL_SKEW_SQUEEZE"
            elif rr_25d <= -0.025:
                skew_label = "PUT_SKEW_HEDGING"

    # Roll up to strike level
    is_call = df["option_type"].str.upper() == "CALL"
    is_put = df["option_type"].str.upper() == "PUT"
    d_oi = pd.to_numeric(df.get("delta_oi", 0.0), errors="coerce").fillna(0.0)

    df["delta_call_oi"] = np.where(is_call, d_oi, 0.0)
    df["delta_put_oi"] = np.where(is_put, d_oi, 0.0)

    strike_extra = (
        df.groupby("strike", as_index=False)
        .agg(
            swing_gex=("swing_gex", "sum"),
            delta_call_oi=("delta_call_oi", "sum"),
            delta_put_oi=("delta_put_oi", "sum"),
            fresh_flow_contracts=("fresh_flow_flag", "sum"),
        )
    )
    strike_extra["net_delta_oi"] = strike_extra["delta_call_oi"] - strike_extra["delta_put_oi"]
    strike_extra["has_fresh_flow"] = strike_extra["fresh_flow_contracts"] > 0

    return strike_extra, SkewRegime(
        rr_25d=rr_25d,
        call_iv_mean=round(call_iv_mean, 4) if call_iv_mean is not None else None,
        put_iv_mean=round(put_iv_mean, 4) if put_iv_mean is not None else None,
        label=skew_label,
    )

    