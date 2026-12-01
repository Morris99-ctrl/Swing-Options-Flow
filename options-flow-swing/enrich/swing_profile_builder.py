

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

from enrich.gold_flow_enrichment import (
    SkewRegime,
    attach_oi_deltas_from_duckdb,
    estimate_25d_skew_and_swing_gex,
)
from enrich.greeks_and_gex import enrich_chain_df

BASE_DIR = Path(__file__).resolve().parent.parent
DUCKDB_PATH = BASE_DIR / "data" / "processed" / "options_flow.duckdb"


@dataclass
class EnrichedStrikeBundle:
    strike_df: pd.DataFrame
    skew: SkewRegime
    total_swing_gex_m: float


def build_enriched_strike_profile(
    strike_gex: pd.DataFrame,
    target_symbol: str,
    proxy_symbol: str,
    proxy_spot: float,
    snapshot_date: str | None = None,
    db_path: Path = DUCKDB_PATH,
) -> EnrichedStrikeBundle:
    """
    Merges DTE-weighted swing GEX, daily ΔOI, fresh-flow flags, and 25d-style skew
    onto the existing strike-level GEX DataFrame.
    """
    out = strike_gex.copy()
    if out.empty:
        return EnrichedStrikeBundle(
            strike_df=out,
            skew=SkewRegime(rr_25d=None, call_iv_mean=None, put_iv_mean=None, label="NEUTRAL_SKEW"),
            total_swing_gex_m=0.0,
        )

    out["strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out["net_gex"] = pd.to_numeric(out.get("net_gex", 0.0), errors="coerce").fillna(0.0)
    out["call_oi"] = pd.to_numeric(out.get("call_oi", 0.0), errors="coerce").fillna(0.0)
    out["put_oi"] = pd.to_numeric(out.get("put_oi", 0.0), errors="coerce").fillna(0.0)
    out["total_oi"] = pd.to_numeric(out.get("total_oi", out["call_oi"] + out["put_oi"]), errors="coerce").fillna(0.0)

    # Default columns if contract-level enrichment isn't available yet
    out["swing_gex"] = out["net_gex"]
    out["delta_call_oi"] = 0.0
    out["delta_put_oi"] = 0.0
    out["net_delta_oi"] = 0.0
    out["has_fresh_flow"] = False

    skew = SkewRegime(rr_25d=None, call_iv_mean=None, put_iv_mean=None, label="NEUTRAL_SKEW")

    if db_path.exists():
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            tables = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
            if "option_contracts" in tables:
                snap = snapshot_date
                if not snap:
                    res = con.execute(
                        "SELECT MAX(snapshot_date) FROM option_contracts WHERE symbol = ?",
                        [proxy_symbol],
                    ).fetchone()
                    snap = res[0] if res and res[0] else None

                if snap:
                    contracts = con.execute(
                        """
                        SELECT *
                        FROM option_contracts
                        WHERE symbol = ? AND snapshot_date = ?
                        """,
                        [proxy_symbol, str(snap)],
                    ).fetchdf()

                    if not contracts.empty:
                        contracts_enriched = enrich_chain_df(
                            chain_df=contracts,
                            spot_price=float(proxy_spot),
                            snapshot_date=str(snap),
                            proxy_symbol=proxy_symbol,
                        )
                        contracts_with_doi = attach_oi_deltas_from_duckdb(
                            current_contracts=contracts_enriched,
                            snapshot_date=str(snap),
                            symbol=proxy_symbol,
                            db_path=db_path,
                        )
                        strike_extra, skew = estimate_25d_skew_and_swing_gex(
                            contracts_df=contracts_with_doi,
                            spot=float(proxy_spot),
                        )
                        strike_extra["strike"] = pd.to_numeric(strike_extra["strike"], errors="coerce")

                        out = out.drop(
                            columns=["swing_gex", "delta_call_oi", "delta_put_oi", "net_delta_oi", "has_fresh_flow"],
                            errors="ignore",
                        ).merge(strike_extra, on="strike", how="left")

                        out["swing_gex"] = pd.to_numeric(out["swing_gex"], errors="coerce").fillna(out["net_gex"])
                        out["delta_call_oi"] = pd.to_numeric(out["delta_call_oi"], errors="coerce").fillna(0.0)
                        out["delta_put_oi"] = pd.to_numeric(out["delta_put_oi"], errors="coerce").fillna(0.0)
                        out["net_delta_oi"] = pd.to_numeric(out["net_delta_oi"], errors="coerce").fillna(0.0)
                        out["has_fresh_flow"] = out["has_fresh_flow"].fillna(False).astype(bool)
        finally:
            con.close()

    total_swing_gex_m = round(float(out["swing_gex"].sum()) / 1e6, 2)
    return EnrichedStrikeBundle(
        strike_df=out,
        skew=skew,
        total_swing_gex_m=total_swing_gex_m,
    )
