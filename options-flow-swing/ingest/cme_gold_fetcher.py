from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import GOLD_FUTURES_SYMBOL, MAX_FUTURE_TIMESTAMP_SKEW_MINUTES, MAX_UNDERLYING_AGE_HOURS


@dataclass(frozen=True)
class GoldBasisSnapshot:
    gc_front_price: float | None
    gld_price: float | None
    xau_spot_est: float | None
    gc_minus_xau_basis: float | None
    gld_to_xau_ratio: float | None
    gc_asof_utc: str | None = None
    gld_asof_utc: str | None = None


def _latest_close(ticker_symbol: str) -> tuple[float | None, pd.Timestamp | None]:
    """Return the last daily close only when its bar timestamp is within the freshness limit."""
    try:
        history = yf.Ticker(ticker_symbol).history(period="5d", interval="1d")
        if history.empty or "Close" not in history:
            return None, None
        closes = pd.to_numeric(history["Close"], errors="coerce").dropna()
        if closes.empty:
            return None, None
        price = float(closes.iloc[-1])
        asof = pd.to_datetime(closes.index[-1], errors="coerce", utc=True)
        if not np.isfinite(price) or price <= 0 or pd.isna(asof):
            return None, None

        now = pd.Timestamp.now(tz="UTC")
        age_hours = (now - asof).total_seconds() / 3600.0
        if age_hours < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES / 60.0):
            return None, None
        if age_hours > MAX_UNDERLYING_AGE_HOURS:
            return None, None
        return price, pd.Timestamp(asof)
    except Exception:
        return None, None


def get_live_gold_basis(
    broker_xau_spot: float | None = None,
    manual_gc_minus_xau_basis: float | None = None,
) -> GoldBasisSnapshot:
    """
    Fetch fresh GC and GLD daily references.

    GC futures are not silently treated as spot. An XAU spot estimate is produced
    only from an explicit broker spot or an explicitly supplied manual GC-minus-XAU
    basis. GLD is never multiplied by a hard-coded factor to fabricate spot gold.
    """
    gc_px, gc_asof = _latest_close(GOLD_FUTURES_SYMBOL)
    gld_px, gld_asof = _latest_close("GLD")

    if broker_xau_spot is not None:
        broker_spot = float(broker_xau_spot)
        if not np.isfinite(broker_spot) or broker_spot <= 0:
            raise ValueError("broker_xau_spot must be finite and positive.")
        xau_spot: float | None = broker_spot
        basis = round(gc_px - broker_spot, 2) if gc_px is not None else None
    elif manual_gc_minus_xau_basis is not None:
        basis = float(manual_gc_minus_xau_basis)
        if not np.isfinite(basis):
            raise ValueError("manual_gc_minus_xau_basis must be finite.")
        if gc_px is None:
            xau_spot = None
        else:
            xau_spot = round(gc_px - basis, 2)
    else:
        basis = None
        xau_spot = None

    if xau_spot is not None and xau_spot <= 0:
        raise ValueError("The resulting XAU spot estimate is non-positive; check the supplied basis.")

    ratio = (
        round(xau_spot / gld_px, 4)
        if xau_spot is not None and gld_px is not None and gld_px > 0
        else None
    )

    return GoldBasisSnapshot(
        gc_front_price=round(gc_px, 2) if gc_px is not None else None,
        gld_price=round(gld_px, 2) if gld_px is not None else None,
        xau_spot_est=round(xau_spot, 2) if xau_spot is not None else None,
        gc_minus_xau_basis=basis,
        gld_to_xau_ratio=ratio,
        gc_asof_utc=gc_asof.isoformat() if gc_asof is not None else None,
        gld_asof_utc=gld_asof.isoformat() if gld_asof is not None else None,
    )


def load_cme_gold_options_csv(csv_path: Path, gc_minus_xau_basis: float | None = None) -> pd.DataFrame:
    """
    Load a COMEX GC/OG options settlement/OI CSV.

    Translation into XAUUSD space requires an explicit GC-minus-XAU basis.
    Without that basis, raw futures strikes remain available but no spot strikes
    or spot-space GEX values are fabricated.
    """
    if not csv_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    required = {"strike", "option_type", "open_interest"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = df.copy()
    out["gc_strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out["option_type"] = out["option_type"].astype(str).str.upper().str.strip()
    out["open_interest"] = pd.to_numeric(out["open_interest"], errors="coerce")

    if gc_minus_xau_basis is None:
        out["xau_strike"] = np.nan
        out["cme_gex_usd"] = np.nan
        out["xau_translation_status"] = "UNAVAILABLE_NO_GC_XAU_BASIS"
        return out

    basis = float(gc_minus_xau_basis)
    if not np.isfinite(basis):
        raise ValueError("gc_minus_xau_basis must be finite.")
    out["xau_strike"] = (out["gc_strike"] - basis).round(2)

    if "gamma" in out.columns and "gc_front_price" in out.columns:
        gc_p = pd.to_numeric(out["gc_front_price"], errors="coerce")
        g_val = pd.to_numeric(out["gamma"], errors="coerce")
        oi = out["open_interest"]
        sign = out["option_type"].map({"CALL": 1.0, "C": 1.0, "PUT": -1.0, "P": -1.0})
        valid = (
            gc_p.notna() & (gc_p > 0) & g_val.notna() & (g_val > 0)
            & oi.notna() & (oi >= 0) & sign.notna()
        )
        out["cme_gex_usd"] = np.where(
            valid,
            sign.fillna(0.0) * g_val.fillna(0.0) * oi.fillna(0.0) * 100.0 * (gc_p.fillna(0.0) ** 2) * 0.01,
            np.nan,
        )
    else:
        out["cme_gex_usd"] = np.nan
    out["xau_translation_status"] = "MANUAL_BASIS_APPLIED"
    return out
