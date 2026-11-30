

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent.parent
CME_DIR = BASE_DIR / "data" / "raw" / "cme_gold"


@dataclass
class GoldBasisSnapshot:
    gc_front_price: float | None
    gld_price: float | None
    xau_spot_est: float
    gc_minus_xau_basis: float
    gld_to_xau_ratio: float


def get_live_gold_basis(
    broker_xau_spot: float | None = None,
    manual_gc_minus_xau_basis: float | None = None,
) -> GoldBasisSnapshot:
    """
    Fetches latest `GC=F` and `GLD` prices and computes a clean futures-to-spot basis
    so roll/carry drift doesn't skew strike translation.
    """
    gc_px: float | None = None
    gld_px: float | None = None

    try:
        gc_hist = yf.Ticker("GC=F").history(period="5d", interval="1d")
        if not gc_hist.empty and "Close" in gc_hist and not gc_hist["Close"].dropna().empty:
            gc_px = float(gc_hist["Close"].dropna().iloc[-1])
    except Exception:
        gc_px = None

    try:
        gld_hist = yf.Ticker("GLD").history(period="5d", interval="1d")
        if not gld_hist.empty and "Close" in gld_hist and not gld_hist["Close"].dropna().empty:
            gld_px = float(gld_hist["Close"].dropna().iloc[-1])
    except Exception:
        gld_px = None

    if manual_gc_minus_xau_basis is not None:
        basis = float(manual_gc_minus_xau_basis)
    elif gc_px is not None and broker_xau_spot is not None:
        basis = round(gc_px - float(broker_xau_spot), 2)
    else:
        basis = 0.0

    if broker_xau_spot is not None:
        xau_spot = float(broker_xau_spot)
    elif gc_px is not None:
        xau_spot = round(gc_px - basis, 2)
    elif gld_px is not None:
        xau_spot = round(gld_px * 11.05, 2)
    else:
        xau_spot = 0.0

    ratio = round(xau_spot / gld_px, 4) if (gld_px and gld_px > 0 and xau_spot > 0) else 11.05

    return GoldBasisSnapshot(
        gc_front_price=round(gc_px, 2) if gc_px is not None else None,
        gld_price=round(gld_px, 2) if gld_px is not None else None,
        xau_spot_est=xau_spot,
        gc_minus_xau_basis=basis,
        gld_to_xau_ratio=ratio,
    )


def load_cme_gold_options_csv(csv_path: Path, gc_minus_xau_basis: float = 0.0) -> pd.DataFrame:
    """
    Loads a COMEX `GC` / `OG` options settlement/OI CSV with columns:
    `strike, option_type, open_interest, gamma` (and optional `volume`, `iv`).
    Translates `GC` futures strikes to `XAUUSD` spot equivalents by subtracting `gc_minus_xau_basis`.
    """
    if not csv_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    required = {"strike", "option_type", "open_interest"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    out = df.copy()
    out["gc_strike"] = pd.to_numeric(out["strike"], errors="coerce")
    out["xau_strike"] = (out["gc_strike"] - float(gc_minus_xau_basis)).round(2)
    out["option_type"] = out["option_type"].astype(str).str.upper().str.strip()
    out["open_interest"] = pd.to_numeric(out["open_interest"], errors="coerce").fillna(0.0)

    if "gamma" in out.columns and "gc_front_price" in out.columns:
        gc_p = pd.to_numeric(out["gc_front_price"], errors="coerce").fillna(0.0)
        g_val = pd.to_numeric(out["gamma"], errors="coerce").fillna(0.0)
        sign = out["option_type"].map({"CALL": 1.0, "PUT": -1.0}).fillna(0.0)
        # 100 oz per COMEX contract * Gamma * Spot^2 * 0.01 (1% move)
        out["cme_gex_usd"] = sign * g_val * out["open_interest"] * 100.0 * (gc_p ** 2) * 0.01
    else:
        out["cme_gex_usd"] = 0.0

    return out

