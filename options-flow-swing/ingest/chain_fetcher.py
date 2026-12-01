

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import SWING_INSTRUMENTS

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CHAINS_DIR = BASE_DIR / "data" / "raw" / "options_chains"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DUCKDB_PATH = PROCESSED_DIR / "options_flow.duckdb"


def _get_proxy_spot(ticker: yf.Ticker, proxy_symbol: str) -> float:
    """Fetches latest underlying price for a proxy ETF (`GLD`, `QQQ`)."""
    try:
        fast = getattr(ticker, "fast_info", None)
        if fast is not None:
            last_px = fast.get("lastPrice") or fast.get("last_price")
            if last_px and float(last_px) > 0:
                return float(last_px)
    except Exception:
        pass

    try:
        hist = ticker.history(period="5d", interval="1d")
        if not hist.empty and "Close" in hist and not hist["Close"].dropna().empty:
            return float(hist["Close"].dropna().iloc[-1])
    except Exception:
        pass

    return 330.0 if proxy_symbol.upper() == "GLD" else 500.0


def fetch_proxy_chain(
    proxy_symbol: str,
    target_symbol: str,
    snapshot_date: str,
    max_expirations: int = 8,
) -> pd.DataFrame:
    """
    Fetches call and put option chains from `yfinance` for `proxy_symbol` and
    returns a normalized contract DataFrame tagged with `target_symbol` and `proxy_symbol`.
    """
    ticker = yf.Ticker(proxy_symbol)
    spot = _get_proxy_spot(ticker, proxy_symbol)

    try:
        expirations = list(getattr(ticker, "options", []) or [])
    except Exception as exc:
        print(f"[WARN] Failed to fetch expiration dates for {proxy_symbol}: {exc}")
        expirations = []

    if not expirations:
        print(f"[WARN] No option expirations returned for {proxy_symbol} on {snapshot_date}.")
        return pd.DataFrame()

    snap_dt = pd.to_datetime(snapshot_date).date()
    frames: list[pd.DataFrame] = []

    for exp_str in expirations[:max_expirations]:
        try:
            chain = ticker.option_chain(exp_str)
        except Exception as exc:
            print(f"[WARN] Failed to fetch {proxy_symbol} chain for expiry {exp_str}: {exc}")
            continue

        exp_dt = pd.to_datetime(exp_str, errors="coerce")
        dte_val = int((exp_dt.date() - snap_dt).days) if pd.notna(exp_dt) else 21

        for opt_type, leg_df in (("CALL", chain.calls), ("PUT", chain.puts)):
            if leg_df is None or leg_df.empty:
                continue
            part = leg_df.copy()
            part["symbol"] = target_symbol
            part["proxy_symbol"] = proxy_symbol
            part["snapshot_date"] = snapshot_date
            part["expiration"] = str(exp_str)
            part["dte"] = max(dte_val, 0)
            part["option_type"] = opt_type
            part["spot_price"] = float(spot)
            frames.append(part)

    if not frames:
        print(f"[WARN] {proxy_symbol} option chain frames empty on {snapshot_date}.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    combined["strike"] = pd.to_numeric(combined.get("strike", np.nan), errors="coerce")
    combined["open_interest"] = (
        pd.to_numeric(combined.get("openInterest", combined.get("open_interest", 0.0)), errors="coerce")
        .fillna(0.0)
    )
    combined["volume"] = pd.to_numeric(combined.get("volume", 0.0), errors="coerce").fillna(0.0)
    combined["implied_volatility"] = pd.to_numeric(
        combined.get("impliedVolatility", combined.get("implied_volatility", np.nan)),
        errors="coerce",
    )

    total_fetched_oi = float(combined["open_interest"].sum())
    if total_fetched_oi <= 0:
        print(
            f"[WARN] {proxy_symbol} ({target_symbol}) chain returned 0 total OI on {snapshot_date}; "
            f"enrichment will fall back to last non-zero OI snapshot."
        )

    keep_cols = [
        "symbol",
        "proxy_symbol",
        "snapshot_date",
        "expiration",
        "dte",
        "option_type",
        "strike",
        "spot_price",
        "open_interest",
        "volume",
        "implied_volatility",
    ]
    available_cols = [c for c in keep_cols if c in combined.columns]
    return combined[available_cols].dropna(subset=["strike"])


def save_contracts_to_storage(
    contracts_df: pd.DataFrame,
    target_symbol: str,
    db_path: Path = DUCKDB_PATH,
) -> None:
    """Persists chain.parquet to data/raw/options_chains/ and upserts into `raw_option_chains`."""
    if contracts_df.empty:
        return

    snap = str(contracts_df["snapshot_date"].iloc[0])
    out_dir = RAW_CHAINS_DIR / f"snapshot_date={snap}" / f"symbol={target_symbol}"
    out_dir.mkdir(parents=True, exist_ok=True)
    contracts_df.to_parquet(out_dir / "chain.parquet", index=False)

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS raw_option_chains (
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
                implied_volatility DOUBLE
            )
            """
        )
        con.execute("ALTER TABLE raw_option_chains ADD COLUMN IF NOT EXISTS proxy_symbol VARCHAR")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS option_contracts (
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
            "DELETE FROM raw_option_chains WHERE symbol = ? AND CAST(snapshot_date AS VARCHAR) = ?",
            [target_symbol, snap],
        )
        proxy_symbol = str(contracts_df["proxy_symbol"].iloc[0]) if "proxy_symbol" in contracts_df.columns else target_symbol
        con.execute(
            "DELETE FROM option_contracts WHERE symbol = ? AND CAST(snapshot_date AS VARCHAR) = ?",
            [proxy_symbol, snap],
        )
        con.register("incoming_raw_chains", contracts_df)
        raw_columns = {row[0] for row in con.execute("DESCRIBE raw_option_chains").fetchall()}
        insert_columns = [
            "symbol",
            "proxy_symbol",
            "snapshot_date",
            "expiration",
            "dte",
            "option_type",
            "strike",
            "spot_price",
        ]
        select_exprs = [
            "symbol",
            "COALESCE(proxy_symbol, symbol) AS proxy_symbol",
            "snapshot_date",
            "expiration",
            "dte",
            "option_type",
            "strike",
            "spot_price",
        ]
        if "target_symbol" in raw_columns:
            insert_columns.append("target_symbol")
            select_exprs.append("symbol AS target_symbol")
        if "openInterest" in raw_columns:
            insert_columns.append("openInterest")
            select_exprs.append("open_interest AS openInterest")
        elif "open_interest" in raw_columns:
            insert_columns.append("open_interest")
            select_exprs.append("open_interest")
        if "volume" in raw_columns:
            insert_columns.append("volume")
            select_exprs.append("volume")
        if "impliedVolatility" in raw_columns:
            insert_columns.append("impliedVolatility")
            select_exprs.append("implied_volatility AS impliedVolatility")
        elif "implied_volatility" in raw_columns:
            insert_columns.append("implied_volatility")
            select_exprs.append("implied_volatility")

        con.execute(
            f"""
            INSERT INTO raw_option_chains ({", ".join(insert_columns)})
            SELECT {", ".join(select_exprs)}
            FROM incoming_raw_chains
            """
        )
        con.execute(
            """
            INSERT INTO option_contracts
            SELECT
                proxy_symbol AS symbol,
                proxy_symbol,
                snapshot_date,
                expiration,
                dte,
                option_type,
                strike,
                spot_price,
                open_interest,
                volume,
                implied_volatility AS impliedVolatility
            FROM incoming_raw_chains
            """
        )
    finally:
        con.close()


def ingest_all_swing_chains(snapshot_date: str | None = None) -> dict[str, pd.DataFrame]:
    """Ingests option chains for all configured swing instruments (`XAUUSD`, `NAS100`)."""
    snap_str = snapshot_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ingested: dict[str, pd.DataFrame] = {}

    for target_symbol, cfg in SWING_INSTRUMENTS.items():
        proxy_symbol = cfg.get("primary_proxy", target_symbol) if isinstance(cfg, dict) else cfg.primary_proxy
        df = fetch_proxy_chain(
            proxy_symbol=proxy_symbol,
            target_symbol=target_symbol,
            snapshot_date=snap_str,
        )
        if not df.empty:
            save_contracts_to_storage(df, target_symbol=target_symbol)
            ingested[target_symbol] = df

    return ingested


