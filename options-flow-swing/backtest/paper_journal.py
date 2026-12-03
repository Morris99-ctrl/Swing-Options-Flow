
# Paper Trade Journal Management

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import math
import time
import pandas as pd
import yfinance as yf

from config.settings import SWING_INSTRUMENTS
from signals.swing_levels import SwingLevelSummary

BASE_DIR = Path(__file__).resolve().parent.parent
JOURNAL_CSV_PATH = BASE_DIR / "data" / "processed" / "paper_trade_journal.csv"
SIGNAL_LOG_PATH = BASE_DIR / "data" / "processed" / "daily_swing_signals.jsonl"
PROXY_PRICE_CACHE_TTL_SEC = 300
_proxy_price_cache: dict[str, tuple[float, float]] = {}


@dataclass
class PaperTradeEntry:
    trade_id: str
    opened_at_utc: str
    snapshot_date: str
    target_symbol: str
    proxy_symbol: str
    direction: str                  # "LONG" or "SHORT"
    entry_broker_price: float
    stop_broker_price: float
    target_broker_price: float
    entry_proxy_price: float
    position_units: float           # Calculated from account risk %, NOT signal conviction
    risk_amount_usd: float
    regime_at_entry: str
    put_wall_broker: float
    call_wall_broker: float
    gamma_flip_broker: float | None
    status: str = "OPEN"            # "OPEN" or "CLOSED"
    exit_broker_price: float | None = None
    closed_at_utc: str | None = None
    realized_r: float | None = None
    notes: str = ""


def calculate_risk_position_size(
    account_balance_usd: float,
    risk_per_trade_pct: float,
    entry_price: float,
    stop_price: float,
) -> tuple[float, float]:
    """
    Separate risk management rule: position size is determined strictly by
    account equity, risk %, and stop distance—never boosted by a 'strong' flow signal.
    """
    risk_per_unit = abs(entry_price - stop_price)
    if risk_per_unit <= 0 or account_balance_usd <= 0 or risk_per_trade_pct <= 0:
        return 0.0, 0.0

    risk_dollars = account_balance_usd * (risk_per_trade_pct / 100.0)
    units = risk_dollars / risk_per_unit
    return round(units, 4), round(risk_dollars, 2)


def log_daily_signal_snapshot(summary: SwingLevelSummary, log_path: Path = SIGNAL_LOG_PATH) -> None:
    """Backward-compatible single-summary wrapper around the atomic batch writer."""
    log_daily_signal_snapshots([summary], log_path)


def log_daily_signal_snapshots(
    summaries: list[SwingLevelSummary],
    log_path: Path = SIGNAL_LOG_PATH,
) -> None:
    """
    Atomically upsert a batch of daily signal snapshots in one file replacement.

    Records are keyed by (target_symbol, snapshot_date). Repeated keys in the
    input batch use the last supplied summary. Existing malformed or unkeyed
    history fails closed without changing the original file.
    """
    replacements: dict[tuple[str, str], dict] = {}
    logged_at_utc = datetime.now(timezone.utc).isoformat()

    for summary in summaries:
        record = asdict(summary)
        target_symbol = record.get("target_symbol")
        snapshot_date = record.get("snapshot_date")
        if not isinstance(target_symbol, str) or not target_symbol.strip():
            raise ValueError("Daily signal snapshot requires a non-empty target_symbol.")
        if not isinstance(snapshot_date, str) or not snapshot_date.strip():
            raise ValueError("Daily signal snapshot requires a non-empty snapshot_date.")

        record["logged_at_utc"] = logged_at_utc
        replacements[(target_symbol, snapshot_date)] = record

    if not replacements:
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    retained_records: list[dict] = []
    inserted_keys: set[tuple[str, str]] = set()

    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    existing = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Cannot update daily signal history: malformed JSON on line {line_number}; "
                        "the original file was left unchanged."
                    ) from exc

                if not isinstance(existing, dict):
                    raise ValueError(
                        f"Cannot update daily signal history: line {line_number} is not a JSON object; "
                        "the original file was left unchanged."
                    )

                existing_symbol = existing.get("target_symbol")
                existing_date = existing.get("snapshot_date")
                if (
                    not isinstance(existing_symbol, str)
                    or not existing_symbol.strip()
                    or not isinstance(existing_date, str)
                    or not existing_date.strip()
                ):
                    raise ValueError(
                        f"Cannot update daily signal history: line {line_number} lacks a valid "
                        "target_symbol/snapshot_date key; the original file was left unchanged."
                    )

                key = (existing_symbol, existing_date)
                if key in replacements:
                    if key not in inserted_keys:
                        retained_records.append(replacements[key])
                        inserted_keys.add(key)
                    # Collapse old duplicates only for keys replaced by this batch.
                    continue

                retained_records.append(existing)

    for key, record in replacements.items():
        if key not in inserted_keys:
            retained_records.append(record)

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{log_path.name}.",
            suffix=".tmp",
            dir=log_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            for item in retained_records:
                temporary_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        # One same-directory replace commits the entire instrument batch atomically.
        os.replace(temporary_path, log_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                # Preserve the original write/replace exception if cleanup also fails.
                pass

def open_paper_trade(
    summary: SwingLevelSummary,
    direction: str,
    entry_broker_price: float,
    stop_broker_price: float,
    target_broker_price: float,
    account_balance_usd: float = 10000.0,
    risk_per_trade_pct: float = 1.0,
    notes: str = "",
    csv_path: Path = JOURNAL_CSV_PATH,
) -> PaperTradeEntry:
    """Records a new paper swing trade linked to the active options-flow regime."""
    if summary.target_symbol == "XAUUSD":
        raise ValueError(
            "Gold paper journaling is disabled in futures-native mode. The current levels are GC futures "
            "equivalents, not broker XAUUSD prices; convert them manually and use a dedicated broker-price journal."
        )
    direction_norm = direction.upper().strip()
    if direction_norm not in {"LONG", "SHORT"}:
        raise ValueError("direction must be 'LONG' or 'SHORT'")

    numeric_prices = {
        "entry": entry_broker_price,
        "stop": stop_broker_price,
        "target": target_broker_price,
    }
    if any(not math.isfinite(float(price)) or float(price) <= 0 for price in numeric_prices.values()):
        raise ValueError("Entry, stop, and target prices must be positive finite numbers")
    if abs(float(entry_broker_price) - float(stop_broker_price)) <= 1e-9:
        raise ValueError("Stop loss must differ from entry price")
    if direction_norm == "LONG":
        if float(stop_broker_price) >= float(entry_broker_price):
            raise ValueError("LONG stop loss must be below entry price")
        if float(target_broker_price) <= float(entry_broker_price):
            raise ValueError("LONG target must be above entry price")
    else:
        if float(stop_broker_price) <= float(entry_broker_price):
            raise ValueError("SHORT stop loss must be above entry price")
        if float(target_broker_price) >= float(entry_broker_price):
            raise ValueError("SHORT target must be below entry price")

    units, risk_usd = calculate_risk_position_size(
        account_balance_usd=account_balance_usd,
        risk_per_trade_pct=risk_per_trade_pct,
        entry_price=entry_broker_price,
        stop_price=stop_broker_price,
    )

    now_utc = datetime.now(timezone.utc)
    trade = PaperTradeEntry(
        trade_id=f"{summary.target_symbol}_{now_utc.strftime('%Y%m%d_%H%M%S')}",
        opened_at_utc=now_utc.isoformat(),
        snapshot_date=summary.snapshot_date,
        target_symbol=summary.target_symbol,
        proxy_symbol=summary.proxy_symbol,
        direction=direction_norm,
        entry_broker_price=float(entry_broker_price),
        stop_broker_price=float(stop_broker_price),
        target_broker_price=float(target_broker_price),
        entry_proxy_price=float(summary.proxy_spot),
        position_units=units,
        risk_amount_usd=risk_usd,
        regime_at_entry=summary.regime,
        put_wall_broker=float(summary.put_wall_broker),
        call_wall_broker=float(summary.call_wall_broker),
        gamma_flip_broker=float(summary.gamma_flip_broker) if summary.gamma_flip_broker is not None else None,
        status="OPEN",
        notes=notes,
    )

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row_df = pd.DataFrame([asdict(trade)])
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        combined = pd.concat([existing, row_df], ignore_index=True)
    else:
        combined = row_df

    combined.to_csv(csv_path, index=False)
    return trade


def evaluate_open_trades_against_proxy(csv_path: Path = JOURNAL_CSV_PATH) -> pd.DataFrame:
    """
    Checks current proxy spot price and estimates mark-to-market R-multiple for open paper trades
    without mutating closed trades.
    """
    if not csv_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(csv_path)
    if df.empty:
        return df

    mtm_r: list[float | None] = []
    current_proxy_prices: list[float | None] = []
    unique_symbols = {str(row["target_symbol"]) for _, row in df.iterrows()}

    proxy_close_by_symbol: dict[str, float | None] = {}
    for sym in unique_symbols:
        cfg = SWING_INSTRUMENTS.get(sym)
        if not cfg:
            proxy_close_by_symbol[sym] = None
            continue

        now = time.monotonic()
        cached = _proxy_price_cache.get(cfg.primary_proxy)
        if cached and now - cached[0] < PROXY_PRICE_CACHE_TTL_SEC:
            proxy_close_by_symbol[sym] = cached[1]
            continue

        try:
            hist = yf.Ticker(cfg.primary_proxy).history(period="2d", interval="1d")
            if hist.empty or "Close" not in hist or hist["Close"].dropna().empty:
                proxy_close_by_symbol[sym] = None
            else:
                proxy_close = float(hist["Close"].dropna().iloc[-1])
                _proxy_price_cache[cfg.primary_proxy] = (now, proxy_close)
                proxy_close_by_symbol[sym] = proxy_close
        except Exception:
            proxy_close_by_symbol[sym] = None

    for _, row in df.iterrows():
        sym = row["target_symbol"]
        cfg = SWING_INSTRUMENTS.get(sym)
        if not cfg:
            mtm_r.append(None)
            current_proxy_prices.append(None)
            continue

        cur_proxy = proxy_close_by_symbol.get(sym)
        if cur_proxy is None:
            mtm_r.append(None)
            current_proxy_prices.append(None)
            continue

        entry_proxy = float(row["entry_proxy_price"])
        stop_broker = float(row["stop_broker_price"])
        entry_broker = float(row["entry_broker_price"])

        risk_dist = abs(entry_broker - stop_broker)
        if risk_dist <= 0 or entry_proxy <= 0:
            mtm_r.append(None)
            current_proxy_prices.append(round(cur_proxy, 2))
            continue

        # Approximate move in broker points from proxy % return
        proxy_ret = (cur_proxy - entry_proxy) / entry_proxy
        est_broker_move = entry_broker * proxy_ret
        signed_move = est_broker_move if row["direction"] == "LONG" else -est_broker_move

        current_proxy_prices.append(round(cur_proxy, 2))
        mtm_r.append(round(signed_move / risk_dist, 2))

    df["current_proxy_price"] = current_proxy_prices
    df["est_mtm_r"] = mtm_r
    return df

def close_paper_trade(
    trade_id: str,
    exit_broker_price: float,
    csv_path: Path = JOURNAL_CSV_PATH,
) -> bool:
    """Closes an open paper trade and computes realized R-multiple."""
    if not csv_path.exists():
        return False

    df = pd.read_csv(csv_path)
    mask = df["trade_id"] == trade_id
    if not mask.any():
        return False

    idx = df.index[mask][0]
    if "status" in df.columns and str(df.loc[idx, "status"]).upper() != "OPEN":
        return False
    exit_price = float(exit_broker_price)
    if not math.isfinite(exit_price) or exit_price <= 0:
        raise ValueError("Exit price must be a positive finite number")
    direction = str(df.loc[idx, "direction"]).upper()
    entry = float(df.loc[idx, "entry_broker_price"])
    stop = float(df.loc[idx, "stop_broker_price"])
    risk_per_unit = abs(entry - stop)

    signed_move = (exit_broker_price - entry) if direction == "LONG" else (entry - exit_broker_price)
    realized_r = round(signed_move / risk_per_unit, 2) if risk_per_unit > 0 else 0.0

    for col in ("status", "closed_at_utc"):
        if col in df.columns:
            df[col] = df[col].astype(object)
        else:
            df[col] = pd.Series([None] * len(df), dtype=object)

    for col in ("exit_broker_price", "realized_r"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        else:
            df[col] = float("nan")

    df.loc[idx, "status"] = "CLOSED"
    df.loc[idx, "exit_broker_price"] = float(exit_broker_price)
    df.loc[idx, "closed_at_utc"] = datetime.now(timezone.utc).isoformat()
    df.loc[idx, "realized_r"] = float(realized_r)

    df.to_csv(csv_path, index=False)
    return True


if __name__ == "__main__":
    journal = evaluate_open_trades_against_proxy()
    if journal.empty:
        print("No paper trades logged yet. Use `open_paper_trade(...)` or import it in your workflow.")
    else:
        print(journal[["trade_id", "target_symbol", "direction", "status", "regime_at_entry", "est_mtm_r"]].to_string(index=False))

