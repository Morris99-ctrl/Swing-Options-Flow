from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import time
import uuid
import warnings

import duckdb
import numpy as np
import pandas as pd
import yfinance as yf

from config.settings import (
    MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    MAX_UNDERLYING_AGE_HOURS,
    SWING_INSTRUMENTS,
)
from enrich.data_quality import DataQualityError, validate_ingestion_snapshot
from provider_diagnostics import diagnose_provider_failure

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CHAINS_DIR = BASE_DIR / "data" / "raw" / "options_chains"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DUCKDB_PATH = PROCESSED_DIR / "options_flow.duckdb"

logger = logging.getLogger(__name__)
_PROXY_SPOT_MAX_ATTEMPTS = 3
_PROXY_SPOT_RETRY_BASE_SECONDS = 1.0

METADATA_COLUMNS = {
    "bid": "DOUBLE",
    "ask": "DOUBLE",
    "last_price": "DOUBLE",
    "contract_symbol": "VARCHAR",
    "currency": "VARCHAR",
    "last_trade_date_utc": "TIMESTAMPTZ",
    "underlying_asof_utc": "TIMESTAMPTZ",
    "chain_fetched_at_utc": "TIMESTAMPTZ",
    "last_trade_age_hours": "DOUBLE",
    "relative_spread_pct": "DOUBLE",
    "quote_is_valid": "BOOLEAN",
}


def _to_utc_timestamp(value: object) -> pd.Timestamp | None:
    """Normalize provider timestamps without inventing a timestamp when none exists."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        if isinstance(value, (int, float, np.integer, np.floating)):
            stamp = pd.to_datetime(value, unit="s", utc=True, errors="coerce")
        else:
            stamp = pd.to_datetime(value, utc=True, errors="coerce")
        if pd.isna(stamp):
            return None
        return pd.Timestamp(stamp)
    except (TypeError, ValueError, OverflowError):
        return None


def _get_proxy_spot(
    ticker: yf.Ticker,
    proxy_symbol: str,
    *,
    now_utc: datetime | None = None,
    max_age_hours: float = MAX_UNDERLYING_AGE_HOURS,
) -> tuple[float, pd.Timestamp]:
    """
    Fetch a real proxy price and its own source timestamp.

    A price is never paired with a timestamp from a different provider response.
    There is deliberately no synthetic GLD/QQQ price fallback. Failure details
    are reduced to safe diagnostic categories before they leave this function.
    """
    current = pd.Timestamp(now_utc or datetime.now(timezone.utc))
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")

    candidates: list[tuple[float, pd.Timestamp, str]] = []
    failure_categories: list[str] = []

    try:
        fast = getattr(ticker, "fast_info", None)
        if fast is not None:
            raw_price = fast.get("lastPrice") or fast.get("last_price")
            raw_time = fast.get("lastTradeTime") or fast.get("last_trade_time")
            if raw_price is not None:
                candidate_price = float(raw_price)
                candidate_time = _to_utc_timestamp(raw_time)
                if np.isfinite(candidate_price) and candidate_price > 0 and candidate_time is not None:
                    candidates.append((candidate_price, candidate_time, "fast_info"))
                elif candidate_time is None:
                    failure_categories.append(
                        diagnose_provider_failure(
                            reason="price returned without its own source timestamp"
                        ).category
                    )
                else:
                    failure_categories.append(
                        diagnose_provider_failure(reason="invalid price").category
                    )
    except Exception as exc:
        failure_categories.append(diagnose_provider_failure(exc).category)

    try:
        # Surface provider errors to the bounded retry wrapper instead of
        # letting yfinance silently convert every failed chart request to [].
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*raise_errors.*deprecated.*",
                category=DeprecationWarning,
            )
            history = ticker.history(
                period="5d",
                interval="1d",
                raise_errors=True,
            )

        if history is None or history.empty:
            failure_categories.append(
                diagnose_provider_failure(reason="history returned an empty response").category
            )
        elif "Close" not in history.columns:
            failure_categories.append(
                diagnose_provider_failure(reason="history response missing Close column").category
            )
        else:
            closes = pd.to_numeric(history["Close"], errors="coerce").dropna()
            if closes.empty:
                failure_categories.append(
                    diagnose_provider_failure(reason="history contained no valid Close values").category
                )
            else:
                candidate_price = float(closes.iloc[-1])
                candidate_time = _to_utc_timestamp(closes.index[-1])
                if (
                    np.isfinite(candidate_price)
                    and candidate_price > 0
                    and candidate_time is not None
                ):
                    candidates.append((candidate_price, candidate_time, "history"))
                else:
                    failure_categories.append(
                        diagnose_provider_failure(reason="history returned invalid price or timestamp").category
                    )
    except Exception as exc:
        failure_categories.append(diagnose_provider_failure(exc).category)

    stale_data_found = False
    for candidate_price, candidate_time, _source in candidates:
        age_hours = (current - candidate_time).total_seconds() / 3600.0
        if age_hours < -(MAX_FUTURE_TIMESTAMP_SKEW_MINUTES / 60.0):
            stale_data_found = True
            continue
        if age_hours > max_age_hours:
            stale_data_found = True
            continue
        return float(candidate_price), candidate_time

    if stale_data_found:
        failure_categories.append(
            diagnose_provider_failure(reason="price timestamp failed freshness checks").category
        )
    if not failure_categories:
        failure_categories.append("provider_error")

    details = ", ".join(dict.fromkeys(failure_categories))
    raise RuntimeError(
        f"No valid timestamped market price available for {proxy_symbol}: "
        f"diagnostics=[{details}]. Refusing synthetic fallback."
    ) from None


def _get_proxy_spot_with_retry(
    proxy_symbol: str,
    *,
    now_utc: datetime | None = None,
    max_age_hours: float = MAX_UNDERLYING_AGE_HOURS,
) -> tuple[float, pd.Timestamp, yf.Ticker]:
    """
    Fetch a timestamped proxy spot using fresh Yahoo ticker sessions per attempt.

    Retries only the same proxy symbol, with bounded backoff. Each attempt gets
    a fresh Ticker object so a failed provider session is not reused. Diagnostic
    logs contain categories and exception types, never raw provider messages.
    """
    last_error: Exception | None = None
    failure_history: list[str] = []

    for attempt in range(1, _PROXY_SPOT_MAX_ATTEMPTS + 1):
        try:
            ticker = yf.Ticker(proxy_symbol)
            spot, source_time = _get_proxy_spot(
                ticker,
                proxy_symbol,
                now_utc=now_utc,
                max_age_hours=max_age_hours,
            )
            if attempt > 1:
                logger.info(
                    "Recovered %s underlying spot on attempt %d/%d; "
                    "previous_failure_categories=%s.",
                    proxy_symbol,
                    attempt,
                    _PROXY_SPOT_MAX_ATTEMPTS,
                    ",".join(failure_history),
                )
            return spot, source_time, ticker
        except Exception as exc:
            last_error = exc
            diagnostic = diagnose_provider_failure(exc)
            failure_history.append(diagnostic.category)
            delay_seconds = _PROXY_SPOT_RETRY_BASE_SECONDS * (2 ** (attempt - 1))
            if attempt < _PROXY_SPOT_MAX_ATTEMPTS:
                logger.warning(
                    "Underlying spot fetch for %s failed on attempt %d/%d "
                    "[failure_category=%s, summary=%s, exception_type=%s]; "
                    "retrying with a fresh provider session in %.1fs.",
                    proxy_symbol,
                    attempt,
                    _PROXY_SPOT_MAX_ATTEMPTS,
                    diagnostic.category,
                    diagnostic.summary,
                    type(exc).__name__,
                    delay_seconds,
                )
                time.sleep(delay_seconds)
            else:
                logger.error(
                    "Underlying spot fetch for %s exhausted %d attempts "
                    "[failure_category=%s, summary=%s, exception_type=%s].",
                    proxy_symbol,
                    _PROXY_SPOT_MAX_ATTEMPTS,
                    diagnostic.category,
                    diagnostic.summary,
                    type(exc).__name__,
                )

    final_diagnostic = diagnose_provider_failure(last_error)
    error_type = type(last_error).__name__ if last_error is not None else "UnknownError"
    raise RuntimeError(
        f"Failed to obtain a fresh timestamped spot for {proxy_symbol} after "
        f"{_PROXY_SPOT_MAX_ATTEMPTS} attempts. Last failure category: "
        f"{final_diagnostic.category} ({final_diagnostic.summary}; {error_type})."
    ) from None


def _instrument_value(cfg: object, name: str, default: object) -> object:
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _format_open_interest_diagnostics(
    df: pd.DataFrame,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
) -> str:
    """Describe provider OI coverage before normalization can blur missing fields."""
    contract_count = len(df) if isinstance(df, pd.DataFrame) else 0
    oi_column = (
        "openInterest" if isinstance(df, pd.DataFrame) and "openInterest" in df.columns
        else "open_interest" if isinstance(df, pd.DataFrame) and "open_interest" in df.columns
        else None
    )

    if oi_column is None:
        positive_count = zero_count = invalid_count = negative_count = 0
        missing_count = contract_count
        total_oi = 0.0
        field_label = "ABSENT"
        field_present = "no"
    else:
        raw_oi = df[oi_column]
        numeric_oi = pd.to_numeric(raw_oi, errors="coerce")
        missing_mask = raw_oi.isna()
        invalid_mask = ~missing_mask & numeric_oi.isna()
        positive_count = int((numeric_oi > 0).fillna(False).sum())
        zero_count = int((numeric_oi == 0).fillna(False).sum())
        negative_count = int((numeric_oi < 0).fillna(False).sum())
        missing_count = int(missing_mask.sum())
        invalid_count = int(invalid_mask.sum())
        total_oi = float(numeric_oi.clip(lower=0.0).fillna(0.0).sum())
        field_label = oi_column
        field_present = "yes"

    current = pd.Timestamp(now_utc if now_utc is not None else datetime.now(timezone.utc))
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
    try:
        new_york = current.tz_convert("America/New_York")
    except Exception as exc:
        # A missing Windows IANA timezone database must never mask the original
        # data-quality failure or turn a diagnostic into a pipeline crash.
        clock_hint = "UNAVAILABLE_TIMEZONE_DATA"
        new_york_time = "unavailable"
        timezone_error = type(exc).__name__
    else:
        minute_of_day = new_york.hour * 60 + new_york.minute
        if new_york.weekday() >= 5:
            clock_hint = "WEEKEND_CLOCK"
        elif minute_of_day < (9 * 60 + 30):
            clock_hint = "PRE_MARKET_CLOCK"
        elif minute_of_day < (16 * 60):
            clock_hint = "REGULAR_HOURS_CLOCK_WINDOW"
        else:
            clock_hint = "AFTER_HOURS_CLOCK"
        new_york_time = new_york.isoformat(timespec="minutes")
        timezone_error = "none"

    return (
        f"field={field_label}; field_present={field_present}; contracts={contract_count}; "
        f"positive={positive_count}; zero={zero_count}; missing={missing_count}; "
        f"invalid={invalid_count}; negative={negative_count}; total={total_oi:,.2f}; "
        f"us_equity_clock_hint={clock_hint}; "
        f"new_york_time={new_york_time}; timezone_error={timezone_error}; "
        "holiday_calendar=not_checked"
    )


def fetch_proxy_chain(
    proxy_symbol: str,
    target_symbol: str,
    snapshot_date: str,
    max_expirations: int = 8,
) -> pd.DataFrame:
    """
    Fetch and validate a bounded, timestamped option-chain snapshot.

    Expirations and strikes are filtered using the target instrument configuration.
    Contract quote fields and source timestamps are retained for downstream audit.
    """
    if target_symbol not in SWING_INSTRUMENTS:
        raise ValueError(f"Unsupported target symbol: {target_symbol}")

    snap_dt = pd.to_datetime(snapshot_date, errors="coerce")
    if pd.isna(snap_dt):
        raise ValueError(f"Invalid snapshot_date: {snapshot_date!r}")
    snap_date = snap_dt.date()
    now = datetime.now(timezone.utc)
    if snap_date > now.date():
        raise ValueError("snapshot_date cannot be in the future.")

    cfg = SWING_INSTRUMENTS[target_symbol]
    min_dte = int(_instrument_value(cfg, "min_dte", 0))
    max_dte = int(_instrument_value(cfg, "max_dte", 365))
    strike_range_pct = float(_instrument_value(cfg, "strike_range_pct", 1.0))
    if min_dte < 0 or max_dte < min_dte or strike_range_pct <= 0:
        raise ValueError(f"Invalid expiration/strike configuration for {target_symbol}.")

    spot, underlying_asof, ticker = _get_proxy_spot_with_retry(
        proxy_symbol,
        now_utc=now,
    )

    try:
        expirations = list(getattr(ticker, "options", []) or [])
    except Exception as exc:
        diagnostic = diagnose_provider_failure(exc)
        raise RuntimeError(
            f"Failed to retrieve {proxy_symbol} expiration dates "
            f"[failure_category={diagnostic.category}; exception_type={type(exc).__name__}]."
        ) from None
    if not expirations:
        raise DataQualityError(f"No option expirations returned for {proxy_symbol}.")

    eligible_expirations: list[tuple[str, int]] = []
    for expiry in expirations:
        expiry_dt = pd.to_datetime(expiry, errors="coerce")
        if pd.isna(expiry_dt):
            continue
        dte = (expiry_dt.date() - snap_date).days
        if min_dte <= dte <= max_dte:
            eligible_expirations.append((str(expiry), int(dte)))
    eligible_expirations.sort(key=lambda item: item[1])
    if max_expirations > 0:
        eligible_expirations = eligible_expirations[:max_expirations]
    if not eligible_expirations:
        raise DataQualityError(
            f"No {proxy_symbol} expirations satisfy configured DTE range {min_dte}-{max_dte}."
        )

    frames: list[pd.DataFrame] = []
    fetch_errors: list[str] = []
    for exp_str, dte_val in eligible_expirations:
        try:
            chain = ticker.option_chain(exp_str)
        except Exception as exc:
            diagnostic = diagnose_provider_failure(exc)
            fetch_errors.append(f"{exp_str}: {diagnostic.category} ({type(exc).__name__})")
            continue

        for opt_type, leg_df in (("CALL", chain.calls), ("PUT", chain.puts)):
            if leg_df is None or leg_df.empty:
                continue
            part = leg_df.copy()
            part["symbol"] = target_symbol
            part["proxy_symbol"] = proxy_symbol
            part["snapshot_date"] = snap_date.isoformat()
            part["expiration"] = exp_str
            part["dte"] = dte_val
            part["option_type"] = opt_type
            part["spot_price"] = float(spot)

            part["strike"] = pd.to_numeric(part.get("strike", np.nan), errors="coerce")
            part = part[
                part["strike"].notna()
                & (part["strike"] >= spot * (1.0 - strike_range_pct))
                & (part["strike"] <= spot * (1.0 + strike_range_pct))
            ]
            if not part.empty:
                frames.append(part)

    if fetch_errors:
        # Partial chains can omit important strikes/expirations and must not look complete.
        raise RuntimeError(
            f"Incomplete {proxy_symbol} option-chain fetch; failed expirations: {'; '.join(fetch_errors)}"
        )
    if not frames:
        raise DataQualityError(f"No contracts survived the DTE and strike filters for {proxy_symbol}.")

    combined = pd.concat(frames, ignore_index=True)
    fetched_at = pd.Timestamp.now(tz="UTC")
    # Capture provider-side OI before creating the normalized internal column.
    # Otherwise an absent provider field could be mistaken for a present field
    # filled with synthetic zero defaults during normalization.
    oi_diagnostics = _format_open_interest_diagnostics(
        combined,
        now_utc=fetched_at,
    )

    combined["strike"] = pd.to_numeric(combined["strike"], errors="coerce")
    combined["open_interest"] = pd.to_numeric(
        combined.get("openInterest", combined.get("open_interest", 0.0)), errors="coerce"
    )
    combined["volume"] = pd.to_numeric(combined.get("volume", 0.0), errors="coerce")
    combined["implied_volatility"] = pd.to_numeric(
        combined.get("impliedVolatility", combined.get("implied_volatility", np.nan)), errors="coerce"
    )
    combined["bid"] = pd.to_numeric(combined.get("bid", np.nan), errors="coerce")
    combined["ask"] = pd.to_numeric(combined.get("ask", np.nan), errors="coerce")
    combined["last_price"] = pd.to_numeric(combined.get("lastPrice", np.nan), errors="coerce")
    combined["contract_symbol"] = combined.get("contractSymbol", pd.Series(None, index=combined.index)).astype("string")
    combined["currency"] = combined.get("currency", pd.Series(None, index=combined.index)).astype("string")
    combined["last_trade_date_utc"] = pd.to_datetime(
        combined.get("lastTradeDate", pd.Series(pd.NaT, index=combined.index)),
        errors="coerce",
        utc=True,
    )
    combined["underlying_asof_utc"] = underlying_asof
    combined["chain_fetched_at_utc"] = fetched_at
    combined["last_trade_age_hours"] = (
        fetched_at - combined["last_trade_date_utc"]
    ).dt.total_seconds() / 3600.0
    mid = (combined["bid"] + combined["ask"]) / 2.0
    valid_quote = (
        combined["bid"].notna()
        & combined["ask"].notna()
        & (combined["bid"] >= 0)
        & (combined["ask"] > 0)
        & (combined["ask"] >= combined["bid"])
        & (mid > 0)
    )
    combined["quote_is_valid"] = valid_quote.astype(bool)
    combined["relative_spread_pct"] = np.where(
        valid_quote,
        (combined["ask"] - combined["bid"]) / mid * 100.0,
        np.nan,
    )

    keep_columns = [
        "symbol", "proxy_symbol", "snapshot_date", "expiration", "dte", "option_type",
        "strike", "spot_price", "open_interest", "volume", "implied_volatility",
        "bid", "ask", "last_price", "contract_symbol", "currency", "last_trade_date_utc",
        "underlying_asof_utc", "chain_fetched_at_utc", "last_trade_age_hours",
        "relative_spread_pct", "quote_is_valid",
    ]
    combined = combined[keep_columns].dropna(subset=["strike"]).reset_index(drop=True)

    report = validate_ingestion_snapshot(
        combined,
        now_utc=fetched_at,
        max_underlying_age_hours=MAX_UNDERLYING_AGE_HOURS,
        max_future_timestamp_skew_minutes=MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    )
    if not report.is_valid:
        details = "; ".join(report.errors)
        raise DataQualityError(
            f"Rejected {proxy_symbol} snapshot: {details}; "
            f"open_interest_diagnostics=[{oi_diagnostics}]"
        )
    for warning in report.warnings:
        print(f"[WARN] {proxy_symbol} ({target_symbol}): {warning}")

    return combined


def _ensure_raw_option_chains_table(con: duckdb.DuckDBPyConnection) -> None:
    """Migrate the legacy Parquet-backed view into a physical table when needed.

    Older databases exposed raw_option_chains as a view over the historical
    Parquet archive. Current ingestion performs transactional row replacement,
    so it requires a physical table. Materialize the view before writing the
    incoming Parquet file; keep all source Parquet files untouched.
    """
    row = con.execute(
        """
        SELECT table_type
        FROM information_schema.tables
        WHERE table_schema = 'main' AND table_name = 'raw_option_chains'
        LIMIT 1
        """
    ).fetchone()

    if row is None or str(row[0]).upper() != "VIEW":
        return

    migration_table = f"_raw_option_chains_migration_{uuid.uuid4().hex}"
    con.execute("BEGIN TRANSACTION")
    try:
        source_count = int(
            con.execute("SELECT COUNT(*) FROM raw_option_chains").fetchone()[0]
        )
        con.execute(
            f'CREATE TABLE "{migration_table}" AS SELECT * FROM raw_option_chains'
        )
        migrated_count = int(
            con.execute(f'SELECT COUNT(*) FROM "{migration_table}"').fetchone()[0]
        )
        if migrated_count != source_count:
            raise RuntimeError(
                "raw_option_chains migration row-count mismatch: "
                f"view={source_count}, table={migrated_count}"
            )

        con.execute("DROP VIEW raw_option_chains")
        con.execute(
            f'ALTER TABLE "{migration_table}" RENAME TO raw_option_chains'
        )
        con.execute("COMMIT")
    except Exception:
        try:
            con.execute("ROLLBACK")
        except Exception:
            pass
        raise


def save_contracts_to_storage(
    contracts_df: pd.DataFrame,
    target_symbol: str,
    db_path: Path = DUCKDB_PATH,
) -> None:
    """Atomically persist a validated chain and transactionally replace its DuckDB rows."""
    if contracts_df is None or contracts_df.empty:
        raise DataQualityError("Refusing to persist an empty option-chain snapshot.")
    if "snapshot_date" not in contracts_df.columns:
        raise DataQualityError("Cannot persist a chain without snapshot_date.")
    if "symbol" not in contracts_df.columns:
        raise DataQualityError("Cannot persist a chain without target symbol.")

    storage_df = contracts_df.copy()
    for column in METADATA_COLUMNS:
        if column not in storage_df.columns:
            storage_df[column] = None
    for column in ("last_trade_date_utc", "underlying_asof_utc", "chain_fetched_at_utc"):
        storage_df[column] = pd.to_datetime(storage_df[column], errors="coerce", utc=True)

    quality_report = validate_ingestion_snapshot(
        storage_df,
        now_utc=pd.Timestamp.now(tz="UTC"),
        max_underlying_age_hours=MAX_UNDERLYING_AGE_HOURS,
        max_future_timestamp_skew_minutes=MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    )
    if not quality_report.is_valid:
        raise DataQualityError(
            "Refusing to persist an untrusted option-chain snapshot: "
            + "; ".join(quality_report.errors)
        )

    snap = str(storage_df["snapshot_date"].iloc[0])
    if storage_df["snapshot_date"].astype(str).nunique() != 1:
        raise DataQualityError("A storage write must contain exactly one snapshot date.")
    out_dir = RAW_CHAINS_DIR / f"snapshot_date={snap}" / f"symbol={target_symbol}"
    out_dir.mkdir(parents=True, exist_ok=True)
    final_parquet = out_dir / "chain.parquet"
    temp_parquet = out_dir / f".chain.{uuid.uuid4().hex}.tmp.parquet"

    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    try:
        # Convert the legacy Parquet-backed view before writing the new snapshot.
        # Otherwise the new temp Parquet file could be included in the view
        # materialization and counted twice.
        _ensure_raw_option_chains_table(con)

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
        # Older Parquet snapshots used "expiry". Keep that column for
        # compatibility, and add/backfill the current canonical "expiration".
        existing_raw_columns = {
            row[0] for row in con.execute("DESCRIBE raw_option_chains").fetchall()
        }
        if "expiry" in existing_raw_columns and "expiration" not in existing_raw_columns:
            con.execute("ALTER TABLE raw_option_chains ADD COLUMN expiration VARCHAR")
            con.execute(
                "UPDATE raw_option_chains SET expiration = CAST(expiry AS VARCHAR)"
            )

        for column, sql_type in METADATA_COLUMNS.items():
            con.execute(f"ALTER TABLE raw_option_chains ADD COLUMN IF NOT EXISTS {column} {sql_type}")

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

        con.register("incoming_raw_chains", storage_df)
        raw_columns = {row[0] for row in con.execute("DESCRIBE raw_option_chains").fetchall()}
        insert_columns = [
            "symbol", "proxy_symbol", "snapshot_date", "expiration", "dte",
            "option_type", "strike", "spot_price",
        ]
        select_exprs = [
            "symbol", "COALESCE(proxy_symbol, symbol) AS proxy_symbol", "snapshot_date",
            "expiration", "dte", "option_type", "strike", "spot_price",
        ]
        if "target_symbol" in raw_columns:
            insert_columns.append("target_symbol")
            select_exprs.append("symbol AS target_symbol")
        if "expiry" in raw_columns:
            insert_columns.append("expiry")
            select_exprs.append("expiration AS expiry")
        if "openInterest" in raw_columns:
            insert_columns.append("openInterest")
            select_exprs.append("open_interest AS openInterest")
        if "open_interest" in raw_columns:
            insert_columns.append("open_interest")
            select_exprs.append("open_interest")
        if "volume" in raw_columns:
            insert_columns.append("volume")
            select_exprs.append("volume")
        if "impliedVolatility" in raw_columns:
            insert_columns.append("impliedVolatility")
            select_exprs.append("implied_volatility AS impliedVolatility")
        if "implied_volatility" in raw_columns:
            insert_columns.append("implied_volatility")
            select_exprs.append("implied_volatility")

        for column in METADATA_COLUMNS:
            if column in raw_columns:
                insert_columns.append(column)
                select_exprs.append(column)

        proxy_symbol = str(storage_df["proxy_symbol"].iloc[0]) if "proxy_symbol" in storage_df.columns else target_symbol

        try:
            temp_parquet.parent.mkdir(parents=True, exist_ok=True)
            storage_df.to_parquet(temp_parquet, index=False)

            con.execute("BEGIN TRANSACTION")
            con.execute(
                "DELETE FROM raw_option_chains WHERE symbol = ? AND CAST(snapshot_date AS VARCHAR) = ?",
                [target_symbol, snap],
            )
            con.execute(
                "DELETE FROM option_contracts WHERE symbol = ? AND CAST(snapshot_date AS VARCHAR) = ?",
                [proxy_symbol, snap],
            )
            con.execute(
                f"INSERT INTO raw_option_chains ({', '.join(insert_columns)}) "
                f"SELECT {', '.join(select_exprs)} FROM incoming_raw_chains"
            )
            con.execute(
                """
                INSERT INTO option_contracts (
                    symbol, proxy_symbol, snapshot_date, expiration, dte, option_type,
                    strike, spot_price, open_interest, volume, impliedVolatility
                )
                SELECT
                    proxy_symbol AS symbol, proxy_symbol, snapshot_date, expiration, dte,
                    option_type, strike, spot_price, open_interest, volume,
                    implied_volatility AS impliedVolatility
                FROM incoming_raw_chains
                """
            )
            con.execute("COMMIT")
            os.replace(temp_parquet, final_parquet)
        except Exception:
            try:
                con.execute("ROLLBACK")
            except Exception:
                pass
            raise
        finally:
            if temp_parquet.exists():
                temp_parquet.unlink(missing_ok=True)
    finally:
        con.close()


def ingest_all_swing_chains(snapshot_date: str | None = None) -> dict[str, pd.DataFrame]:
    """Ingest a complete, validated snapshot for each configured swing instrument."""
    snap_str = snapshot_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ingested: dict[str, pd.DataFrame] = {}

    for target_symbol, cfg in SWING_INSTRUMENTS.items():
        proxy_symbol = _instrument_value(cfg, "primary_proxy", target_symbol)
        df = fetch_proxy_chain(
            proxy_symbol=str(proxy_symbol),
            target_symbol=target_symbol,
            snapshot_date=snap_str,
        )
        if df.empty:
            raise DataQualityError(f"No valid chain was produced for {target_symbol}; aborting ingestion.")
        save_contracts_to_storage(df, target_symbol=target_symbol)
        ingested[target_symbol] = df

    return ingested
