from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DataQualityReport:
    is_valid: bool
    row_count: int
    valid_strike_count: int
    positive_oi_count: int
    total_open_interest: float
    inferred_spot: float | None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class DataQualityError(ValueError):
    """Raised when incoming market data fails hard schema or sanity checks."""


def _numeric_series(df: pd.DataFrame, column: str, default: float = 0.0) -> pd.Series:
    if column not in df.columns:
        return pd.Series(default, index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def validate_option_chain_df(
    df: pd.DataFrame,
    *,
    strict: bool = False,
    min_positive_oi: float = 1.0,
) -> DataQualityReport:
    """Validate the structural and numeric integrity of raw or normalized option chains."""
    warnings: list[str] = []
    errors: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        errors.append("Option chain DataFrame is empty or None.")
        report = DataQualityReport(False, 0, 0, 0, 0.0, None, warnings, errors)
        if strict:
            raise DataQualityError("; ".join(errors))
        return report

    row_count = len(df)
    for required in ("strike", "option_type"):
        if required not in df.columns:
            errors.append(f"Missing required column: '{required}'.")

    oi_col = "openInterest" if "openInterest" in df.columns else (
        "open_interest" if "open_interest" in df.columns else None
    )
    if oi_col is None:
        errors.append("Missing open interest column ('openInterest' or 'open_interest').")

    strikes = _numeric_series(df, "strike", np.nan)
    valid_strikes = strikes.notna() & np.isfinite(strikes) & (strikes > 0)
    valid_strike_count = int(valid_strikes.sum())
    if valid_strike_count == 0:
        errors.append("No positive finite strike prices found.")
    elif valid_strike_count < row_count:
        warnings.append(f"{row_count - valid_strike_count} rows have invalid strikes.")

    if "option_type" in df.columns:
        option_types = df["option_type"].astype(str).str.upper().str.strip()
        invalid_count = int((~option_types.isin({"C", "P", "CALL", "PUT"})).sum())
        if invalid_count:
            warnings.append(f"Unrecognized option_type on {invalid_count} rows.")

    if oi_col is not None:
        oi = pd.to_numeric(df[oi_col], errors="coerce")
        negative_count = int((oi < 0).fillna(False).sum())
        if negative_count:
            warnings.append(f"Negative open interest on {negative_count} rows.")
        oi_clean = oi.clip(lower=0.0).fillna(0.0)
        positive_oi_count = int((oi_clean > 0).sum())
        total_oi = float(oi_clean.sum())
        if total_oi < min_positive_oi:
            warnings.append(f"Total open interest is {total_oi:.0f}, below {min_positive_oi:.0f}.")
    else:
        positive_oi_count = 0
        total_oi = 0.0

    inferred_spot: float | None = None
    for column in ("spot_price", "proxy_spot", "underlying_price", "spot"):
        if column in df.columns:
            values = _numeric_series(df, column, np.nan)
            values = values[values.notna() & np.isfinite(values) & (values > 0)]
            if not values.empty:
                inferred_spot = float(values.iloc[0])
                break
    if inferred_spot is None:
        warnings.append("No positive underlying spot reference is present.")

    iv_col = next((c for c in ("impliedVolatility", "implied_volatility", "iv") if c in df.columns), None)
    if iv_col is not None:
        iv = _numeric_series(df, iv_col, np.nan)
        invalid_iv = iv.notna() & ((iv <= 0) | (~np.isfinite(iv)))
        if invalid_iv.any():
            warnings.append(f"{int(invalid_iv.sum())} rows have invalid implied volatility.")

    is_valid = not errors and valid_strike_count > 0
    report = DataQualityReport(
        is_valid=is_valid,
        row_count=row_count,
        valid_strike_count=valid_strike_count,
        positive_oi_count=positive_oi_count,
        total_open_interest=total_oi,
        inferred_spot=inferred_spot,
        warnings=warnings,
        errors=errors,
    )
    if strict and not is_valid:
        raise DataQualityError("; ".join(errors))
    return report


def validate_ingestion_snapshot(
    df: pd.DataFrame,
    *,
    now_utc: datetime | pd.Timestamp | None = None,
    max_underlying_age_hours: float = 96.0,
    max_future_timestamp_skew_minutes: float = 5.0,
    min_oi_iv_coverage: float = 0.90,
) -> DataQualityReport:
    """
    Apply fail-closed checks to a newly fetched provider snapshot.

    The source timestamp is the timestamp of the underlying market bar/quote, not
    the local date used to partition files. Contract last-trade dates are retained
    separately because an individual option may not trade on every session.
    """
    base = validate_option_chain_df(df, strict=False)
    warnings = list(base.warnings)
    errors = list(base.errors)
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return DataQualityReport(False, 0, 0, 0, 0.0, None, warnings, errors)

    option_types = df.get("option_type", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
    invalid_types = int((~option_types.isin({"C", "P", "CALL", "PUT"})).sum())
    if invalid_types:
        errors.append(f"Refusing snapshot with {invalid_types} unrecognized option types.")

    oi_col = "openInterest" if "openInterest" in df.columns else (
        "open_interest" if "open_interest" in df.columns else None
    )
    oi = _numeric_series(df, oi_col, 0.0) if oi_col else pd.Series(0.0, index=df.index)
    if (oi < 0).any():
        errors.append("Refusing snapshot containing negative open interest.")
    total_oi = float(oi.clip(lower=0.0).fillna(0.0).sum())
    if total_oi <= 0:
        errors.append("Refusing snapshot with zero total open interest.")

    spot_col = next((c for c in ("spot_price", "underlying_price", "proxy_spot", "spot") if c in df.columns), None)
    inferred_spot = None
    if spot_col is None:
        errors.append("Missing underlying spot price; synthetic spot fallbacks are prohibited.")
    else:
        spot = _numeric_series(df, spot_col, np.nan)
        if spot.isna().any() or (~np.isfinite(spot)).any() or (spot <= 0).any():
            errors.append("Underlying spot prices must all be finite and positive.")
        else:
            unique_spots = spot.round(8).nunique()
            if unique_spots != 1:
                errors.append("Underlying spot price is inconsistent within the snapshot.")
            inferred_spot = float(spot.iloc[0])

    current = pd.Timestamp(now_utc if now_utc is not None else datetime.now(timezone.utc))
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")

    for column, label in (
        ("underlying_asof_utc", "underlying market timestamp"),
        ("chain_fetched_at_utc", "chain fetch timestamp"),
    ):
        if column not in df.columns:
            errors.append(f"Missing {label} ({column}).")
            continue
        values = pd.to_datetime(df[column], errors="coerce", utc=True)
        if values.isna().any():
            errors.append(f"Missing or invalid {label} values.")
            continue
        oldest = values.min()
        newest = values.max()
        oldest_age_hours = (current - oldest).total_seconds() / 3600.0
        newest_age_hours = (current - newest).total_seconds() / 3600.0
        if newest_age_hours < -(max_future_timestamp_skew_minutes / 60.0):
            errors.append(f"{label.capitalize()} contains a timestamp too far in the future.")
        if column == "underlying_asof_utc" and oldest_age_hours > max_underlying_age_hours:
            errors.append(
                f"Underlying market data is stale ({oldest_age_hours:.1f} hours old; "
                f"limit {max_underlying_age_hours:.1f} hours)."
            )
        if column == "chain_fetched_at_utc" and oldest_age_hours > max_underlying_age_hours:
            errors.append(
                f"Option-chain snapshot is stale ({oldest_age_hours:.1f} hours old; "
                f"limit {max_underlying_age_hours:.1f} hours)."
            )

    iv_col = next((c for c in ("impliedVolatility", "implied_volatility", "iv") if c in df.columns), None)
    if iv_col is None:
        errors.append("Missing implied volatility; GEX cannot be calculated without an IV input.")
    elif total_oi > 0:
        iv = _numeric_series(df, iv_col, np.nan)
        if not iv.dropna().empty and float(iv.dropna().median()) > 3.0:
            iv = iv / 100.0
        valid_iv = iv.notna() & np.isfinite(iv) & (iv > 0.0) & (iv <= 3.0)
        positive_oi = oi.clip(lower=0.0).fillna(0.0) > 0
        covered_oi = float(oi[positive_oi & valid_iv].clip(lower=0.0).sum())
        coverage = covered_oi / total_oi
        if coverage < min_oi_iv_coverage:
            errors.append(
                f"Only {coverage:.1%} of open interest has valid IV; "
                f"minimum required is {min_oi_iv_coverage:.1%}."
            )

    positive_oi = oi.clip(lower=0.0).fillna(0.0) > 0
    if not {"bid", "ask"}.issubset(df.columns):
        errors.append("Missing bid/ask fields; option quote shape cannot be validated.")
    else:
        bid = _numeric_series(df, "bid", np.nan)
        ask = _numeric_series(df, "ask", np.nan)
        mid = (bid + ask) / 2.0
        valid_quotes = (
            bid.notna()
            & ask.notna()
            & np.isfinite(bid)
            & np.isfinite(ask)
            & (bid >= 0)
            & (ask > 0)
            & (ask >= bid)
            & (mid > 0)
        )
        invalid_quote_count = int((~valid_quotes).sum())
        if invalid_quote_count:
            warnings.append(f"{invalid_quote_count} contracts have missing or invalid bid-ask quotes.")
        if total_oi > 0:
            quoted_oi = float(oi[positive_oi & valid_quotes].clip(lower=0.0).sum())
            quote_coverage = quoted_oi / total_oi
            if quote_coverage < 0.50:
                errors.append(
                    f"Only {quote_coverage:.1%} of open interest has a valid bid-ask quote; "
                    "minimum required is 50.0%."
                )
            elif quote_coverage < 0.80:
                warnings.append(
                    f"Only {quote_coverage:.1%} of open interest has a valid bid-ask quote; "
                    "review quote quality before interpreting the surface."
                )

    is_valid = not errors
    return DataQualityReport(
        is_valid=is_valid,
        row_count=len(df),
        valid_strike_count=base.valid_strike_count,
        positive_oi_count=base.positive_oi_count,
        total_open_interest=total_oi,
        inferred_spot=inferred_spot,
        warnings=warnings,
        errors=errors,
    )


def validate_strike_gex_df(strike_gex: pd.DataFrame, *, strict: bool = False) -> DataQualityReport:
    """Validate strike-level GEX output without assuming absent columns are scalar Series."""
    required_cols = {
        "strike", "call_oi", "put_oi", "total_oi", "call_gex", "put_gex",
        "net_gex", "spot_price", "proxy_spot",
    }
    warnings: list[str] = []
    errors: list[str] = []

    if strike_gex is None or strike_gex.empty:
        errors.append("Strike GEX DataFrame is empty.")
        report = DataQualityReport(False, 0, 0, 0, 0.0, None, warnings, errors)
        if strict:
            raise DataQualityError("; ".join(errors))
        return report

    missing = sorted(required_cols - set(strike_gex.columns))
    if missing:
        errors.append(f"Strike GEX missing columns: {missing}")

    if "net_gex" in strike_gex.columns:
        net_gex = _numeric_series(strike_gex, "net_gex", np.nan)
        non_finite_gex = int((~np.isfinite(net_gex)).sum())
        if non_finite_gex:
            errors.append(f"Found {non_finite_gex} non-finite net_gex rows.")

    total_oi_series = _numeric_series(strike_gex, "total_oi", 0.0).fillna(0.0)
    total_oi = float(total_oi_series.sum())
    positive_oi_rows = int((total_oi_series > 0).sum())
    spot = None
    if "spot_price" in strike_gex.columns:
        spot_series = _numeric_series(strike_gex, "spot_price", np.nan)
        if not spot_series.empty and spot_series.notna().all() and np.isfinite(spot_series).all():
            spot = float(spot_series.iloc[0])
        if spot is None or spot <= 0:
            errors.append("Strike GEX has missing, non-finite or non-positive spot_price values.")

    if total_oi <= 0:
        warnings.append("Aggregated strike_gex has 0 total_oi.")

    report = DataQualityReport(
        is_valid=not errors,
        row_count=len(strike_gex),
        valid_strike_count=len(strike_gex),
        positive_oi_count=positive_oi_rows,
        total_open_interest=total_oi,
        inferred_spot=spot,
        warnings=warnings,
        errors=errors,
    )
    if strict and not report.is_valid:
        raise DataQualityError("; ".join(errors))
    return report
