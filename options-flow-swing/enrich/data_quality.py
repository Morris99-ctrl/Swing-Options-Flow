

from __future__ import annotations

from dataclasses import dataclass, field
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
    """Raised when incoming option-chain data fails hard schema/sanity checks."""


def validate_option_chain_df(
    df: pd.DataFrame,
    *,
    strict: bool = False,
    min_positive_oi: float = 1.0,
) -> DataQualityReport:
    """
    Validates an option-chain DataFrame across both raw DuckDB schema
    (`openInterest`, `expiry`, `'C'`/`'P'`) and normalized/enriched schemas.
    """
    warnings: list[str] = []
    errors: list[str] = []

    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        errors.append("Option chain DataFrame is empty or None.")
        report = DataQualityReport(
            is_valid=False,
            row_count=0,
            valid_strike_count=0,
            positive_oi_count=0,
            total_open_interest=0.0,
            inferred_spot=None,
            warnings=warnings,
            errors=errors,
        )
        if strict:
            raise DataQualityError("; ".join(errors))
        return report

    row_count = len(df)

    # 1. Required core fields
    if "strike" not in df.columns:
        errors.append("Missing required column: 'strike'.")
    if "option_type" not in df.columns:
        errors.append("Missing required column: 'option_type'.")

    oi_col = (
        "openInterest"
        if "openInterest" in df.columns
        else ("open_interest" if "open_interest" in df.columns else None)
    )
    if oi_col is None:
        errors.append("Missing open interest column ('openInterest' or 'open_interest').")

    # 2. Strike sanity
    strikes = pd.to_numeric(df["strike"], errors="coerce") if "strike" in df.columns else pd.Series(dtype=float)
    valid_strike_mask = strikes.notna() & np.isfinite(strikes) & (strikes > 0)
    valid_strike_count = int(valid_strike_mask.sum())
    if valid_strike_count == 0:
        errors.append("No positive finite strike prices found.")
    elif valid_strike_count < row_count:
        warnings.append(f"Dropped/invalid strikes on {row_count - valid_strike_count} of {row_count} rows.")

    # 3. Option type sanity
    if "option_type" in df.columns:
        opt_norm = df["option_type"].astype(str).str.upper().str.strip()
        valid_opt_mask = opt_norm.isin({"C", "P", "CALL", "PUT"})
        invalid_opt_count = int((~valid_opt_mask).sum())
        if invalid_opt_count > 0:
            warnings.append(f"Unrecognized option_type on {invalid_opt_count} rows.")

    # 4. Open interest sanity
    if oi_col is not None:
        oi_num = pd.to_numeric(df[oi_col], errors="coerce")
        neg_oi_count = int((oi_num < 0).fillna(False).sum())
        if neg_oi_count > 0:
            warnings.append(f"Negative open interest found on {neg_oi_count} rows; will clamp to 0.")
        oi_clean = oi_num.clip(lower=0.0).fillna(0.0)
        positive_oi_count = int((oi_clean > 0).sum())
        total_oi = float(oi_clean.sum())
        if total_oi < min_positive_oi:
            warnings.append(f"Total open interest is {total_oi:.0f} (below threshold {min_positive_oi:.0f}).")
    else:
        positive_oi_count = 0
        total_oi = 0.0

    # 5. Spot & IV sanity
    inferred_spot: float | None = None
    for col in ("spot_price", "proxy_spot", "underlying_price", "spot"):
        if col in df.columns:
            spot_vals = pd.to_numeric(df[col], errors="coerce")
            spot_vals = spot_vals[spot_vals.notna() & np.isfinite(spot_vals) & (spot_vals > 0)]
            if not spot_vals.empty:
                inferred_spot = float(spot_vals.iloc[0])
                break
    if inferred_spot is None:
        warnings.append("No positive spot_price/proxy_spot column value present; fallback spot inference will be used.")

    iv_col = next((c for c in ("impliedVolatility", "implied_volatility", "iv") if c in df.columns), None)
    if iv_col is not None:
        iv_vals = pd.to_numeric(df[iv_col], errors="coerce").dropna()
        if not iv_vals.empty and ((iv_vals <= 0) | (~np.isfinite(iv_vals))).any():
            warnings.append("Non-positive or non-finite implied volatility values detected; clamping/defaulting.")

    is_valid = len(errors) == 0 and valid_strike_count > 0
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


def validate_strike_gex_df(strike_gex: pd.DataFrame, *, strict: bool = False) -> DataQualityReport:
    """Validates strike-level GEX output before chart rendering, backtesting, or Parquet persistence."""
    required_cols = {"strike", "call_oi", "put_oi", "total_oi", "call_gex", "put_gex", "net_gex", "spot_price", "proxy_spot"}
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

    non_finite_gex = int((~np.isfinite(pd.to_numeric(strike_gex.get("net_gex", np.nan), errors="coerce"))).sum()) if "net_gex" in strike_gex.columns else 0
    if non_finite_gex > 0:
        errors.append(f"Found {non_finite_gex} non-finite net_gex rows.")

    total_oi = float(pd.to_numeric(strike_gex.get("total_oi", 0.0), errors="coerce").fillna(0.0).sum())
    pos_oi_rows = int((pd.to_numeric(strike_gex.get("total_oi", 0.0), errors="coerce").fillna(0.0) > 0).sum())
    spot = float(pd.to_numeric(strike_gex["spot_price"], errors="coerce").iloc[0]) if "spot_price" in strike_gex.columns and not strike_gex.empty else None

    if total_oi <= 0:
        warnings.append("Aggregated strike_gex has 0 total_oi.")

    is_valid = len(errors) == 0
    report = DataQualityReport(
        is_valid=is_valid,
        row_count=len(strike_gex),
        valid_strike_count=len(strike_gex),
        positive_oi_count=pos_oi_rows,
        total_open_interest=total_oi,
        inferred_spot=spot,
        warnings=warnings,
        errors=errors,
    )
    if strict and not is_valid:
        raise DataQualityError("; ".join(errors))
    return report

