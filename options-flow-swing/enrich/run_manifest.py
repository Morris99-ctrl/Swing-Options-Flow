

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid
import pandas as pd

DEFAULT_MANIFEST_PATH = Path("data/processed/audit/enrichment_runs.jsonl")


@dataclass(frozen=True)
class EnrichmentRunRecord:
    run_id: str
    recorded_at_utc: str
    target_symbol: str
    proxy_symbol: str
    requested_snapshot_date: str
    effective_snapshot_date: str
    is_fallback_snapshot: bool
    row_count: int
    total_open_interest: float
    spot_price: float | None
    status: str
    quality_warnings: list[str] = field(default_factory=list)


def build_enrichment_run_record(
    *,
    target_symbol: str,
    proxy_symbol: str,
    requested_snapshot_date: str,
    effective_snapshot_date: str,
    strike_gex: pd.DataFrame,
    quality_warnings: list[str] | None = None,
    run_id: str | None = None,
) -> EnrichmentRunRecord:
    req_str = str(requested_snapshot_date)
    eff_str = str(effective_snapshot_date)
    is_empty = strike_gex is None or strike_gex.empty

    row_count = 0 if is_empty else int(len(strike_gex))
    total_oi = (
        0.0
        if is_empty or "total_oi" not in strike_gex.columns
        else float(pd.to_numeric(strike_gex["total_oi"], errors="coerce").fillna(0.0).sum())
    )
    spot_price = (
        None
        if is_empty or "spot_price" not in strike_gex.columns
        else float(pd.to_numeric(strike_gex["spot_price"], errors="coerce").iloc[0])
    )
    is_fallback = (
        bool(pd.Series(strike_gex["is_fallback_snapshot"]).fillna(False).any())
        if (not is_empty and "is_fallback_snapshot" in strike_gex.columns)
        else (eff_str != req_str)
    )

    return EnrichmentRunRecord(
        run_id=run_id or uuid.uuid4().hex,
        recorded_at_utc=datetime.now(timezone.utc).isoformat(),
        target_symbol=target_symbol,
        proxy_symbol=proxy_symbol,
        requested_snapshot_date=req_str,
        effective_snapshot_date=eff_str,
        is_fallback_snapshot=is_fallback,
        row_count=row_count,
        total_open_interest=total_oi,
        spot_price=spot_price,
        status="SUCCESS" if row_count > 0 else "EMPTY_OR_SKIPPED",
        quality_warnings=list(quality_warnings or []),
    )


def append_run_manifest(
    record: EnrichmentRunRecord,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Path:
    """Appends one JSONL audit record for an enrichment run."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record), sort_keys=True) + "\n")
    return manifest_path


def load_run_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> pd.DataFrame:
    """Loads the enrichment audit trail into a DataFrame for inspection or UI display."""
    if not manifest_path.exists():
        return pd.DataFrame()
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return pd.DataFrame(rows)

