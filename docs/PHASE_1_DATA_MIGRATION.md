# Phase 1 Data Migration Guide

This guide applies to the `phase-1/data-integrity` branch.

## 1. Back up before switching branches

The earlier repository history tracked local runtime files under `options-flow-swing/data/`, including DuckDB, Parquet snapshots, profiles, journal and log files, plus Python bytecode. Phase 1 removes those files from the branch's tracked tree and adds ignore rules.

When you pull or check out this branch, Git may remove those tracked files from your working directory if they have no local modifications. **Back up the entire `options-flow-swing/data/` directory before switching branches.**

Keep the backup outside the Git working tree. Do not commit the backup.

## 2. Treat the old database and profiles as legacy

The old snapshots predate the new `underlying_asof_utc` and `chain_fetched_at_utc` metadata. Their snapshot folder date is not enough to prove when the underlying bar was observed or when the option-chain response was downloaded.

The new enrichment process deliberately refuses to use these records to build current profiles. It does not silently retrofit current timestamps onto old data.

Recommended handling:

1. Preserve the backup as a read-only legacy research archive.
2. Do not copy the legacy DuckDB or old GEX profiles back into the active `data/processed/` path and treat them as fresh.
3. Start a clean active data store.
4. Fetch new option chains for both configured instruments.
5. Confirm that the new raw chain rows contain valid underlying and fetch timestamps before running the EOD pipeline.

Historical legacy files may still be useful for manual exploratory work, but they are not Phase 1-validated snapshots.

## 3. Refresh after installation

From the application directory:

```powershell
cd options-flow-swing
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest backtest/test_pipeline_quality.py -q
python -c "from ingest.chain_fetcher import ingest_all_swing_chains; print({k: len(v) for k, v in ingest_all_swing_chains().items()})"
```

The ingestion command must return fresh snapshots for every configured instrument. If a provider request fails, a required field is missing, a timestamp is stale, or the snapshot has zero OI/insufficient valid IV coverage, ingestion now raises an error instead of inserting a fabricated value.

Then run:

```powershell
python run_daily_pipeline.py
```

Do not use old profiles as a workaround when the fresh-data checks fail.

## 4. Configure XAUUSD calibration

GC futures are not XAUUSD spot. For the EOD pipeline, set both the measured GC-minus-broker-XAUUSD basis and its observation timestamp:

```powershell
$env:PULSEFLOW_GC_XAU_BASIS = "YOUR_MEASURED_BASIS"
$env:PULSEFLOW_GC_XAU_BASIS_ASOF_UTC = "YYYY-MM-DDTHH:MM:SSZ"
python run_daily_pipeline.py
```

Replace both placeholders with a paired observation from your broker and the same GC futures reference. The timestamp must be timezone-aware UTC. Use the candle-end time, not the candle-start label; for an M1 candle stamped 18:07 EAT, the end time is 15:08:00Z. Do not copy example values or set a zero basis without measurement.

XAUUSD calibration now uses only the latest completed 5-minute GC futures bar. Yahoo timestamps label the bar start, so PulseFlow adds five minutes to determine when the candle completed, excludes any in-progress candle, and rejects a completed bar more than 5 minutes old. There is no hourly/daily fallback for XAUUSD calibration. The manual basis must be no more than 30 minutes old and its observation time must be within 5 minutes of the selected GC bar-end timestamp. A stale or misaligned basis fails closed. In the dashboard, use the broker spot override for direct alignment, or supply both the manual basis and its UTC observation time.

## 5. Understand the timestamp fields

- `underlying_asof_utc`: timestamp of the underlying price bar used as the proxy spot reference.
- `chain_fetched_at_utc`: local UTC time when PulseFlow downloaded the option-chain response.
- `last_trade_date_utc`: the provider's last-trade timestamp for an individual contract. This is not a bid/ask quote-update timestamp.

Yahoo Finance does not provide a dependable per-contract quote-update timestamp through this integration. The current checks can reject stale underlying bars and old downloads, but they cannot prove that every bid/ask quote was refreshed at download time. Treat option quotes accordingly.

## 6. Repository-history note

Generated artifacts have been removed from the current branch tree and are ignored going forward. Their blobs remain in earlier Git commits. This Phase 1 work does not rewrite history or guarantee that previously published artifacts are inaccessible through old commits.
