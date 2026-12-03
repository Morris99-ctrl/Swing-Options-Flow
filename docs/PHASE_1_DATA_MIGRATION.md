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

## 4. Futures-native Gold levels

Gold levels are now futures-native. Set an explicit active COMEX GC contract (default for this Phase 1.5 cutover: February 2027):

```powershell
$env:PULSEFLOW_GC_FUTURES_SYMBOL = "GCG27.CMX"
python run_daily_pipeline.py
```

Update the contract symbol when the active/liquid GC month rolls. PulseFlow fetches completed 5-minute bars for that GC contract and GLD, matches their bar-end timestamps within 5 minutes, and rejects the pair if either bar is more than 20 minutes old. Yahoo labels intraday bars by their start time; PulseFlow derives the bar-end time by adding the 5-minute interval and excludes in-progress candles. There is no hourly/daily fallback for Gold mapping. A 20-minute cap accommodates a delayed market-data feed but does not make the feed real-time.

Gold levels are **GLD-option-derived GC futures-equivalents**. They are not COMEX GC options positioning and not XAUUSD spot. Users convert manually with paired timestamps:

```text
XAUUSD level = GC-equivalent level - (GC futures price - broker XAUUSD price)
```

Do not subtract a live broker spot quote from a delayed futures candle. Gold paper-journal entry shortcuts are disabled because the current journal expects broker XAUUSD price units. NAS100 remains on its existing NDX/QQQ mapping.

## 5. Understand the timestamp fields

- `underlying_asof_utc`: timestamp of the underlying price bar used as the proxy spot reference.
- `chain_fetched_at_utc`: local UTC time when PulseFlow downloaded the option-chain response.
- `last_trade_date_utc`: the provider's last-trade timestamp for an individual contract. This is not a bid/ask quote-update timestamp.

Yahoo Finance does not provide a dependable per-contract quote-update timestamp through this integration. The current checks can reject stale underlying bars and old downloads, but they cannot prove that every bid/ask quote was refreshed at download time. Treat option quotes accordingly.

## 6. Repository-history note

Generated artifacts have been removed from the current branch tree and are ignored going forward. Their blobs remain in earlier Git commits. This Phase 1 work does not rewrite history or guarantee that previously published artifacts are inaccessible through old commits.
