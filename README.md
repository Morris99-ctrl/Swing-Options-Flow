# Swing Options Flow (PulseFlow)

PulseFlow is a local Python/Streamlit research application for exploring listed options data on **GLD** and **QQQ** as proxies for XAUUSD and NAS100. It builds option-chain snapshots, calculates exploratory gamma/open-interest analytics, maps proxy strikes to reference prices, and supports a paper-trading journal.

> **Research software, not a live-trading system.** The current positioning, GEX and skew outputs are proxies based on explicit assumptions. Open interest does not reveal dealer inventory or trade direction. Do not treat these outputs as observed institutional flow or verified dealer exposure.

## Repository layout

The application lives in [options-flow-swing/](options-flow-swing/). Its module-level README contains the installation and dashboard commands.

- `ingest/`: market-data acquisition and persistence
- `enrich/`: data validation, Greeks/GEX and profile enrichment
- `signals/`: reference-level and alert calculations
- `backtest/`: historical research and paper journal
- `dashboard/`: Streamlit research interface
- `.github/workflows/`: automated compilation and regression tests

## Phase 1: data-integrity controls

The `phase-1/data-integrity` branch introduces fail-closed checks:

- No fabricated GLD/QQQ spot prices when a provider quote is missing.
- Underlying price references must have a valid source-bar timestamp and be within the configured freshness window.
- Option-chain downloads retain local fetch time, contract last-trade time, bid/ask, IV, OI and quote-shape metadata.
- Configured DTE and strike ranges are applied during ingestion.
- At least 50% of open interest must have structurally valid bid/ask quotes; coverage below 80% is flagged for review.
- Missing spot, IV or tenor inputs are not silently replaced during GEX enrichment.
- Legacy snapshots without source-time metadata are rejected for current profiles.
- Incomplete ingestion or enrichment blocks the daily pipeline from producing alerts.
- DuckDB replacement is transactional; Parquet writes use temporary files and atomic replacement.
- XAUUSD calibration requires a broker spot override or an explicitly timestamped GC-minus-XAU basis. A zero basis is not assumed.
- XAUUSD manual calibration uses only completed 5-minute GC futures bars, rejects bars more than five minutes old, and requires a UTC basis-observation time no more than 30 minutes old and within five minutes of the selected GC bar end.

### Important provider limitation

Yahoo Finance's option-chain response used here does not provide a dependable per-contract bid/ask update timestamp. PulseFlow records when it downloaded the response and separately records each contract's last-trade timestamp. **A download timestamp is not proof that every bid/ask quote was refreshed at that moment.** This limitation is surfaced in the dashboard and must be considered when interpreting option quotes.

The default maximum age for underlying bars and chain downloads is 96 hours, with a five-minute tolerance for future-dated timestamps. These are data-validity guardrails, not a claim that the underlying data is real-time.

### XAUUSD basis configuration

GC futures and XAUUSD spot are different instruments. For the scheduled EOD pipeline, configure both a measured GC-minus-broker-XAUUSD basis and the UTC timestamp when both prices were observed:

PowerShell:
```powershell
$env:PULSEFLOW_GC_XAU_BASIS = "YOUR_MEASURED_BASIS"
$env:PULSEFLOW_GC_XAU_BASIS_ASOF_UTC = "YYYY-MM-DDTHH:MM:SSZ"
python run_daily_pipeline.py
```

Replace both placeholders with a paired broker/futures observation. Use a timezone-aware UTC timestamp and the candle-end time; an M1 candle stamped 18:07 EAT ends at 15:08:00Z. Do not copy example values. The configured basis must be no more than 30 minutes old and within five minutes of the selected completed GC bar-end time. XAUUSD calibration uses only completed 5-minute GC bars, rejects bars more than five minutes past completion, and does not fall back to hourly or daily futures prices. A stale or misaligned basis blocks XAUUSD level calculation. The dashboard accepts either a current broker spot override or a manual basis with its UTC observation time.

## Run locally

See [options-flow-swing/README.md](options-flow-swing/README.md) for environment setup, dependencies, dashboard startup and the test command.

## Data and privacy

Runtime databases, raw/processed snapshots, paper journals, logs and alert histories are intentionally excluded from the current Git working tree by the root `.gitignore`. Keep local backups outside the repository before switching to this branch. See [the Phase 1 migration guide](docs/PHASE_1_DATA_MIGRATION.md).

Removing generated files from the current branch does **not** erase their copies from earlier Git commits. This branch does not rewrite public repository history.

## Validation

GitHub Actions compiles the Python project and runs `backtest/test_pipeline_quality.py` on pushes and pull requests. Passing tests validate the covered software behaviours; they do not validate live provider accuracy, profitability, or suitability for live capital.

## Scope and risk

PulseFlow currently uses ETF/index proxies and simplified positioning assumptions. It is not an institutional order-flow feed, does not establish dealer inventory, and does not submit live orders. Use it for research and paper trading only until the quantitative models, historical validation and execution/risk controls have been independently verified.
