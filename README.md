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
- Gold GEX levels are derived from GLD options and mapped into an explicitly configured COMEX GC futures contract's price space; they are not COMEX GC options positioning or XAUUSD spot.
- GC and GLD references must use completed, timestamp-aligned 5-minute bars; stale or unmatched pairs fail closed. Yahoo/CME quotes may be delayed, and source timestamps/ages are displayed.
- Gold levels are GC-equivalent. Users compare them with their broker XAUUSD chart by manually subtracting the contemporaneous GC-minus-XAUUSD difference; the engine does not estimate or apply this basis.
- The active GC contract is explicit via `PULSEFLOW_GC_FUTURES_SYMBOL` (default `GCG27.CMX` for the current Phase 1.5 cutover) and must be updated when the active contract rolls.

### Important provider limitation

Yahoo Finance's option-chain response used here does not provide a dependable per-contract bid/ask update timestamp. PulseFlow records when it downloaded the response and separately records each contract's last-trade timestamp. **A download timestamp is not proof that every bid/ask quote was refreshed at that moment.** This limitation is surfaced in the dashboard and must be considered when interpreting option quotes.

The default maximum age for underlying bars and chain downloads is 96 hours, with a five-minute tolerance for future-dated timestamps. These are data-validity guardrails, not a claim that the underlying data is real-time.

### Futures-native gold reference

Gold options analytics use GLD listed-option open interest and Greeks. PulseFlow maps GLD strikes into the selected COMEX GC futures contract's price space using:

```text
GC-equivalent level = GLD option strike × (aligned GC futures close ÷ aligned GLD close)
```

GC and GLD must have completed 5-minute bars with bar-end timestamps within 5 minutes of each other. The pair may be at most 20 minutes old to accommodate delayed market data; otherwise Gold levels are blocked. Yahoo labels intraday candles by bar start, so PulseFlow derives the bar-end timestamp by adding five minutes and excludes the current in-progress candle.

The active futures contract is explicit:

```powershell
$env:PULSEFLOW_GC_FUTURES_SYMBOL = "GCG27.CMX"
```

The default is the February 2027 COMEX Gold contract for this Phase 1.5 cutover. Update it when the active/liquid GC contract rolls. Do not assume the Yahoo continuous symbol `GC=F` always refers to the same delivery month.

**Unit warning:** The resulting levels are GLD-option-derived GC futures-equivalents. They are not COMEX GC options GEX and are not XAUUSD spot levels. To compare a displayed level with your broker chart, calculate a contemporaneous basis from matching timestamps:

```text
Broker XAUUSD level = GC-equivalent level − (GC futures price − broker XAUUSD price)
```

Do not compare a delayed futures candle with a live spot quote. Gold paper-journal entry shortcuts are disabled because that journal stores broker-price units; NAS100 journaling remains unchanged.

## Run locally

See [options-flow-swing/README.md](options-flow-swing/README.md) for environment setup, dependencies, dashboard startup and the test command.

## Data and privacy

Runtime databases, raw/processed snapshots, paper journals, logs and alert histories are intentionally excluded from the current Git working tree by the root `.gitignore`. Keep local backups outside the repository before switching to this branch. See [the Phase 1 migration guide](docs/PHASE_1_DATA_MIGRATION.md).

Removing generated files from the current branch does **not** erase their copies from earlier Git commits. This branch does not rewrite public repository history.

## Validation

GitHub Actions compiles the Python project and runs `backtest/test_pipeline_quality.py` on pushes and pull requests. Passing tests validate the covered software behaviours; they do not validate live provider accuracy, profitability, or suitability for live capital.

## Scope and risk

PulseFlow currently uses ETF/index proxies and simplified positioning assumptions. It is not an institutional order-flow feed, does not establish dealer inventory, and does not submit live orders. Use it for research and paper trading only until the quantitative models, historical validation and execution/risk controls have been independently verified.
