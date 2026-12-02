# PulseFlow Swing Options Terminal

A Streamlit dashboard for exploring XAUUSD and NAS100 swing options flow, gamma exposure, open-interest walls, skew, paper trades, and historical swing reactions.

## Features

- DTE-weighted GEX and raw net-GEX profiles
- Broker spot calibration for XAUUSD and NAS100
- Call-wall, put-wall, gamma-flip, and GEX-magnet levels
- Interactive strike-depth ladder with fresh-flow and Delta-OI indicators
- Historical wall reaction and saved-snapshot regime backtests
- Telegram and Discord swing briefs
- Multi-day paper-trade journal with proxy-based MTM
- Dark, responsive, high-performance dashboard interface

## Requirements

- Python 3.11 or newer
- Internet access for live proxy and market data

## Installation

```powershell
cd options-flow-swing
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install pytest
```

## Run the Dashboard

```powershell
streamlit run dashboard/app.py
```

Open the local URL displayed by Streamlit, normally `http://localhost:8501`.

## Run the EOD Pipeline

```powershell
python run_daily_pipeline.py
```

To dispatch Telegram and Discord alerts:

```powershell
python run_daily_pipeline.py --notify
```

## Environment Variables

Optional webhook integrations:

```text
TELEGRAM_BOT_TOKEN
TELEGRAM_CHAT_ID
DISCORD_WEBHOOK_URL
```

## Tests

```powershell
python -m pytest backtest/test_pipeline_quality.py -q
```

## Data and Storage

The application stores generated market data and journals beneath `data/`:

- `data/raw/` - downloaded option-chain snapshots
- `data/processed/options_flow.duckdb` - raw and contract data
- `data/processed/gex_profiles/` - enriched strike GEX profiles
- `data/processed/paper_trade_journal.csv` - paper-trade records
- `data/processed/audit/` - enrichment manifests
- `data/processed/*.jsonl` - alert and signal history

Runtime data under `data/raw/` and `data/processed/` is local-only and excluded from Git. Before switching to the Phase 1 branch, back up any existing `data/` directory because Git may remove files that were previously tracked.

Legacy snapshots without `underlying_asof_utc` and `chain_fetched_at_utc` are intentionally blocked from current profiles. Refresh both option chains after migration; do not restore the old DuckDB file into the active runtime path and treat it as fresh.

Gold analytics are now futures-native. PulseFlow scales GLD option strikes into the explicitly configured COMEX GC contract's price space using matched completed 5-minute GC and GLD bars. No GC-minus-XAUUSD basis is configured or applied by the engine.

```powershell
$env:PULSEFLOW_GC_FUTURES_SYMBOL = "GCG27.CMX"
python run_daily_pipeline.py
```

The default contract for this Phase 1.5 cutover is February 2027. Update the symbol when the active GC contract rolls. Both GC and GLD 5-minute bars must be completed, their bar-end timestamps must be within 5 minutes, and both bars must be no more than 20 minutes old. The feed may be delayed; the dashboard shows the selected bar times and ages. In-progress, stale or unmatched pairs block Gold levels.

The displayed Gold levels are **GLD-option-derived GC futures-equivalents**, not COMEX GC options positioning and not broker XAUUSD spot. Convert them manually using matching-time prices: `XAUUSD level = GC-equivalent level - (GC price - broker XAUUSD price)`. Do not compare a delayed GC candle with a live spot quote. Gold paper-journal entry shortcuts are disabled because that journal stores broker XAUUSD price units.

Yahoo Finance does not supply reliable per-contract bid/ask update timestamps in this integration. The recorded chain fetch time is the local download time; `lastTradeDate` records the last transaction, not the quote update. The ingestion gate rejects less than 50% open-interest-weighted bid/ask coverage and warns below 80%.

Market data and generated runtime files should not contain credentials or webhook secrets.

## Investment Risk Notice

This software is an analytical and paper-trading tool. It does not provide investment advice or guarantee trading performance. Validate signals independently and use appropriate risk management.
