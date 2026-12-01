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

Market data and generated runtime files should not contain credentials or webhook secrets.

## Investment Risk Notice

This software is an analytical and paper-trading tool. It does not provide investment advice or guarantee trading performance. Validate signals independently and use appropriate risk management.
