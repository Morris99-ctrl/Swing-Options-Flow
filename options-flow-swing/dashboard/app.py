

from dataclasses import asdict
import json
from pathlib import Path
import sys
import textwrap

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from backtest.paper_journal import (
    calculate_risk_position_size,
    close_paper_trade,
    evaluate_open_trades_against_proxy,
    open_paper_trade,
)
from backtest.swing_backtest import evaluate_historical_wall_reactions, run_swing_regime_backtest
from config.settings import (
    GOLD_FUTURES_SYMBOL,
    MAX_CHAIN_AGE_HOURS,
    MAX_FUTURE_TIMESTAMP_SKEW_MINUTES,
    MAX_UNDERLYING_AGE_HOURS,
    SWING_INSTRUMENTS,
)
from enrich.data_quality import DataQualityError
from enrich.gold_flow_enrichment import SkewRegime
from enrich.greeks_and_gex import run_enrichment_for_latest_snapshot
from enrich.swing_profile_builder import build_enriched_strike_profile
from ingest.chain_fetcher import ingest_all_swing_chains
from signals.alerts import (
    evaluate_swing_alerts,
    format_daily_swing_brief,
    log_alerts,
    send_discord_alert,
    send_telegram_alert,
)
from signals.swing_levels import SwingLevelSummary, classify_call_wall_action, compute_swing_levels

st.set_page_config(
    page_title="PulseFlow | Swing Options Terminal",
    page_icon="⚡",
    layout="wide",
)

for key, default in [
    ("journal_entry_px", None),
    ("journal_target_px", None),
    ("journal_stop_px", None),
    ("last_selected_strike_msg", ""),
    ("active_journal_symbol", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

SLEEK_3D_STYLES = textwrap.dedent(
    """
    <style>
    :root {
        color-scheme: dark;
        --cyan: #22d3ee;
        --violet: #8b5cf6;
        --emerald: #34d399;
        --pink: #fb7185;
    }
    html {
        scroll-behavior: smooth;
        scrollbar-gutter: stable;
    }
    body {
        overflow-y: scroll;
    }
    * {
        -webkit-font-smoothing: antialiased;
        text-rendering: optimizeLegibility;
    }
    ::-webkit-scrollbar {
        width: 10px;
        height: 10px;
    }
    ::-webkit-scrollbar-track {
        background: rgba(6, 9, 17, 0.8);
    }
    ::-webkit-scrollbar-thumb {
        background: linear-gradient(180deg, #22d3ee, #6366f1);
        border-radius: 999px;
        border: 2px solid rgba(6, 9, 17, 0.8);
    }
    .stApp {
        background:
            radial-gradient(circle at 12% -10%, rgba(34, 211, 238, 0.20), transparent 34%),
            radial-gradient(circle at 92% 4%, rgba(139, 92, 246, 0.18), transparent 38%),
            radial-gradient(circle at 52% 100%, rgba(16, 185, 129, 0.07), transparent 42%),
            linear-gradient(145deg, #050713 0%, #080d1a 48%, #0a0920 100%);
        color: #f1f5f9;
        background-attachment: fixed;
    }
    .block-container {
        max-width: 1800px;
        padding-top: 1.35rem;
        padding-bottom: 4rem;
    }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stSidebar"] {
        background:
            linear-gradient(180deg, rgba(10, 16, 31, 0.98), rgba(7, 9, 20, 0.98));
        border-right: 1px solid rgba(34, 211, 238, 0.12);
        box-shadow: 20px 0 50px rgba(0, 0, 0, 0.22);
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
    [data-testid="stSidebar"] hr { border-color: rgba(148, 163, 184, 0.12); }
    [data-testid="stSidebar"] h2 { letter-spacing: -0.02em; }
    .stTabs [data-baseweb="tab-list"] {
        position: sticky;
        top: 8px;
        z-index: 30;
        gap: 6px;
        background: rgba(12, 18, 35, 0.94);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        padding: 7px;
        border-radius: 16px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.34);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 11px;
        padding: 9px 14px;
        color: #94a3b8;
        font-weight: 600;
        transition: color 160ms ease, background 160ms ease, transform 160ms ease;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(34, 211, 238, 0.28), rgba(139, 92, 246, 0.26)) !important;
        color: #f8fafc !important;
        border: 1px solid rgba(34, 211, 238, 0.42) !important;
        box-shadow: 0 8px 22px rgba(34, 211, 238, 0.10);
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #e2e8f0;
        transform: translateY(-1px);
    }
    .hero-shell {
        position: relative;
        border-radius: 20px;
        padding: 20px 24px;
        margin-bottom: 16px;
        background:
            radial-gradient(circle at 8% 15%, rgba(34, 211, 238, 0.18), transparent 45%),
            radial-gradient(circle at 92% 20%, rgba(139, 92, 246, 0.22), transparent 45%),
            linear-gradient(145deg, rgba(15, 23, 42, 0.96), rgba(7, 11, 20, 0.98));
        border: 1px solid rgba(34, 211, 238, 0.16);
        box-shadow:
            0 24px 48px -18px rgba(0, 0, 0, 0.92),
            0 0 40px rgba(34, 211, 238, 0.05),
            inset 0 1px 0 rgba(255, 255, 255, 0.18);
        overflow: hidden;
        isolation: isolate;
    }
    .hero-shell::after {
        content: "";
        position: absolute;
        right: -80px;
        top: -130px;
        width: 240px;
        height: 240px;
        border-radius: 999px;
        background: conic-gradient(from 20deg, rgba(34,211,238,.34), rgba(139,92,246,.20), transparent 58%);
        filter: blur(18px);
        z-index: -1;
        animation: pulseGlow 7s ease-in-out infinite;
    }
    @keyframes pulseGlow {
        50% { transform: scale(1.12) rotate(18deg); opacity: .72; }
    }
    .hero-title {
        font-size: 27px;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #f8fafc;
        margin: 0;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 13px;
        margin-top: 5px;
    }
    .swing-grid {
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 14px;
        margin: 12px 0 16px 0;
    }
    .glossy-card {
        position: relative;
        border-radius: 16px;
        padding: 16px 18px;
        background:
            linear-gradient(150deg, rgba(17, 26, 46, 0.94), rgba(8, 13, 24, 0.98));
        border: 1px solid rgba(148, 163, 184, 0.16);
        box-shadow:
            0 16px 32px -12px rgba(0, 0, 0, 0.88),
            inset 0 1px 0 rgba(255, 255, 255, 0.20);
        transition: transform 180ms cubic-bezier(.2,.8,.2,1), box-shadow 180ms ease, border-color 180ms ease;
        overflow: hidden;
        will-change: transform;
    }
    .glossy-card::before {
        content: "";
        position: absolute;
        top: -48%;
        left: -20%;
        width: 140%;
        height: 85%;
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.0));
        transform: rotate(-7deg);
        pointer-events: none;
    }
    .glossy-card:hover {
        transform: translateY(-5px) scale(1.008);
        border-color: rgba(34, 211, 238, 0.50);
        box-shadow:
            0 24px 40px -14px rgba(0, 0, 0, 0.95),
            0 0 28px rgba(34, 211, 238, 0.13),
            inset 0 1px 0 rgba(255, 255, 255, 0.30);
    }
    .card-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .card-value {
        font-size: 22px;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }
    .card-sub {
        margin-top: 6px;
        font-size: 12px;
        font-weight: 600;
        color: #22d3ee;
    }
    .regime-banner {
        border-radius: 14px;
        padding: 12px 16px;
        margin-bottom: 16px;
        background: linear-gradient(90deg, rgba(12, 19, 34, 0.95), rgba(19, 30, 52, 0.88));
        border: 1px solid rgba(148, 163, 184, 0.18);
        box-shadow: 0 12px 26px -12px rgba(0, 0, 0, 0.82), inset 0 1px 0 rgba(255, 255, 255, 0.14);
        color: #e2e8f0;
        font-size: 13.5px;
        line-height: 1.5;
    }
    .accent-pos { color: #34d399; }
    .accent-neg { color: #fb7185; }
    .accent-warn { color: #38bdf8; }
    .stButton > button,
    .stFormSubmitButton > button {
        border-radius: 11px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96), rgba(30, 41, 59, 0.92));
        color: #f8fafc;
        font-weight: 700;
        box-shadow: 0 8px 18px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255,255,255,.10);
        transition: transform 140ms ease, border-color 140ms ease, box-shadow 140ms ease;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        transform: translateY(-2px);
        border-color: rgba(34, 211, 238, 0.55);
        box-shadow: 0 12px 24px rgba(0, 0, 0, 0.34), 0 0 18px rgba(34, 211, 238, 0.10);
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div {
        border-radius: 10px !important;
        border-color: rgba(148, 163, 184, 0.20) !important;
        background: rgba(10, 16, 30, 0.88) !important;
        transition: border-color 140ms ease, box-shadow 140ms ease;
    }
    [data-baseweb="select"] > div:focus-within,
    [data-baseweb="input"] > div:focus-within,
    [data-baseweb="textarea"] > div:focus-within {
        border-color: rgba(34, 211, 238, 0.72) !important;
        box-shadow: 0 0 0 3px rgba(34, 211, 238, 0.08) !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148, 163, 184, 0.14);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 16px 32px rgba(0, 0, 0, 0.20);
    }
    [data-testid="stAlert"] {
        border-radius: 13px;
        border-width: 1px;
        backdrop-filter: blur(10px);
    }
    [data-testid="stForm"] {
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 18px;
        background: linear-gradient(145deg, rgba(13, 20, 36, 0.92), rgba(8, 13, 24, 0.94));
        box-shadow: 0 18px 38px rgba(0, 0, 0, 0.25);
    }
    @media (max-width: 1100px) {
        .swing-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    </style>
    """
).strip()


def apply_sleek_plotly_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 480) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_dark",
        paper_bgcolor="rgba(8, 13, 24, 0.92)",
        plot_bgcolor="rgba(10, 16, 30, 0.85)",
        font=dict(color="#e2e8f0"),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.10)",
            zerolinecolor="rgba(148, 163, 184, 0.22)",
            tickformat=",",
        ),
        yaxis=dict(gridcolor="rgba(148, 163, 184, 0.10)", zerolinecolor="rgba(148, 163, 184, 0.22)"),
        margin=dict(l=55, r=25, t=55, b=50),
    )
    return fig


def render_sleek_header_and_kpis(
    summary: SwingLevelSummary,
    swing_gex_m: float,
    skew: SkewRegime,
    call_wall_tag: str,
    call_wall_note: str,
) -> None:
    flip_val = f"{summary.gamma_flip_broker:,.2f}" if summary.gamma_flip_broker else "N/A"
    flip_sub = f"{summary.proxy_symbol} {summary.gamma_flip_proxy}" if summary.gamma_flip_proxy else "No flip"
    is_pos = swing_gex_m >= 0
    gex_class = "accent-pos" if is_pos else "accent-neg"
    gex_mode = f"{'Positive' if is_pos else 'Negative'} · Swing GEX ${swing_gex_m:,.2f}M"
    gex_source_label = "GLD Proxy " if summary.target_symbol == "XAUUSD" else ""
    rr_str = f"{skew.rr_25d:+.2%}" if skew.rr_25d is not None else "N/A"

    st.markdown(SLEEK_3D_STYLES, unsafe_allow_html=True)

    html = textwrap.dedent(
        f"""
        <div class="hero-shell">
          <div class="hero-title">Swing Options Flow Terminal · {("Gold Options Proxy" if summary.target_symbol == "XAUUSD" else summary.target_symbol)}</div>
          <div class="hero-sub">
            DTE-Weighted GEX, ΔOI &amp; Skew via <b>{summary.proxy_symbol}</b> ·
            mapped reference: <b>{summary.reference_symbol}</b> · Snapshot: <b>{summary.snapshot_date}</b> ·
            Skew: <b>{skew.label}</b> (RR: <b>{rr_str}</b>)
          </div>
        </div>
        <div class="swing-grid">
          <div class="glossy-card">
            <div class="card-label">{summary.reference_symbol} Reference</div>
            <div class="card-value">{summary.broker_spot_est:,.2f}</div>
            <div class="card-sub">{summary.proxy_symbol} {summary.proxy_spot:,.2f} · ×{summary.conversion_ratio:.4f}</div>
          </div>
          <div class="glossy-card">
            <div class="card-label">{gex_source_label}Net GEX ($M / 1%)</div>
            <div class="card-value {gex_class}">${summary.total_net_gex_m:,.2f}M</div>
            <div class="card-sub {gex_class}">{gex_mode}</div>
          </div>
          <div class="glossy-card">
            <div class="card-label">Gamma Flip</div>
            <div class="card-value accent-warn">{flip_val}</div>
            <div class="card-sub">{flip_sub}</div>
          </div>
          <div class="glossy-card">
            <div class="card-label">Call Wall ({call_wall_tag})</div>
            <div class="card-value accent-pos">{summary.call_wall_broker:,.2f}</div>
            <div class="card-sub">{summary.proxy_symbol} {summary.call_wall_proxy} · {call_wall_tag}</div>
          </div>
          <div class="glossy-card">
            <div class="card-label">Put Wall</div>
            <div class="card-value accent-neg">{summary.put_wall_broker:,.2f}</div>
            <div class="card-sub">{summary.proxy_symbol} {summary.put_wall_proxy} · P/C {summary.put_call_oi_ratio:.2f}</div>
          </div>
        </div>
        <div class="regime-banner">
          <b>Active Swing Regime:</b> <span class="{gex_class}"><b>{summary.regime}</b></span>
          &nbsp;|&nbsp; <b>Top GEX Magnet:</b> <b>{summary.top_gex_magnet_broker:,.2f}</b>
          ({summary.proxy_symbol} {summary.top_gex_magnet_proxy})
          &nbsp;|&nbsp; <b>Call Wall Playbook:</b> <span class="accent-warn"><b>{call_wall_tag}</b></span> — {call_wall_note}
        </div>
        """
    ).strip()
    st.markdown(html, unsafe_allow_html=True)
    if summary.target_symbol == "XAUUSD":
        st.warning(
            f"Gold levels are GLD-option-derived {summary.reference_symbol} futures equivalents, not "
            "XAUUSD spot prices or COMEX GC options positioning. Manually translate them using your "
            "contemporaneous broker GC−XAUUSD difference."
        )
        st.caption(
            f"GC bar end: {summary.reference_asof_utc} ({summary.reference_age_minutes:.1f} minutes old) · "
            f"GLD bar end: {summary.proxy_asof_utc} ({summary.proxy_age_minutes:.1f} minutes old)"
        )


def render_3d_strike_ladder(
    strike_gex: pd.DataFrame,
    summary: SwingLevelSummary,
    use_swing_gex: bool = True,
    max_rows: int = 18,
) -> None:
    """Renders an interactive 3D strike depth ladder with DTE-weighted GEX, ΔOI, and fresh-flow tags."""
    df = strike_gex.copy()
    df["dist_pct"] = ((df["reference_level"] - summary.broker_spot_est) / summary.broker_spot_est) * 100.0
    df = df.reindex(df["dist_pct"].abs().sort_values().index).head(max_rows)
    df = df.sort_values("reference_level", ascending=False).reset_index(drop=True)

    gex_col = "swing_gex" if (use_swing_gex and "swing_gex" in df.columns) else "net_gex"
    max_abs_gex = max(float(df[gex_col].abs().max()), 1.0)
    max_total_oi = max(float(df["total_oi"].max()), 1.0)

    ladder_rows = []
    for _, r in df.iterrows():
        lvl = float(r["reference_level"])
        strike_val = float(r["strike"])
        gex_val = float(r[gex_col])
        gex_m = gex_val / 1e6
        gex_pct = min(100.0, (abs(gex_val) / max_abs_gex) * 100.0)
        oi_pct = min(100.0, (float(r["total_oi"]) / max_total_oi) * 100.0)
        dist = float(r["dist_pct"])
        d_call = int(float(r.get("delta_call_oi", 0.0)))
        d_put = int(float(r.get("delta_put_oi", 0.0)))
        d_net = int(float(r.get("net_delta_oi", d_call - d_put)))
        fresh = bool(r.get("has_fresh_flow", False))

        tags = []
        if abs(lvl - summary.call_wall_broker) < 1e-6:
            tags.append("CALL WALL")
        if abs(lvl - summary.put_wall_broker) < 1e-6:
            tags.append("PUT WALL")
        if summary.gamma_flip_broker and abs(lvl - summary.gamma_flip_broker) <= (summary.broker_spot_est * 0.0025):
            tags.append("FLIP ZONE")
        if abs(lvl - summary.top_gex_magnet_broker) < 1e-6:
            tags.append("MAGNET")
        if fresh:
            tags.append("FRESH FLOW")

        ladder_rows.append(
            {
                "reference_level": round(lvl, 2),
                "proxy_strike": round(strike_val, 2),
                "dist_pct": round(dist, 2),
                "gex_m": round(gex_m, 2),
                "gex_pct": round(gex_pct, 1),
                "call_oi": int(r["call_oi"]),
                "put_oi": int(r["put_oi"]),
                "delta_call_oi": d_call,
                "delta_put_oi": d_put,
                "net_delta_oi": d_net,
                "oi_pct": round(oi_pct, 1),
                "tags": tags,
            }
        )

    gex_metric_label = "Swing GEX (DTE-Wt)" if use_swing_gex else "Raw Net GEX"
    payload_json = json.dumps(
        {
            "symbol": summary.reference_symbol,
            "proxy": summary.proxy_symbol,
            "spot": summary.broker_spot_est,
            "regime": summary.regime,
            "gex_label": gex_metric_label,
            "rows": ladder_rows,
        }
    )

    html_widget = textwrap.dedent(
        f"""
        <!DOCTYPE html>
        <html>
        <head>
          <style>
            body {{
              margin: 0;
              padding: 6px;
              background: transparent;
              font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
              color: #e2e8f0;
            }}
            .ladder-wrap {{
              border-radius: 18px;
              padding: 16px;
              background: linear-gradient(155deg, rgba(12, 19, 34, 0.96), rgba(6, 10, 19, 0.99));
              border: 1px solid rgba(148, 163, 184, 0.18);
              box-shadow: 0 24px 48px -16px rgba(0, 0, 0, 0.92), inset 0 1px 0 rgba(255, 255, 255, 0.15);
            }}
            .ladder-top {{
              display: flex;
              justify-content: space-between;
              align-items: center;
              flex-wrap: wrap;
              gap: 10px;
              margin-bottom: 12px;
            }}
            .ladder-title {{
              font-size: 15px;
              font-weight: 700;
              color: #f8fafc;
            }}
            .filter-btns {{
              display: flex;
              gap: 6px;
            }}
            .btn-3d {{
              cursor: pointer;
              border: 1px solid rgba(148, 163, 184, 0.22);
              border-radius: 10px;
              padding: 6px 12px;
              font-size: 12px;
              font-weight: 600;
              color: #cbd5e1;
              background: linear-gradient(180deg, rgba(24, 36, 61, 0.9), rgba(12, 19, 34, 0.98));
              box-shadow: 0 6px 14px rgba(0, 0, 0, 0.5), inset 0 1px 0 rgba(255, 255, 255, 0.16);
              transition: transform 0.14s ease, border-color 0.14s ease;
            }}
            .btn-3d:hover {{
              transform: translateY(-2px);
              border-color: #22d3ee;
            }}
            .btn-3d.active {{
              background: linear-gradient(180deg, #06b6d4, #0284c7);
              border-color: #67e8f9;
              color: #ffffff;
            }}
            .inspector-bar {{
              border-radius: 12px;
              padding: 10px 14px;
              margin-bottom: 12px;
              font-size: 12.5px;
              background: rgba(15, 25, 45, 0.78);
              border: 1px solid rgba(34, 211, 238, 0.24);
              display: flex;
              justify-content: space-between;
              flex-wrap: wrap;
              gap: 8px;
              align-items: center;
            }}
            .rows-box {{
              max-height: 360px;
              overflow-y: auto;
              padding-right: 4px;
            }}
            .step-row {{
              display: grid;
              grid-template-columns: 112px 78px 1.25fr 1.15fr 145px;
              align-items: center;
              gap: 10px;
              padding: 8px 12px;
              margin-bottom: 7px;
              border-radius: 12px;
              background: linear-gradient(90deg, rgba(16, 26, 46, 0.85), rgba(9, 15, 28, 0.94));
              border: 1px solid rgba(148, 163, 184, 0.12);
              box-shadow: 0 8px 16px -8px rgba(0, 0, 0, 0.75), inset 0 1px 0 rgba(255, 255, 255, 0.09);
              transform: perspective(850px) rotateX(1.5deg);
              transition: transform 0.16s ease, border-color 0.16s ease;
              font-size: 12px;
              cursor: pointer;
            }}
            .step-row:hover {{
              transform: perspective(850px) rotateX(0deg) translateX(3px);
              border-color: rgba(34, 211, 238, 0.55);
            }}
            .bar-track {{
              height: 10px;
              border-radius: 999px;
              background: rgba(5, 9, 18, 0.95);
              overflow: hidden;
              box-shadow: inset 0 1px 3px rgba(0, 0, 0, 0.85);
            }}
            .bar-gex-pos {{
              height: 100%;
              border-radius: 999px;
              background: linear-gradient(90deg, #10b981, #34d399);
              box-shadow: 0 0 10px rgba(52, 211, 153, 0.4);
            }}
            .bar-gex-neg {{
              height: 100%;
              border-radius: 999px;
              background: linear-gradient(90deg, #f43f5e, #fb7185);
              box-shadow: 0 0 10px rgba(251, 113, 133, 0.4);
            }}
            .bar-oi {{
              height: 100%;
              border-radius: 999px;
              background: linear-gradient(90deg, #3b82f6, #22d3ee);
            }}
            .badge {{
              display: inline-block;
              padding: 2px 6px;
              border-radius: 6px;
              font-size: 10px;
              font-weight: 700;
              margin-left: 4px;
              background: rgba(34, 211, 238, 0.15);
              color: #67e8f9;
              border: 1px solid rgba(34, 211, 238, 0.35);
            }}
            .badge.fresh {{
              background: rgba(16, 185, 129, 0.18);
              color: #6ee7b7;
              border-color: rgba(52, 211, 153, 0.45);
            }}
          </style>
        </head>
        <body>
          <div class="ladder-wrap">
            <div class="ladder-top">
              <div class="ladder-title">🧊 3D Strike Depth Ladder · {summary.reference_symbol} ({gex_metric_label})</div>
              <div class="filter-btns">
                <button class="btn-3d active" id="btnAll" onclick="setFilter('ALL')">All Nearby</button>
                <button class="btn-3d" id="btnPos" onclick="setFilter('POS')">+GEX</button>
                <button class="btn-3d" id="btnNeg" onclick="setFilter('NEG')">-GEX</button>
                <button class="btn-3d" id="btnFresh" onclick="setFilter('FRESH')">Fresh ΔOI</button>
                <button class="btn-3d" id="btnKey" onclick="setFilter('KEY')">Walls/Key</button>
              </div>
            </div>
            <div class="inspector-bar" id="inspector">
              <span>Hover or click any strike row to inspect {gex_metric_label}, OI &amp; daily ΔOI.</span>
              <span style="color:#22d3ee;font-weight:700;">{summary.regime}</span>
            </div>
            <div class="rows-box" id="ladderRows"></div>
          </div>
          <script>
            const DATA = {payload_json};
            let currentFilter = 'ALL';

            function setFilter(mode) {{
              currentFilter = mode;
              document.querySelectorAll('.btn-3d').forEach(b => b.classList.remove('active'));
              const mapBtn = {{ ALL: 'btnAll', POS: 'btnPos', NEG: 'btnNeg', FRESH: 'btnFresh', KEY: 'btnKey' }};
              document.getElementById(mapBtn[mode]).classList.add('active');
              renderRows();
            }}

            function fmtSigned(n) {{
              return n >= 0 ? `+${{n.toLocaleString()}}` : n.toLocaleString();
            }}

            function inspectRow(r) {{
              const signStr = r.dist_pct >= 0 ? `+${{r.dist_pct}}%` : `${{r.dist_pct}}%`;
              const tagText = r.tags.length ? ` · [${{r.tags.join(', ')}}]` : '';
              document.getElementById('inspector').innerHTML =
                `<span><b>${{DATA.symbol}} ${{r.reference_level.toLocaleString()}}</b> (${{DATA.proxy}} ${{r.proxy_strike}} | ${{signStr}} vs reference)${{tagText}}</span>` +
                `<span>${{DATA.gex_label}}: <b>$${{r.gex_m}}M</b> · OI: <b>${{(r.call_oi + r.put_oi).toLocaleString()}}</b> · ΔCall: <b>${{fmtSigned(r.delta_call_oi)}}</b> / ΔPut: <b>${{fmtSigned(r.delta_put_oi)}}</b></span>`;
            }}

            function renderRows() {{
              const box = document.getElementById('ladderRows');
              const filtered = DATA.rows.filter(r => {{
                if (currentFilter === 'POS') return r.gex_m >= 0;
                if (currentFilter === 'NEG') return r.gex_m < 0;
                if (currentFilter === 'FRESH') return r.tags.includes('FRESH FLOW') || r.net_delta_oi !== 0;
                if (currentFilter === 'KEY') return r.tags.some(t => ['CALL WALL', 'PUT WALL', 'FLIP ZONE', 'MAGNET'].includes(t));
                return true;
              }});

              if (!filtered.length) {{
                box.innerHTML = '<div style="padding:14px;color:#94a3b8;">No strikes match this filter in the visible window.</div>';
                return;
              }}

              box.innerHTML = filtered.map(r => {{
                const gexCls = r.gex_m >= 0 ? 'bar-gex-pos' : 'bar-gex-neg';
                const gexColor = r.gex_m >= 0 ? '#34d399' : '#fb7185';
                const distFmt = r.dist_pct >= 0 ? `+${{r.dist_pct}}%` : `${{r.dist_pct}}%`;
                const badgesHtml = r.tags.map(t => `<span class="badge ${{t === 'FRESH FLOW' ? 'fresh' : ''}}">${{t}}</span>`).join('');
                const rowJson = JSON.stringify(r).replace(/"/g, '&quot;');
                return `
                  <div class="step-row" onmouseenter="inspectRow(${{rowJson}})" onclick="inspectRow(${{rowJson}})">
                    <div><b>${{r.reference_level.toLocaleString()}}</b><div style="color:#94a3b8;font-size:10px;">${{DATA.proxy}} ${{r.proxy_strike}} · ΔOI ${{fmtSigned(r.net_delta_oi)}}</div></div>
                    <div style="color:#cbd5e1;font-weight:600;">${{distFmt}}</div>
                    <div>
                      <div style="display:flex;justify-content:space-between;font-size:10.5px;margin-bottom:3px;">
                        <span style="color:${{gexColor}};font-weight:700;">GEX ${{r.gex_m >= 0 ? '+' : ''}}${{r.gex_m}}M</span>
                      </div>
                      <div class="bar-track"><div class="${{gexCls}}" style="width:${{r.gex_pct}}%;"></div></div>
                    </div>
                    <div>
                      <div style="display:flex;justify-content:space-between;font-size:10.5px;margin-bottom:3px;">
                        <span style="color:#67e8f9;">OI ${{(r.call_oi + r.put_oi).toLocaleString()}}</span>
                      </div>
                      <div class="bar-track"><div class="bar-oi" style="width:${{r.oi_pct}}%;"></div></div>
                    </div>
                    <div style="text-align:right;">${{badgesHtml || '<span style="color:#64748b;font-size:10px;">—</span>'}}</div>
                  </div>
                `;
              }}).join('');
            }}

            renderRows();
          </script>
        </body>
        </html>
        """
    ).strip()
    components.html(html_widget, height=475, scrolling=False)


def compute_auto_stop_and_target(
    selected_px: float,
    summary: SwingLevelSummary,
    direction: str = "LONG",
) -> tuple[float, float, str]:
    is_pos_gamma = summary.total_net_gex_m >= 0
    base_buf_pct = 0.0085 if is_pos_gamma else 0.0140
    buf_pts = selected_px * base_buf_pct

    dir_norm = direction.upper().strip()
    if dir_norm == "SHORT":
        raw_stop = selected_px + buf_pts
        if summary.call_wall_broker > selected_px:
            raw_stop = min(raw_stop, summary.call_wall_broker * 0.9985)
        stop_px = max(0.01, round(raw_stop, 2))

        if summary.put_wall_broker < selected_px:
            target_px = max(0.01, round(summary.put_wall_broker, 2))
        else:
            target_px = max(0.01, round(selected_px - (2.0 * buf_pts), 2))

        rationale = f"SHORT · {'Tighter (+0.85%)' if is_pos_gamma else 'Wider (+1.40%)'} gamma stop & Put Wall/2x sweep target"
        return stop_px, target_px, rationale

    raw_stop = selected_px - buf_pts
    if summary.put_wall_broker < selected_px:
        raw_stop = max(raw_stop, summary.put_wall_broker * 1.0015)
    stop_px = max(0.01, round(raw_stop, 2))

    if summary.call_wall_broker > selected_px:
        target_px = max(0.01, round(summary.call_wall_broker, 2))
    else:
        target_px = max(0.01, round(selected_px + (2.0 * buf_pts), 2))

    rationale = f"LONG · {'Tighter (-0.85%)' if is_pos_gamma else 'Wider (-1.40%)'} gamma stop & Call Wall/2x push target"
    return stop_px, target_px, rationale


# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Controls & Broker Calibration")
    selected_symbol = st.selectbox("Instrument", options=list(SWING_INSTRUMENTS.keys()), index=0)

    if st.button("🔄 Refresh Option Chains (EOD/Delayed)", use_container_width=True):
        with st.spinner("Fetching and validating option chains from proxy..."):
            try:
                ingested = ingest_all_swing_chains()
                missing = sorted(set(SWING_INSTRUMENTS) - set(ingested))
                if missing:
                    raise DataQualityError(
                        f"Incomplete refresh. No validated snapshots were produced for: {missing}."
                    )
            except Exception as exc:
                # Do not leave an older cached profile visible after a failed refresh.
                st.cache_data.clear()
                st.error(f"Option-chain refresh failed. Existing data will not be displayed as a substitute: {exc}")
                st.stop()
            else:
                st.cache_data.clear()
                st.success(
                    "Validated snapshots refreshed for: " + ", ".join(sorted(ingested))
                )
                st.rerun()

    st.divider()
    broker_override_val = None
    if selected_symbol == "XAUUSD":
        st.subheader("Gold Futures-Native Reference")
        st.metric("Configured COMEX contract", GOLD_FUTURES_SYMBOL)
        st.info(
            "Gold levels are derived from GLD options and mapped into the selected GC futures "
            "contract's price space using timestamp-aligned 5-minute GC/GLD bars. These are "
            "GC-equivalent proxy levels, not COMEX GC options GEX and not XAUUSD spot."
        )
        st.caption(
            "The GC/GLD reference feed may be delayed. Both bars must match within 5 minutes "
            "and be no more than 20 minutes old. Convert displayed GC levels to your XAUUSD "
            "chart manually using a contemporaneous broker difference."
        )
    else:
        st.subheader("Broker Spot Override (Optional)")
        st.caption("Enter your CFD broker's current price for exact strike-to-chart alignment.")
        use_override = st.checkbox("Override reference spot with broker price", value=False)
        if use_override:
            broker_override_val = st.number_input(
                f"{selected_symbol} Broker Price",
                min_value=1.0,
                value=26750.0,
                step=0.5,
            )

    st.divider()
    st.subheader("⚡ GEX & Alert Settings")
    use_swing_gex = st.toggle("Use DTE-Weighted Swing GEX (≤10d half-life)", value=True)
    wall_band = st.slider("Wall Proximity Alert (%)", min_value=0.25, max_value=2.50, value=0.75, step=0.05)
    flip_band = st.slider("Gamma Flip Proximity (%)", min_value=0.10, max_value=1.50, value=0.35, step=0.05)

if st.session_state["active_journal_symbol"] != selected_symbol:
    st.session_state["active_journal_symbol"] = selected_symbol
    st.session_state["journal_entry_px"] = None
    st.session_state["journal_target_px"] = None
    st.session_state["journal_stop_px"] = None
    st.session_state["last_selected_strike_msg"] = ""


@st.cache_data(ttl=300)
def load_enriched_profiles() -> dict[str, pd.DataFrame]:
    return run_enrichment_for_latest_snapshot()


@st.cache_data(ttl=60)
def load_swing_summary(
    strike_gex: pd.DataFrame,
    target_symbol: str,
    broker_override_val: float | None,
) -> SwingLevelSummary:
    return compute_swing_levels(
        strike_gex=strike_gex,
        target_symbol=target_symbol,
        broker_spot_override=broker_override_val,
    )


@st.cache_data(ttl=300)
def load_enriched_bundle(
    strike_gex: pd.DataFrame,
    target_symbol: str,
    proxy_symbol: str,
    proxy_spot: float,
    snapshot_date: str,
) -> tuple[pd.DataFrame, SkewRegime, float]:
    bundle = build_enriched_strike_profile(
        strike_gex=strike_gex,
        target_symbol=target_symbol,
        proxy_symbol=proxy_symbol,
        proxy_spot=proxy_spot,
        snapshot_date=snapshot_date,
    )
    return bundle.strike_df, bundle.skew, bundle.total_swing_gex_m


@st.cache_data(ttl=900)
def load_wall_reaction(
    target_symbol: str,
    wall_strike_proxy: float,
    wall_type: str,
    band: float,
    horizon: int,
) -> dict | None:
    result = evaluate_historical_wall_reactions(
        target_symbol=target_symbol,
        wall_strike_proxy=wall_strike_proxy,
        wall_type=wall_type,
        zone_band_pct=band,
        horizon_days=horizon,
    )
    return asdict(result) if result else None


@st.cache_data(ttl=900)
def load_regime_backtest(target_symbol: str, horizon: int) -> dict | None:
    result = run_swing_regime_backtest(target_symbol, horizon_days=horizon)
    return asdict(result) if result else None


try:
    profiles = load_enriched_profiles()
except FileNotFoundError:
    st.warning("No snapshots found yet. Click **Refresh Option Chains** in the sidebar to ingest your first dataset.")
    st.stop()
except DataQualityError as exc:
    st.error("Existing market data failed the Phase 1 trust gate and cannot be used for current levels.")
    st.code(str(exc))
    st.info("Refresh both option chains to write snapshots with source timestamps and required quality metadata.")
    st.stop()

if selected_symbol not in profiles or profiles[selected_symbol].empty:
    st.error(
        f"No trusted, fresh enriched data is available for {selected_symbol}. "
        "Refresh the option chains; stale or legacy profiles are intentionally blocked."
    )
    st.stop()

strike_gex = profiles[selected_symbol].copy()
required_source_columns = {"underlying_asof_utc", "chain_fetched_at_utc"}
missing_source_columns = sorted(required_source_columns - set(strike_gex.columns))
if missing_source_columns:
    st.error(
        "This saved profile predates Phase 1 source-time tracking and cannot be treated as current. "
        f"Missing fields: {missing_source_columns}"
    )
    st.info("Refresh option chains to create a timestamped profile.")
    st.stop()

underlying_times = pd.to_datetime(strike_gex["underlying_asof_utc"], errors="coerce", utc=True).dropna()
chain_fetch_times = pd.to_datetime(strike_gex["chain_fetched_at_utc"], errors="coerce", utc=True).dropna()
if underlying_times.empty or chain_fetch_times.empty:
    st.error("The saved profile has missing or invalid source timestamps. Signals are blocked.")
    st.stop()

now_utc = pd.Timestamp.now(tz="UTC")
underlying_age_hours = (now_utc - underlying_times.min()).total_seconds() / 3600.0
chain_fetch_age_hours = (now_utc - chain_fetch_times.min()).total_seconds() / 3600.0
future_skew_hours = MAX_FUTURE_TIMESTAMP_SKEW_MINUTES / 60.0
underlying_future_age_hours = (now_utc - underlying_times.max()).total_seconds() / 3600.0
chain_future_age_hours = (now_utc - chain_fetch_times.max()).total_seconds() / 3600.0
if (
    underlying_future_age_hours < -future_skew_hours
    or chain_future_age_hours < -future_skew_hours
    or underlying_age_hours > MAX_UNDERLYING_AGE_HOURS
    or chain_fetch_age_hours > MAX_CHAIN_AGE_HOURS
):
    st.error(
        "This profile is outside the accepted source-time window. "
        f"Underlying bar age: {underlying_age_hours:.1f}h; chain download age: {chain_fetch_age_hours:.1f}h."
    )
    st.info("Refresh market data before using the dashboard.")
    st.stop()

quote_coverage_pct = (
    float(pd.to_numeric(strike_gex["quote_oi_coverage_pct"], errors="coerce").dropna().iloc[0])
    if "quote_oi_coverage_pct" in strike_gex.columns
    and not pd.to_numeric(strike_gex["quote_oi_coverage_pct"], errors="coerce").dropna().empty
    else 0.0
)
st.caption(
    f"Validated profile · underlying bar age {underlying_age_hours:.1f}h · "
    f"option-chain download age {chain_fetch_age_hours:.1f}h · "
    f"valid bid/ask coverage {quote_coverage_pct:.1f}% of OI · "
    f"underlying as-of {underlying_times.min().isoformat()}"
)
if quote_coverage_pct < 80.0:
    st.warning("Bid/ask coverage is below 80% of open interest. Treat quote-dependent interpretations cautiously.")
st.info(
    "Provider limitation: Yahoo Finance does not supply a reliable per-contract bid/ask update timestamp here. "
    "The chain timestamp records when PulseFlow downloaded the response, not when every option quote last changed; "
    "LastTradeDate is a last-trade time, not a quote-update time."
)

try:
    summary = load_swing_summary(
        strike_gex,
        selected_symbol,
        broker_override_val,
    )
except (RuntimeError, ValueError) as exc:
    st.error(f"Reference-price mapping is unavailable: {exc}")
    st.info(
        "For Gold, PulseFlow requires fresh, completed and timestamp-aligned GC/GLD 5-minute bars. "
        "It will not fall back to stale prices or estimate XAUUSD spot."
    )
    st.stop()

strike_gex["reference_level"] = (strike_gex["strike"] * summary.conversion_ratio).round(2)

strike_gex, skew, total_swing_gex_m = load_enriched_bundle(
    strike_gex,
    selected_symbol,
    summary.proxy_symbol,
    summary.proxy_spot,
    summary.snapshot_date,
)

active_gex_m = total_swing_gex_m if use_swing_gex else summary.total_net_gex_m
call_wall_tag, call_wall_note = classify_call_wall_action(
    total_net_gex_m=active_gex_m,
    skew_label=skew.label,
    put_call_oi_ratio=summary.put_call_oi_ratio,
)

render_sleek_header_and_kpis(
    summary=summary,
    swing_gex_m=total_swing_gex_m,
    skew=skew,
    call_wall_tag=call_wall_tag,
    call_wall_note=call_wall_note,
)

tab_gex, tab_3d, tab_oi, tab_bt, tab_alerts, tab_journal = st.tabs(
    [
        "📈 Net GEX Profile",
        "🧊 3D Strike Ladder",
        "🧱 Open Interest Walls",
        "🧪 Swing Backtest",
        "🚨 Alerts & Brief",
        "📓 Paper Journal",
    ]
)

with tab_gex:
    plot_gex_col = "swing_gex" if (use_swing_gex and "swing_gex" in strike_gex.columns) else "net_gex"
    plot_gex_label = "DTE-Weighted Swing GEX ($M)" if use_swing_gex else "Raw Net GEX ($M)"
    if selected_symbol == "XAUUSD":
        plot_gex_label = "GLD Proxy · " + plot_gex_label
    colors = ["#10b981" if val >= 0 else "#f43f5e" for val in strike_gex[plot_gex_col]]
    fig_gex = go.Figure()
    fig_gex.add_trace(
        go.Bar(
            x=strike_gex["reference_level"],
            y=strike_gex[plot_gex_col] / 1e6,
            marker_color=colors,
            name=plot_gex_label,
            customdata=strike_gex[["strike", "call_oi", "put_oi", "net_delta_oi"]],
            hovertemplate=(
                f"<b>{summary.reference_symbol}: %{{x:,.2f}}</b> ({summary.proxy_symbol} %{{customdata[0]}})<br>"
                f"{plot_gex_label}: $%{{y:.2f}}M<br>"
                "Call OI: %{customdata[1]:,} | Put OI: %{customdata[2]:,} | Net ΔOI: %{customdata[3]:+,}<extra></extra>"
            ),
        )
    )

    vline_specs = [
        (summary.broker_spot_est, summary.reference_symbol, "solid", "#22d3ee"),
    ]
    if summary.gamma_flip_broker:
        vline_specs.append((summary.gamma_flip_broker, "Gamma Flip", "dash", "#38bdf8"))
    vline_specs.append((summary.call_wall_broker, "Call Wall", "dot", "#34d399"))
    vline_specs.append((summary.put_wall_broker, "Put Wall", "dot", "#fb7185"))

    sorted_specs = sorted(vline_specs, key=lambda item: float(item[0]))
    x_min = float(strike_gex["reference_level"].min()) if not strike_gex.empty else float(summary.broker_spot_est) * 0.85
    x_max = float(strike_gex["reference_level"].max()) if not strike_gex.empty else float(summary.broker_spot_est) * 1.15
    x_span = max(x_max - x_min, 1.0)
    proximity_threshold = x_span * 0.035

    y_tiers = [1.02, 0.94, 0.86]
    prev_x: float | None = None
    tier_idx = 0

    for x_val, label, dash, color in sorted_specs:
        x_num = float(x_val)
        fig_gex.add_vline(
            x=x_num,
            line_dash=dash,
            line_color=color,
            line_width=1.5,
        )
        if prev_x is not None and abs(x_num - prev_x) < proximity_threshold:
            tier_idx = (tier_idx + 1) % len(y_tiers)
        else:
            tier_idx = 0

        fig_gex.add_annotation(
            x=x_num,
            y=y_tiers[tier_idx],
            yref="paper",
            text=label,
            showarrow=False,
            font=dict(size=10, color=color),
            bgcolor="rgba(15, 23, 42, 0.82)",
            bordercolor=color,
            borderwidth=1,
            borderpad=2,
        )
        prev_x = x_num

    apply_sleek_plotly_layout(
        fig_gex,
        title=f"{summary.reference_symbol} · GLD-derived {plot_gex_label} by Mapped Strike",
        x_title=f"{summary.reference_symbol} Reference Level",
        y_title=f"{plot_gex_label} per 1% Move",
        height=480,
    )
    st.plotly_chart(fig_gex, use_container_width=True)

with tab_3d:
    ladder_rows_count = st.slider("Nearby Strikes to Display", min_value=10, max_value=36, value=18, step=2)
    render_3d_strike_ladder(strike_gex, summary, use_swing_gex=use_swing_gex, max_rows=ladder_rows_count)

    st.markdown("#### 🎯 Select a Mapped Reference Level")
    if selected_symbol == "XAUUSD":
        st.info(
            "These are GC futures-equivalent levels. Automatic paper-journal shortcuts are disabled "
            "for Gold because the journal expects broker XAUUSD prices."
        )
    nearby_df = strike_gex.copy()
    nearby_df["dist_pct"] = ((nearby_df["reference_level"] - summary.broker_spot_est) / summary.broker_spot_est) * 100.0
    nearby_df = nearby_df.reindex(nearby_df["dist_pct"].abs().sort_values().index).head(ladder_rows_count)
    nearby_df = nearby_df.sort_values("reference_level", ascending=False).reset_index(drop=True)

    gex_col = "swing_gex" if (use_swing_gex and "swing_gex" in nearby_df.columns) else "net_gex"
    level_options: list[tuple[str, float]] = []
    for _, row in nearby_df.iterrows():
        lvl = float(row["reference_level"])
        p_strike = float(row["strike"])
        dist = float(row["dist_pct"])
        gex_m = float(row[gex_col]) / 1e6
        d_net = int(float(row.get("net_delta_oi", 0.0)))

        tags = []
        if abs(lvl - summary.call_wall_broker) < 1e-6:
            tags.append("CALL WALL")
        if abs(lvl - summary.put_wall_broker) < 1e-6:
            tags.append("PUT WALL")
        if summary.gamma_flip_broker and abs(lvl - summary.gamma_flip_broker) <= (summary.broker_spot_est * 0.0025):
            tags.append("FLIP ZONE")
        if abs(lvl - summary.top_gex_magnet_broker) < 1e-6:
            tags.append("MAGNET")
        if bool(row.get("has_fresh_flow", False)):
            tags.append("FRESH FLOW")

        tag_suffix = f" [{' | '.join(tags)}]" if tags else ""
        label = (
            f"{summary.reference_symbol} {lvl:,.2f} ({summary.proxy_symbol} {p_strike:g}) · "
            f"{dist:+.2f}% · GEX {gex_m:+.2f}M · ΔOI {d_net:+,}{tag_suffix}"
        )
        level_options.append((label, lvl))

    opt_labels = [lbl for lbl, _ in level_options]
    opt_map = dict(level_options)

    sel_col, entry_btn_col, tgt_btn_col, auto_btn_col, reset_btn_col = st.columns([3.6, 1.35, 1.25, 1.55, 0.95])
    chosen_label = sel_col.selectbox("Select Mapped Strike Level", options=opt_labels, key="ladder_strike_picker")
    chosen_price = float(opt_map[chosen_label])

    if entry_btn_col.button("🎯 Use as Entry", use_container_width=True, disabled=(selected_symbol == "XAUUSD")):
        st.session_state["journal_entry_px"] = chosen_price
        st.session_state["last_selected_strike_msg"] = (
            f"Set **Entry Broker Price** to **{chosen_price:,.2f}** — open the **📓 Paper Journal** tab to log the trade."
        )
        st.rerun()

    if tgt_btn_col.button("🏁 Use as Target", use_container_width=True, disabled=(selected_symbol == "XAUUSD")):
        st.session_state["journal_target_px"] = chosen_price
        st.session_state["last_selected_strike_msg"] = (
            f"Set **Target Broker Price** to **{chosen_price:,.2f}** — open the **📓 Paper Journal** tab to log the trade."
        )
        st.rerun()

    if auto_btn_col.button("⚡ Auto Stop & Target", use_container_width=True, disabled=(selected_symbol == "XAUUSD")):
        inferred_dir = st.session_state.get(f"form_direction_{selected_symbol}") or (
            "LONG" if chosen_price <= summary.broker_spot_est else "SHORT"
        )
        auto_stop, auto_target, rationale = compute_auto_stop_and_target(
            chosen_price, summary, direction=inferred_dir
        )
        st.session_state["journal_entry_px"] = chosen_price
        st.session_state["journal_stop_px"] = auto_stop
        st.session_state["journal_target_px"] = auto_target
        st.session_state["last_selected_strike_msg"] = (
            f"Set **Entry: {chosen_price:,.2f}** | **Stop: {auto_stop:,.2f}** | **Target: {auto_target:,.2f}** ({rationale})."
        )
        st.rerun()

    if reset_btn_col.button("↺ Reset", use_container_width=True):
        st.session_state["journal_entry_px"] = None
        st.session_state["journal_target_px"] = None
        st.session_state["journal_stop_px"] = None
        st.session_state["last_selected_strike_msg"] = "Reset entry, stop, and target overrides back to default swing levels."
        st.rerun()

    if st.session_state["last_selected_strike_msg"]:
        st.success(st.session_state["last_selected_strike_msg"])

with tab_oi:
    fig_oi = go.Figure()
    fig_oi.add_trace(
        go.Bar(
            x=strike_gex["reference_level"],
            y=strike_gex["call_oi"],
            name="Call OI",
            marker_color="#10b981",
            opacity=0.88,
        )
    )
    fig_oi.add_trace(
        go.Bar(
            x=strike_gex["reference_level"],
            y=-strike_gex["put_oi"],
            name="Put OI (Shown Negative)",
            marker_color="#f43f5e",
            opacity=0.88,
        )
    )
    fig_oi.add_vline(x=summary.broker_spot_est, line_dash="solid", line_color="#22d3ee", annotation_text=summary.reference_symbol)
    apply_sleek_plotly_layout(
        fig_oi,
        title=f"{summary.reference_symbol} · GLD-derived Call vs. Put Open Interest Walls",
        x_title=f"{summary.reference_symbol} Reference Level",
        y_title="Open Interest (Contracts)",
        height=460,
    )
    st.plotly_chart(fig_oi, use_container_width=True)

    st.subheader("Top Strikes by Total Open Interest & ΔOI")
    top_table = (
        strike_gex.sort_values("total_oi", ascending=False)
        .head(12)[["reference_level", "strike", "call_oi", "put_oi", "total_oi", "net_delta_oi", "swing_gex"]]
        .assign(swing_gex_m=lambda d: (d["swing_gex"] / 1e6).round(2))
        .drop(columns=["swing_gex"])
    )
    st.dataframe(top_table, use_container_width=True, hide_index=True)

with tab_bt:
    st.subheader(f"Historical Multi-Day Wall Reaction Check ({summary.proxy_symbol} 2Y Daily)")
    if selected_symbol == "XAUUSD":
        st.caption(
            f"Historical touches are evaluated on {summary.proxy_symbol} price history; "
            f"the displayed wall equivalents are in {summary.reference_symbol} futures price units."
        )
    c1, c2 = st.columns(2)
    horizon = c1.selectbox("Forward Swing Horizon (Trading Days)", [3, 5, 10], index=1)
    band = c2.slider("Wall Touch Zone Band (%)", 0.5, 3.0, 1.5, 0.25)

    put_bt = load_wall_reaction(
        selected_symbol,
        summary.put_wall_proxy,
        "PUT_WALL",
        band,
        horizon,
    )
    call_bt = load_wall_reaction(
        selected_symbol,
        summary.call_wall_proxy,
        "CALL_WALL",
        band,
        horizon,
    )

    bcol1, bcol2 = st.columns(2)
    with bcol1:
        st.markdown(f"**Put Wall Bounce · {summary.reference_symbol} (`{summary.put_wall_broker:,.2f}`)**")
        if put_bt:
            st.json(put_bt)
        else:
            st.info("No historical touches in lookback window.")

    with bcol2:
        st.markdown(f"**Call Wall Fade · {summary.reference_symbol} (`{summary.call_wall_broker:,.2f}`)**")
        if call_bt:
            st.json(call_bt)
        else:
            st.info("No historical touches in lookback window.")

    reg_bt = load_regime_backtest(selected_symbol, horizon)
    if reg_bt:
        st.markdown("**Saved Snapshot Regime Performance**")
        st.json(reg_bt)
    else:
        st.caption("Keep running daily EOD snapshots to unlock multi-day saved GEX regime backtest stats.")

with tab_alerts:
    alerts = evaluate_swing_alerts(
        summary=summary,
        wall_proximity_pct=wall_band,
        flip_proximity_pct=flip_band,
    )
    brief_text = format_daily_swing_brief(summary, alerts)

    st.subheader("Daily Swing Brief Preview")
    if selected_symbol == "XAUUSD":
        st.caption("These are GLD-option-derived GC futures-equivalent levels, not XAUUSD spot or COMEX GC options GEX.")
    st.markdown(brief_text)

    if alerts:
        alert_signature_key = f"logged_alert_signatures_{selected_symbol}"
        previously_logged = set(st.session_state.get(alert_signature_key, []))
        new_alerts = [
            alert
            for alert in alerts
            if (alert.timestamp_utc[:10], alert.trigger_type, alert.message) not in previously_logged
        ]
        if new_alerts:
            log_alerts(new_alerts)
            for alert in new_alerts:
                previously_logged.add((alert.timestamp_utc[:10], alert.trigger_type, alert.message))
            st.session_state[alert_signature_key] = list(previously_logged)

    col_tg, col_dc = st.columns(2)
    with col_tg:
        if st.button("📨 Send Brief to Telegram", use_container_width=True):
            ok = send_telegram_alert(brief_text)
            if ok:
                st.success("Sent to Telegram!")
            else:
                st.warning("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID environment variables first.")
    with col_dc:
        if st.button("💬 Send Brief to Discord", use_container_width=True):
            ok = send_discord_alert(brief_text)
            if ok:
                st.success("Sent to Discord!")
            else:
                st.warning("Set DISCORD_WEBHOOK_URL environment variable first.")

with tab_journal:
    if selected_symbol == "XAUUSD":
        st.warning(
            "Gold levels are displayed in GC futures-equivalent price units, while this paper journal "
            "stores broker XAUUSD entries, stops and targets. The journal is disabled for Gold in "
            "futures-native mode to prevent mixing price units. Manually convert levels before using "
            "your broker platform; use the journal for NAS100 until a separate explicit conversion workflow is built."
        )
        st.caption(
            f"GC reference: {summary.broker_spot_est:,.2f} · contract: {summary.reference_symbol} · "
            f"GLD proxy: {summary.proxy_spot:,.2f} · ratio: {summary.conversion_ratio:.6f}"
        )
    else:
        st.subheader(f"Log Multi-Day Paper Swing Setup ({selected_symbol})")
        st.caption(
            f"Reference Levels — Spot: `{summary.broker_spot_est:,.2f}` | "
            f"Put Wall: `{summary.put_wall_broker:,.2f}` | Call Wall: `{summary.call_wall_broker:,.2f}` | "
            f"Regime: `{summary.regime}` | Call Wall Tag: `{call_wall_tag}`"
        )
    
        default_entry = (
            float(st.session_state["journal_entry_px"])
            if st.session_state["journal_entry_px"] is not None
            else float(summary.broker_spot_est)
        )
        default_stop = (
            float(st.session_state["journal_stop_px"])
            if st.session_state["journal_stop_px"] is not None
            else float(summary.put_wall_broker)
        )
        default_target = (
            float(st.session_state["journal_target_px"])
            if st.session_state["journal_target_px"] is not None
            else float(summary.call_wall_broker)
        )
    
        with st.form("paper_trade_form", clear_on_submit=True):
            f1, f2, f3 = st.columns(3)
            direction = f1.selectbox("Direction", ["LONG", "SHORT"], key=f"form_direction_{selected_symbol}")
            entry_px = f2.number_input(
                "Entry Broker Price",
                min_value=0.01,
                value=default_entry,
                step=0.5,
                key=f"form_entry_px_{selected_symbol}",
            )
            stop_px = f3.number_input(
                "Stop Loss Broker Price",
                min_value=0.01,
                value=default_stop
                if st.session_state["journal_stop_px"] is not None
                else float(summary.put_wall_broker if direction == "LONG" else summary.call_wall_broker),
                step=0.5,
                key=f"form_stop_px_{selected_symbol}",
            )
    
            f4, f5, f6 = st.columns(3)
            target_px = f4.number_input(
                "Target Broker Price",
                min_value=0.01,
                value=default_target
                if st.session_state["journal_target_px"] is not None
                else float(summary.call_wall_broker if direction == "LONG" else summary.put_wall_broker),
                step=0.5,
                key=f"form_target_px_{selected_symbol}",
            )
            acct_bal = f5.number_input("Paper Account Balance ($)", min_value=100.0, value=10000.0, step=500.0)
            risk_pct = f6.slider("Risk per Trade (%)", min_value=0.25, max_value=3.00, value=1.00, step=0.25)
    
            notes = st.text_input("Setup Notes (e.g., Put wall bounce + H4 confirmation)")
            submitted = st.form_submit_button("➕ Log Paper Swing Trade", use_container_width=True)
    
            if submitted:
                units_preview, risk_preview = calculate_risk_position_size(acct_bal, risk_pct, entry_px, stop_px)
                if units_preview <= 0:
                    st.error("Stop loss must differ from entry price so risk per unit is greater than zero.")
                elif direction == "LONG" and (stop_px >= entry_px or target_px <= entry_px):
                    st.error("For a LONG trade, stop must be below entry and target must be above entry.")
                elif direction == "SHORT" and (stop_px <= entry_px or target_px >= entry_px):
                    st.error("For a SHORT trade, stop must be above entry and target must be below entry.")
                else:
                    created = open_paper_trade(
                        summary=summary,
                        direction=direction,
                        entry_broker_price=entry_px,
                        stop_broker_price=stop_px,
                        target_broker_price=target_px,
                        account_balance_usd=acct_bal,
                        risk_per_trade_pct=risk_pct,
                        notes=notes,
                    )
                    st.success(
                        f"Logged **{created.trade_id}** ({created.direction} {created.target_symbol}) — "
                        f"Risk: **${risk_preview:,.2f}** | Size: **{units_preview:,.4f} units**"
                    )
    
        st.divider()
        st.subheader("Paper Trade Journal & Live Proxy MTM")
        journal_df = evaluate_open_trades_against_proxy()
    
        if journal_df.empty:
            st.info("No paper trades logged yet. Use the form above to record your first multi-day swing setup.")
        else:
            display_cols = [
                "trade_id",
                "snapshot_date",
                "target_symbol",
                "direction",
                "status",
                "entry_broker_price",
                "stop_broker_price",
                "target_broker_price",
                "position_units",
                "risk_amount_usd",
                "est_mtm_r",
                "realized_r",
                "regime_at_entry",
                "notes",
            ]
            existing_cols = [c for c in display_cols if c in journal_df.columns]
            st.dataframe(journal_df[existing_cols], use_container_width=True, hide_index=True)
    
            open_trades = journal_df[journal_df["status"] == "OPEN"]
            if not open_trades.empty:
                st.markdown("**Close an Open Paper Trade**")
                c_id, c_px, c_btn = st.columns([2, 2, 1])
                selected_trade_id = c_id.selectbox("Open Trade ID", options=list(open_trades["trade_id"]))
                matched_row = open_trades[open_trades["trade_id"] == selected_trade_id].iloc[0]
                exit_px_input = c_px.number_input(
                    "Exit Broker Price",
                    min_value=0.01,
                    value=float(matched_row["entry_broker_price"]),
                    step=0.5,
                    key="close_trade_exit_px",
                )
                if c_btn.button("Close Trade", use_container_width=True):
                    if close_paper_trade(selected_trade_id, exit_px_input):
                        st.success(f"Closed {selected_trade_id} at {exit_px_input:,.2f}.")
                        st.rerun()
