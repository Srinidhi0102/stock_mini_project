# dashboard/app.py
# Step 4 — stockkk Dashboard (Streamlit)
# Screener.in-inspired: minimal, data-first, utility-driven
#
# Run: streamlit run dashboard/app.py

import os
import sys
import glob
import pickle
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import ALL_TICKERS, PROCESSED_DIR, NASDAQ_TICKERS, NSE_TICKERS
from model.dataset import FEATURE_COLS, SEQUENCE_LENGTH
from model.lstm_attention import LSTMAttentionModel
from model.evaluate import compute_metrics

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="stockkk",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme / CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: #0b0f14;
    color: #c9d4e0;
}
.stApp { background-color: #0b0f14; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ── Top nav bar ── */
.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 18px 0;
    border-bottom: 1px solid #1a2535;
    margin-bottom: 24px;
}
.logo {
    font-family: 'JetBrains Mono', monospace;
    font-size: 22px;
    font-weight: 600;
    color: #e0eaf5;
    letter-spacing: -0.5px;
}
.logo span { color: #3a85d4; }
.nav-links { display: flex; gap: 28px; }
.nav-link {
    color: #6a84a0;
    font-size: 13px;
    font-weight: 500;
    text-decoration: none;
    cursor: pointer;
}
.nav-link:hover { color: #c9d4e0; }

/* ── Metric card ── */
.metric-card {
    background: #101821;
    border: 1px solid #1a2535;
    border-radius: 6px;
    padding: 14px 18px;
}
.metric-label {
    font-size: 11px;
    color: #506070;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 4px;
}
.metric-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 20px;
    font-weight: 600;
    color: #e0eaf5;
}
.metric-sub {
    font-size: 11px;
    color: #3a85d4;
    margin-top: 2px;
}
.metric-up   { color: #28a745; }
.metric-down { color: #dc3545; }

/* ── Section header ── */
.section-title {
    font-size: 13px;
    font-weight: 600;
    color: #6a84a0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin: 28px 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1a2535;
}

/* ── Ticker badge ── */
.ticker-badge {
    display: inline-block;
    background: #152030;
    border: 1px solid #1e3048;
    border-radius: 4px;
    padding: 2px 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    color: #3a85d4;
    margin-right: 6px;
}
.exchange-badge {
    display: inline-block;
    background: #0f1e10;
    border: 1px solid #1a3020;
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 11px;
    color: #28a745;
}

/* ── Table styling ── */
.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
}
.data-table th {
    background: #0f1620;
    color: #506070;
    font-weight: 500;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    padding: 8px 12px;
    border-bottom: 1px solid #1a2535;
    text-align: left;
}
.data-table td {
    padding: 9px 12px;
    border-bottom: 1px solid #0f1620;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 12px;
    color: #b0c0d0;
}
.data-table tr:hover td { background: #101c2a; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background-color: #0d1520;
    border-right: 1px solid #1a2535;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] p {
    color: #6a84a0;
    font-size: 12px;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 1px solid #1a2535;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #506070;
    font-size: 13px;
    font-weight: 500;
    padding: 8px 20px;
    border-radius: 0;
}
.stTabs [aria-selected="true"] {
    background: transparent !important;
    color: #e0eaf5 !important;
    border-bottom: 2px solid #3a85d4 !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: 20px; }

/* ── Prediction box ── */
.pred-box {
    background: #0d1a28;
    border: 1px solid #1e3a58;
    border-radius: 8px;
    padding: 20px 24px;
    margin: 8px 0;
}
.pred-price {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 32px;
    font-weight: 600;
    color: #e0eaf5;
}
.pred-ci {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 13px;
    color: #506070;
    margin-top: 4px;
}

/* ── Alert / info box ── */
.info-box {
    background: #0d1a28;
    border-left: 3px solid #3a85d4;
    border-radius: 0 4px 4px 0;
    padding: 10px 14px;
    font-size: 12px;
    color: #7a94ae;
    margin: 8px 0;
}
.warn-box {
    background: #1a1408;
    border-left: 3px solid #e0a020;
    border-radius: 0 4px 4px 0;
    padding: 10px 14px;
    font-size: 12px;
    color: #a08030;
    margin: 8px 0;
}

/* ── Screener table ── */
.screener-row-pass td { color: #28a745 !important; }

/* ── Divider ── */
.h-divider { border: none; border-top: 1px solid #1a2535; margin: 20px 0; }

/* ── SHAP bar ── */
.shap-bar-wrap { display: flex; align-items: center; gap: 8px; margin: 3px 0; }
.shap-bar { height: 8px; border-radius: 2px; }
.shap-label { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #6a84a0; min-width: 140px; }
.shap-val   { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #c9d4e0; min-width: 70px; text-align: right; }
</style>
""", unsafe_allow_html=True)

# ── Plotly theme ────────────────────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0b0f14",
    plot_bgcolor="#0b0f14",
    font=dict(family="JetBrains Mono, monospace", size=11, color="#6a84a0"),
    xaxis=dict(gridcolor="#111c2a", zerolinecolor="#111c2a", linecolor="#1a2535"),
    yaxis=dict(gridcolor="#111c2a", zerolinecolor="#111c2a", linecolor="#1a2535"),
    margin=dict(l=0, r=0, t=30, b=0),
    showlegend=True,
    legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color="#6a84a0")),
)

# ── Helpers ─────────────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_ticker_df(ticker: str) -> pd.DataFrame | None:
    fname = f"{ticker.replace('.', '_')}_dataset.csv"
    path  = os.path.join(PROCESSED_DIR, fname)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def checkpoint_exists(ticker: str) -> bool:
    ckpt = f"model/saved/{ticker.replace('.', '_')}_best.pt"
    return os.path.exists(ckpt)


def shap_csv_exists(ticker: str) -> bool:
    path = f"explainability/outputs/{ticker.replace('.', '_')}_mean_abs_shap.csv"
    return os.path.exists(path)


@st.cache_data
def load_shap_csv(ticker: str) -> pd.Series | None:
    path = f"explainability/outputs/{ticker.replace('.', '_')}_mean_abs_shap.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df.set_index("feature")["mean_abs_shap"]


def run_mc_prediction(ticker: str, df: pd.DataFrame) -> dict | None:
    try:
        import torch, pickle
        from model.lstm_attention import LSTMAttentionModel
        from sklearn.preprocessing import MinMaxScaler

        safe = ticker.replace(".", "_")
        ckpt = f"model/saved/{safe}_best.pt"
        sx   = f"model/saved/{safe}_scaler_X.pkl"
        sy   = f"model/saved/{safe}_scaler_y.pkl"
        for p in [ckpt, sx, sy]:
            if not os.path.exists(p):
                return None

        with open(sx, "rb") as f: scaler_X = pickle.load(f)
        with open(sy, "rb") as f: scaler_y = pickle.load(f)

        X_raw = df[FEATURE_COLS].values[-SEQUENCE_LENGTH:]
        if X_raw.shape[0] < SEQUENCE_LENGTH:
            return None

        X_scaled = scaler_X.transform(X_raw)
        device   = torch.device("cpu")

        model = LSTMAttentionModel(
            n_features=len(FEATURE_COLS), mc_dropout=True
        ).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.train()

        import torch
        x_t = torch.tensor(X_scaled, dtype=torch.float32).unsqueeze(0).to(device)
        preds, attns = [], []
        with torch.no_grad():
            for _ in range(100):
                out, attn = model(x_t)
                preds.append(out.squeeze().cpu().item())
                attns.append(attn.squeeze().cpu().numpy())

        preds = np.array(preds)
        preds_actual = scaler_y.inverse_transform(preds.reshape(-1, 1)).flatten()
        mean_attn    = np.mean(attns, axis=0)

        return {
            "mean":     float(np.mean(preds_actual)),
            "std":      float(np.std(preds_actual)),
            "lower_95": float(np.percentile(preds_actual, 2.5)),
            "upper_95": float(np.percentile(preds_actual, 97.5)),
            "attn":     mean_attn.tolist(),
        }
    except Exception as e:
        return {"error": str(e)}


def color_change(val: float) -> str:
    return "metric-up" if val >= 0 else "metric-down"


def fmt_price(v: float, currency: str = "$") -> str:
    return f"{currency}{v:,.2f}"


def currency_for(ticker: str) -> str:
    return "₹" if ticker.endswith(".NS") else "$"


FEATURE_GROUPS = {
    "OHLCV":     {"Open", "High", "Low", "Close", "Volume"},
    "Technical": {"RSI", "MACD", "MACD_Signal", "MACD_Hist",
                  "BB_Upper", "BB_Lower", "BB_Width", "EMA_20", "SMA_50"},
    "Sentiment": {"sent_positive", "sent_negative", "sent_neutral", "sent_compound"},
}
GROUP_COLORS = {"OHLCV": "#3a85d4", "Technical": "#28a745", "Sentiment": "#e84545", "Other": "#6a84a0"}

def get_group(feat: str) -> str:
    for g, fs in FEATURE_GROUPS.items():
        if feat in fs: return g
    return "Other"


# ── Top Nav ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topbar">
  <div class="logo">stock<span>kk</span></div>
  <div class="nav-links">
    <span class="nav-link">Overview</span>
    <span class="nav-link">Screener</span>
    <span class="nav-link">Predict</span>
    <span class="nav-link">Explain</span>
    <span class="nav-link">About</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### [NAVIGATOR]")
    st.markdown("---")

    page = st.selectbox(
        "Page",
        ["[HOME]", "[COMPANY]", "[SCREENER]", "[PREDICT]", "[EXPLAIN]"],
        label_visibility="collapsed",
    )
    st.markdown("---")

    ticker = st.selectbox("Stock", ALL_TICKERS)
    st.markdown(f"""
    <div style="margin:8px 0">
      <span class="ticker-badge">{ticker}</span>
      <span class="exchange-badge">{'NSE' if ticker.endswith('.NS') else 'NASDAQ'}</span>
    </div>
    """, unsafe_allow_html=True)

    df = load_ticker_df(ticker)

    if df is not None:
        latest = df.iloc[-1]
        prev   = df.iloc[-2]
        chg    = latest["Close"] - prev["Close"]
        chg_pct = (chg / prev["Close"]) * 100
        sym     = currency_for(ticker)
        cls     = color_change(chg)
        st.markdown(f"""
        <div style="margin-top:16px;padding:12px;background:#101821;border:1px solid #1a2535;border-radius:6px">
          <div style="font-size:11px;color:#506070;margin-bottom:4px">Last Close</div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:18px;color:#e0eaf5">{sym}{latest['Close']:,.2f}</div>
          <div class="{cls}" style="font-family:'IBM Plex Mono',monospace;font-size:12px;margin-top:2px">
            {'+' if chg>=0 else ''}{sym}{chg:,.2f} ({'+' if chg_pct>=0 else ''}{chg_pct:.2f}%)
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:11px;color:#2a3a4a;margin-top:auto">
    stockkk · Explainable AI Stock Analysis<br>
    LSTM + Attention · SHAP · Monte Carlo
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "[HOME]":
    st.markdown("""
    <div style="padding:32px 0 24px">
      <div style="font-size:28px;font-weight:600;color:#e0eaf5;margin-bottom:8px">
        Explainable Stock Market Predictor
      </div>
      <div style="font-size:14px;color:#506070;max-width:600px;line-height:1.7">
        LSTM + Attention model trained on price, technical indicators, and FinBERT sentiment.
        Every prediction explained with SHAP and Monte Carlo uncertainty.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Market summary cards
    st.markdown('<div class="section-title">Market Coverage</div>', unsafe_allow_html=True)

    cols = st.columns(len(ALL_TICKERS))
    for i, t in enumerate(ALL_TICKERS):
        d = load_ticker_df(t)
        with cols[i]:
            if d is not None:
                last  = d.iloc[-1]["Close"]
                prev  = d.iloc[-2]["Close"]
                chg   = (last - prev) / prev * 100
                sym   = currency_for(t)
                cls   = color_change(chg)
                has_m = "Y" if checkpoint_exists(t) else "N"
                has_s = "Y" if shap_csv_exists(t) else "N"
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">{t}</div>
                  <div class="metric-value">{sym}{last:,.1f}</div>
                  <div class="{cls}" style="font-family:'IBM Plex Mono',monospace;font-size:12px;margin-top:2px">
                    {'+' if chg>=0 else ''}{chg:.2f}%
                  </div>
                  <div style="margin-top:8px;font-size:11px;color:#2a4060">
                    Model {has_m} &nbsp; SHAP {has_s}
                  </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="metric-card">
                  <div class="metric-label">{t}</div>
                  <div style="color:#2a3a4a;font-size:12px;margin-top:8px">No data — run pipeline</div>
                </div>
                """, unsafe_allow_html=True)

    # Pipeline status
    st.markdown('<div class="section-title">Pipeline Status</div>', unsafe_allow_html=True)
    steps = [
        ("Step 1a", "fetch_prices.py",     "price CSVs in data/raw/prices/"),
        ("Step 1b", "fetch_news.py",        "news JSONs in data/raw/news/"),
        ("Step 1c", "sentiment.py",         "sentiment scores via FinBERT"),
        ("Step 1d", "build_dataset.py",     "merged CSVs in data/processed/"),
        ("Step 2",  "model/train.py",       "checkpoints in model/saved/"),
        ("Step 3",  "shap_explainer.py",    "SHAP outputs in explainability/outputs/"),
        ("Step 4",  "dashboard/app.py",     "this dashboard"),
    ]
    rows = ""
    for step, script, desc in steps:
        rows += f"""
        <tr>
          <td><code style="color:#3a85d4">{step}</code></td>
          <td><code style="color:#c9d4e0">{script}</code></td>
          <td style="color:#506070">{desc}</td>
        </tr>"""
    st.markdown(f"""
    <table class="data-table">
      <thead><tr><th>Step</th><th>Script</th><th>Description</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Quick Navigation</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    for col, icon, title, desc in [
        (c1, "[D]", "Company",  "Charts, metrics, financials"),
        (c2, "[S]", "Screener", "Filter stocks by criteria"),
        (c3, "[P]", "Predict",  "MC Dropout price forecast"),
        (c4, "[E]", "Explain",  "SHAP feature attribution"),
    ]:
        with col:
            st.markdown(f"""
            <div class="metric-card" style="cursor:pointer">
              <div style="font-size:22px;margin-bottom:6px">{icon}</div>
              <div style="font-size:13px;font-weight:600;color:#c9d4e0">{title}</div>
              <div style="font-size:11px;color:#506070;margin-top:4px">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: COMPANY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "[COMPANY]":
    if df is None:
        st.warning(f"No processed data for {ticker}. Run pipeline/build_dataset.py first.")
        st.stop()

    sym = currency_for(ticker)
    latest = df.iloc[-1]
    prev   = df.iloc[-2]
    chg    = latest["Close"] - prev["Close"]
    chg_p  = chg / prev["Close"] * 100

    # Header
    exchange = "NSE India" if ticker.endswith(".NS") else "NASDAQ"
    st.markdown(f"""
    <div style="margin-bottom:20px">
      <div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap">
        <span style="font-size:24px;font-weight:600;color:#e0eaf5">{ticker}</span>
        <span class="exchange-badge">{exchange}</span>
      </div>
      <div style="display:flex;align-items:baseline;gap:16px;margin-top:8px">
        <span style="font-family:'IBM Plex Mono',monospace;font-size:30px;color:#e0eaf5">{sym}{latest['Close']:,.2f}</span>
        <span class="{color_change(chg)}" style="font-family:'IBM Plex Mono',monospace;font-size:15px">
          {'+' if chg>=0 else ''}{sym}{chg:,.2f} ({'+' if chg_p>=0 else ''}{chg_p:.2f}%)
        </span>
        <span style="font-size:11px;color:#2a3a4a">Last: {str(latest['Date'])[:10]}</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Key metrics
    st.markdown('<div class="section-title">Key Metrics</div>', unsafe_allow_html=True)
    mcols = st.columns(6)
    metrics_data = [
        ("RSI (14)", f"{latest.get('RSI', 0):.1f}", ""),
        ("MACD",     f"{latest.get('MACD', 0):.3f}", ""),
        ("BB Width", f"{latest.get('BB_Width', 0):.3f}", ""),
        ("EMA 20",   f"{sym}{latest.get('EMA_20', 0):,.2f}", ""),
        ("SMA 50",   f"{sym}{latest.get('SMA_50', 0):,.2f}", ""),
        ("Sent. Compound", f"{latest.get('sent_compound', 0):+.3f}", "FinBERT"),
    ]
    for col, (label, value, sub) in zip(mcols, metrics_data):
        with col:
            st.markdown(f"""
            <div class="metric-card">
              <div class="metric-label">{label}</div>
              <div class="metric-value" style="font-size:17px">{value}</div>
              {'<div class="metric-sub">' + sub + '</div>' if sub else ''}
            </div>
            """, unsafe_allow_html=True)

    # Tabs
    tabs = st.tabs(["[PRICE]", "[TECHNICAL]", "[SENTIMENT]", "[DATA]"])

    # ── Tab 1: Price ──
    with tabs[0]:
        window = st.select_slider("Window", options=[30, 90, 180, 365, "All"], value=180)
        plot_df = df if window == "All" else df.iloc[-int(window):]

        fig = make_subplots(rows=2, cols=1, row_heights=[0.75, 0.25], shared_xaxes=True, vertical_spacing=0.04)

        # Candlestick
        fig.add_trace(go.Candlestick(
            x=plot_df["Date"], open=plot_df["Open"], high=plot_df["High"],
            low=plot_df["Low"], close=plot_df["Close"],
            increasing_line_color="#28a745", decreasing_line_color="#dc3545",
            name="OHLC", showlegend=False,
        ), row=1, col=1)

        # EMA / SMA overlays
        fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["EMA_20"],
            line=dict(color="#3a85d4", width=1.2), name="EMA 20"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["SMA_50"],
            line=dict(color="#e0a020", width=1.2, dash="dot"), name="SMA 50"), row=1, col=1)

        # Bollinger Bands
        fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["BB_Upper"],
            line=dict(color="#506070", width=0.8, dash="dash"), name="BB Upper"), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df["Date"], y=plot_df["BB_Lower"],
            line=dict(color="#506070", width=0.8, dash="dash"), name="BB Lower",
            fill="tonexty", fillcolor="rgba(80,96,112,0.05)"), row=1, col=1)

        # Volume
        colors_vol = ["#28a745" if c >= o else "#dc3545" for c, o in zip(plot_df["Close"], plot_df["Open"])]
        fig.add_trace(go.Bar(x=plot_df["Date"], y=plot_df["Volume"],
            marker_color=colors_vol, name="Volume", opacity=0.6), row=2, col=1)

        layout = {**PLOTLY_LAYOUT,
                  "height": 480,
                  "yaxis": {**PLOTLY_LAYOUT["xaxis"], "tickprefix": sym},
                  "xaxis2": PLOTLY_LAYOUT["xaxis"],
                  "yaxis2": {**PLOTLY_LAYOUT["xaxis"], "tickformat": ".2s"},
                  "margin": dict(l=0, r=0, t=10, b=0),
                  "xaxis_rangeslider_visible": False}
        fig.update_layout(**layout)
        st.plotly_chart(fig, use_container_width=True)

    # ── Tab 2: Technical ──
    with tabs[1]:
        plot_df2 = df.iloc[-180:]
        fig2 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                             subplot_titles=["RSI (14)", "MACD"])
        fig2.add_trace(go.Scatter(x=plot_df2["Date"], y=plot_df2["RSI"],
            line=dict(color="#3a85d4", width=1.5), name="RSI"), row=1, col=1)
        fig2.add_hline(y=70, line=dict(color="#dc3545", dash="dash", width=0.8), row=1, col=1)
        fig2.add_hline(y=30, line=dict(color="#28a745", dash="dash", width=0.8), row=1, col=1)
        fig2.add_trace(go.Bar(x=plot_df2["Date"], y=plot_df2["MACD_Hist"],
            marker_color=["#28a745" if v >= 0 else "#dc3545" for v in plot_df2["MACD_Hist"]],
            name="MACD Hist"), row=2, col=1)
        fig2.add_trace(go.Scatter(x=plot_df2["Date"], y=plot_df2["MACD"],
            line=dict(color="#3a85d4", width=1.2), name="MACD"), row=2, col=1)
        fig2.add_trace(go.Scatter(x=plot_df2["Date"], y=plot_df2["MACD_Signal"],
            line=dict(color="#e0a020", width=1.2, dash="dot"), name="Signal"), row=2, col=1)
        fig2.update_layout(**{**PLOTLY_LAYOUT, "height": 380,
                               "margin": dict(l=0, r=0, t=30, b=0)})
        st.plotly_chart(fig2, use_container_width=True)

    # ── Tab 3: Sentiment ──
    with tabs[2]:
        plot_df3 = df.iloc[-90:]
        fig3 = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                             subplot_titles=["Sentiment Compound (FinBERT)", "Pos / Neg Breakdown"])
        fig3.add_trace(go.Scatter(x=plot_df3["Date"], y=plot_df3["sent_compound"],
            line=dict(color="#3a85d4", width=1.5), name="Compound",
            fill="tozeroy", fillcolor="rgba(58,133,212,0.08)"), row=1, col=1)
        fig3.add_hline(y=0, line=dict(color="#506070", width=0.8), row=1, col=1)
        fig3.add_trace(go.Bar(x=plot_df3["Date"], y=plot_df3["sent_positive"],
            marker_color="#28a745", name="Positive", opacity=0.7), row=2, col=1)
        fig3.add_trace(go.Bar(x=plot_df3["Date"], y=-plot_df3["sent_negative"],
            marker_color="#dc3545", name="Negative (inv.)", opacity=0.7), row=2, col=1)
        fig3.update_layout(**{**PLOTLY_LAYOUT, "height": 360,
                               "margin": dict(l=0, r=0, t=30, b=0),
                               "barmode": "overlay"})
        st.plotly_chart(fig3, use_container_width=True)

    # ── Tab 4: Data Table ──
    with tabs[3]:
        disp_cols = ["Date", "Open", "High", "Low", "Close", "Volume",
                     "RSI", "MACD", "EMA_20", "SMA_50", "sent_compound"]
        st.dataframe(
            df[disp_cols].tail(60).sort_values("Date", ascending=False)
            .style.format({c: "{:.2f}" for c in disp_cols[1:] if c != "Date"}),
            use_container_width=True, height=400,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SCREENER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "[SCREENER]":
    st.markdown('<div style="font-size:20px;font-weight:600;color:#e0eaf5;margin-bottom:20px">Stock Screener</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
      Filter all stocks using the criteria below. Leave sliders at extremes to include all values.
    </div>
    """, unsafe_allow_html=True)

    # Collect latest metrics for all tickers
    rows_data = []
    for t in ALL_TICKERS:
        d = load_ticker_df(t)
        if d is None: continue
        l = d.iloc[-1]
        rows_data.append({
            "Ticker":         t,
            "Exchange":       "NSE" if t.endswith(".NS") else "NASDAQ",
            "Close":          round(l["Close"], 2),
            "RSI":            round(l.get("RSI", 0), 1),
            "MACD":           round(l.get("MACD", 0), 4),
            "BB_Width":       round(l.get("BB_Width", 0), 4),
            "EMA_20":         round(l.get("EMA_20", 0), 2),
            "SMA_50":         round(l.get("SMA_50", 0), 2),
            "Sent_Compound":  round(l.get("sent_compound", 0), 4),
            "Model":          "Y" if checkpoint_exists(t) else "—",
            "SHAP":           "Y" if shap_csv_exists(t) else "—",
        })

    if not rows_data:
        st.warning("No processed data found. Run pipeline first.")
        st.stop()

    screen_df = pd.DataFrame(rows_data)

    # Filters
    st.markdown('<div class="section-title">Filters</div>', unsafe_allow_html=True)
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        rsi_range = st.slider("RSI", 0.0, 100.0, (0.0, 100.0), step=1.0)
    with fc2:
        sent_range = st.slider("Sentiment Compound", -1.0, 1.0, (-1.0, 1.0), step=0.05)
    with fc3:
        exchange_filter = st.multiselect("Exchange", ["NASDAQ", "NSE"], default=["NASDAQ", "NSE"])

    mask = (
        (screen_df["RSI"] >= rsi_range[0]) & (screen_df["RSI"] <= rsi_range[1]) &
        (screen_df["Sent_Compound"] >= sent_range[0]) & (screen_df["Sent_Compound"] <= sent_range[1]) &
        (screen_df["Exchange"].isin(exchange_filter))
    )
    filtered = screen_df[mask]

    st.markdown(f'<div class="section-title">Results — {len(filtered)} stocks</div>', unsafe_allow_html=True)

    # Predefined screens
    st.markdown("**Quick Screens:**", unsafe_allow_html=False)
    qc1, qc2, qc3 = st.columns(3)
    with qc1:
        if st.button("[RSI] RSI Oversold (< 35)"):
            filtered = screen_df[screen_df["RSI"] < 35]
    with qc2:
        if st.button("[SENT] Positive Sentiment > 0.3"):
            filtered = screen_df[screen_df["Sent_Compound"] > 0.3]
    with qc3:
        if st.button("[MACD] MACD Positive"):
            filtered = screen_df[screen_df["MACD"] > 0]

    if filtered.empty:
        st.info("No stocks match the current criteria.")
    else:
        st.dataframe(
            filtered.style
            .background_gradient(subset=["RSI"], cmap="RdYlGn_r", vmin=0, vmax=100)
            .background_gradient(subset=["Sent_Compound"], cmap="RdYlGn", vmin=-1, vmax=1)
            .format({"Close": "{:.2f}", "MACD": "{:.4f}", "BB_Width": "{:.4f}",
                     "EMA_20": "{:.2f}", "SMA_50": "{:.2f}", "Sent_Compound": "{:+.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

    # Radar / comparison chart
    if len(rows_data) >= 2:
        st.markdown('<div class="section-title">Metric Comparison</div>', unsafe_allow_html=True)
        norm_cols = ["RSI", "Sent_Compound", "BB_Width"]
        fig_bar = go.Figure()
        for _, row in screen_df.iterrows():
            fig_bar.add_trace(go.Bar(name=row["Ticker"],
                x=norm_cols, y=[row[c] for c in norm_cols],
                marker_color=["#3a85d4", "#28a745", "#e0a020"]))
        fig_bar.update_layout(**{**PLOTLY_LAYOUT, "barmode": "group", "height": 280,
                                  "margin": dict(l=0, r=0, t=10, b=0)})
        st.plotly_chart(fig_bar, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "[PREDICT]":
    st.markdown('<div style="font-size:20px;font-weight:600;color:#e0eaf5;margin-bottom:20px">Monte Carlo Dropout Prediction</div>', unsafe_allow_html=True)

    if df is None:
        st.warning(f"No processed data for {ticker}. Run pipeline first.")
        st.stop()

    if not checkpoint_exists(ticker):
        st.markdown(f"""
        <div class="warn-box">
          No trained model checkpoint found for <code>{ticker}</code>.<br>
          Run: <code>python model/train.py</code>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    sym = currency_for(ticker)
    latest = df.iloc[-1]

    st.markdown(f"""
    <div class="info-box">
      Runs 100 forward passes with MC Dropout active → mean prediction + 95% confidence interval.
      Using last {SEQUENCE_LENGTH} trading days as input sequence.
    </div>
    """, unsafe_allow_html=True)

    if st.button("▶ Run Prediction", type="primary"):
        with st.spinner("Running Monte Carlo inference..."):
            result = run_mc_prediction(ticker, df)

        if result is None:
            st.error("Prediction failed — check model/saved/ for checkpoint files.")
        elif "error" in result:
            st.error(f"Error: {result['error']}")
        else:
            chg_pred = result["mean"] - latest["Close"]
            chg_pct  = chg_pred / latest["Close"] * 100

            pc1, pc2 = st.columns([1, 1])
            with pc1:
                st.markdown(f"""
                <div class="pred-box">
                  <div class="metric-label">Predicted Next Close — {ticker}</div>
                  <div class="pred-price">{sym}{result['mean']:,.2f}</div>
                  <div class="{color_change(chg_pred)}" style="font-family:'IBM Plex Mono',monospace;font-size:14px;margin-top:4px">
                    {'+' if chg_pred>=0 else ''}{sym}{chg_pred:,.2f} ({'+' if chg_pct>=0 else ''}{chg_pct:.2f}%)
                  </div>
                  <div class="pred-ci" style="margin-top:12px">
                    95% CI: [{sym}{result['lower_95']:,.2f} — {sym}{result['upper_95']:,.2f}]<br>
                    Std dev: {sym}{result['std']:,.2f}
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with pc2:
                st.markdown(f"""
                <div class="metric-card" style="height:100%">
                  <div class="metric-label">Current Close</div>
                  <div class="metric-value">{sym}{latest['Close']:,.2f}</div>
                  <hr class="h-divider">
                  <div class="metric-label">CI Width</div>
                  <div style="font-family:'IBM Plex Mono',monospace;font-size:16px;color:#c9d4e0">
                    {sym}{result['upper_95'] - result['lower_95']:,.2f}
                  </div>
                  <div style="font-size:11px;color:#506070;margin-top:4px">
                    Narrower = more confident
                  </div>
                </div>
                """, unsafe_allow_html=True)

            # Attention weights chart
            st.markdown('<div class="section-title">Attention Weights (Input Sequence)</div>', unsafe_allow_html=True)
            attn = result["attn"]
            days = [f"t-{len(attn)-i-1}" for i in range(len(attn))]
            fig_attn = go.Figure()
            fig_attn.add_trace(go.Scatter(
                x=days, y=attn,
                fill="tozeroy", fillcolor="rgba(58,133,212,0.15)",
                line=dict(color="#3a85d4", width=1.8),
                name="Attention weight",
            ))
            fig_attn.update_layout(**{**PLOTLY_LAYOUT, "height": 200,
                                      "margin": dict(l=0, r=0, t=10, b=0),
                                      "xaxis": {**PLOTLY_LAYOUT["xaxis"],
                                                "tickangle": -45, "tickfont": dict(size=9)}})
            st.plotly_chart(fig_attn, use_container_width=True)
            st.markdown("""
            <div class="info-box">
              Higher attention weight → the model placed more importance on that day's features when forming this prediction.
            </div>
            """, unsafe_allow_html=True)

            # Historical context
            st.markdown('<div class="section-title">Historical Context</div>', unsafe_allow_html=True)
            hist = df.tail(90)
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(x=hist["Date"], y=hist["Close"],
                line=dict(color="#3a85d4", width=1.5), name="Close"))
            pred_date = pd.Timestamp(latest["Date"]) + pd.Timedelta(days=1)
            fig_hist.add_trace(go.Scatter(
                x=[latest["Date"], pred_date],
                y=[latest["Close"], result["mean"]],
                line=dict(color="#e0a020", width=1.5, dash="dot"),
                name="Prediction",
                mode="lines+markers",
                marker=dict(size=7, color="#e0a020"),
            ))
            fig_hist.add_shape(type="rect",
                x0=latest["Date"], x1=pred_date,
                y0=result["lower_95"], y1=result["upper_95"],
                fillcolor="rgba(224,160,32,0.08)", line=dict(width=0))
            fig_hist.update_layout(**{**PLOTLY_LAYOUT, "height": 260,
                                      "margin": dict(l=0, r=0, t=10, b=0),
                                      "yaxis": {**PLOTLY_LAYOUT["yaxis"], "tickprefix": sym}})
            st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.markdown(f"""
        <div style="text-align:center;padding:60px 0;color:#2a3a4a">
          <div style="font-size:40px;margin-bottom:12px">[P]</div>
          <div style="font-size:14px">Click <strong style="color:#506070">Run Prediction</strong> to forecast next close for {ticker}</div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: EXPLAIN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "[EXPLAIN]":
    st.markdown('<div style="font-size:20px;font-weight:600;color:#e0eaf5;margin-bottom:20px">SHAP Feature Explainability</div>', unsafe_allow_html=True)

    shap_data = load_shap_csv(ticker)

    if shap_data is None:
        st.markdown(f"""
        <div class="warn-box">
          No SHAP data for <code>{ticker}</code>. Run:<br>
          <code>python explainability/shap_explainer.py --ticker {ticker}</code>
        </div>
        """, unsafe_allow_html=True)
    else:
        top_n   = st.slider("Features to show", 5, len(FEATURE_COLS), 12)
        top     = shap_data.head(top_n)
        max_val = top.iloc[0]

        st.markdown('<div class="section-title">Feature Importance (Mean |SHAP|)</div>', unsafe_allow_html=True)

        # SHAP bar chart
        fig_shap = go.Figure()
        colors_shap = [GROUP_COLORS.get(get_group(f), "#6a84a0") for f in top.index[::-1]]
        fig_shap.add_trace(go.Bar(
            x=top.values[::-1], y=top.index[::-1],
            orientation="h",
            marker_color=colors_shap,
            text=[f"{v:.5f}" for v in top.values[::-1]],
            textposition="outside",
            textfont=dict(size=10, color="#6a84a0", family="IBM Plex Mono"),
        ))
        fig_shap.update_layout(**{**PLOTLY_LAYOUT,
            "height": max(280, top_n * 32),
            "margin": dict(l=0, r=80, t=10, b=0),
            "xaxis": {**PLOTLY_LAYOUT["xaxis"], "title": "Mean |SHAP value|"},
            "yaxis": {**PLOTLY_LAYOUT["yaxis"], "tickfont": dict(size=11, family="IBM Plex Mono")},
        })
        st.plotly_chart(fig_shap, use_container_width=True)

        # Feature group breakdown
        st.markdown('<div class="section-title">Group Breakdown</div>', unsafe_allow_html=True)
        group_totals = {}
        for feat, val in shap_data.items():
            g = get_group(feat)
            group_totals[g] = group_totals.get(g, 0) + val

        fig_pie = go.Figure(go.Pie(
            labels=list(group_totals.keys()),
            values=list(group_totals.values()),
            hole=0.5,
            marker=dict(colors=[GROUP_COLORS.get(g, "#6a84a0") for g in group_totals]),
            textfont=dict(size=12, family="IBM Plex Mono"),
        ))
        fig_pie.update_layout(**{**PLOTLY_LAYOUT, "height": 260,
                                  "margin": dict(l=0, r=0, t=10, b=0),
                                  "showlegend": True})
        gc1, gc2 = st.columns([1, 1])
        with gc1:
            st.plotly_chart(fig_pie, use_container_width=True)
        with gc2:
            for g, total in sorted(group_totals.items(), key=lambda x: -x[1]):
                pct = total / sum(group_totals.values()) * 100
                color = GROUP_COLORS.get(g, "#6a84a0")
                bar_w = int(pct * 1.4)
                st.markdown(f"""
                <div class="shap-bar-wrap" style="margin:8px 0">
                  <div class="shap-label">{g}</div>
                  <div class="shap-bar" style="width:{bar_w}px;background:{color};opacity:0.7"></div>
                  <div class="shap-val">{pct:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

        # Detail table
        st.markdown('<div class="section-title">All Features — Ranked</div>', unsafe_allow_html=True)
        rows = ""
        for rank, (feat, val) in enumerate(shap_data.items(), 1):
            group = get_group(feat)
            color = GROUP_COLORS.get(group, "#6a84a0")
            bar_w = int(val / max_val * 100)
            rows += f"""
            <tr>
              <td style="color:#2a4060;text-align:center">{rank}</td>
              <td><code style="color:{color}">{feat}</code></td>
              <td><span style="color:{color};font-size:11px">{group}</span></td>
              <td style="font-family:'IBM Plex Mono',monospace">{val:.6f}</td>
              <td><div style="background:{color};height:7px;width:{bar_w}px;border-radius:2px;opacity:0.6"></div></td>
            </tr>"""
        st.markdown(f"""
        <table class="data-table">
          <thead><tr><th>#</th><th>Feature</th><th>Group</th><th>Mean |SHAP|</th><th>Importance</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
        """, unsafe_allow_html=True)

    # Cross-ticker comparison
    cross_path = "explainability/outputs/cross_ticker_shap.csv"
    if os.path.exists(cross_path):
        st.markdown('<div class="section-title">Cross-Ticker Feature Comparison</div>', unsafe_allow_html=True)
        cross_df = pd.read_csv(cross_path, index_col=0)
        tickers_present = [c for c in cross_df.columns if c != "avg"]

        if tickers_present:
            fig_cross = go.Figure()
            top_feats = cross_df.head(10).index.tolist()
            for t in tickers_present:
                if t in cross_df.columns:
                    fig_cross.add_trace(go.Bar(
                        name=t,
                        x=top_feats,
                        y=[cross_df.loc[f, t] if f in cross_df.index else 0 for f in top_feats],
                    ))
            fig_cross.update_layout(**{**PLOTLY_LAYOUT, "barmode": "group", "height": 300,
                                        "margin": dict(l=0, r=0, t=10, b=0),
                                        "xaxis": {**PLOTLY_LAYOUT["xaxis"],
                                                  "tickangle": -35, "tickfont": dict(size=10)}})
            st.plotly_chart(fig_cross, use_container_width=True)
