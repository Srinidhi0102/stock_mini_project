# explainability/feature_report.py
# Step 3b — Generate a self-contained HTML explainability report
#
# Reads the saved CSV artefacts from shap_explainer.py and weaves them
# into a dark-themed, interactive HTML report with:
#   - Per-ticker ranked feature importance tables
#   - Embedded PNG charts (base64, no external deps)
#   - Cross-ticker comparison table
#   - Feature-group annotations (Technical / Sentiment / OHLCV)
#
# Usage:
#   python explainability/feature_report.py
#   → explainability/outputs/shap_report.html

import os
import sys
import base64
import glob
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_TICKERS

OUTPUT_DIR  = "explainability/outputs"
REPORT_PATH = os.path.join(OUTPUT_DIR, "shap_report.html")

# Feature group classification
FEATURE_GROUPS = {
    "OHLCV":       {"Open", "High", "Low", "Close", "Volume"},
    "Technical":   {"RSI", "MACD", "MACD_Signal", "MACD_Hist",
                    "BB_Upper", "BB_Lower", "BB_Width", "EMA_20", "SMA_50"},
    "Sentiment":   {"sent_positive", "sent_negative", "sent_neutral", "sent_compound"},
}

GROUP_COLORS = {
    "OHLCV":     "#4A90D9",
    "Technical": "#27AE60",
    "Sentiment": "#E84545",
    "Other":     "#888888",
}

def get_group(feat: str) -> str:
    for g, feats in FEATURE_GROUPS.items():
        if feat in feats:
            return g
    return "Other"


def img_tag(path: str, alt: str = "", width: str = "100%") -> str:
    if not os.path.exists(path):
        return f"<p style='color:#888'>Chart not found: {path}</p>"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f'<img src="data:image/png;base64,{b64}" alt="{alt}" style="width:{width};border-radius:8px;margin:8px 0">'


def feature_table(mean_abs: pd.Series, top_n: int = 18) -> str:
    rows = ""
    for rank, (feat, val) in enumerate(mean_abs.head(top_n).items(), 1):
        group = get_group(feat)
        color = GROUP_COLORS.get(group, "#888")
        bar_w = int(val / mean_abs.iloc[0] * 120)
        rows += f"""
        <tr>
          <td style="color:#aaa;text-align:center">{rank}</td>
          <td><code style="color:{color}">{feat}</code></td>
          <td><span style="background:{color};opacity:.25;color:{color};
               border:1px solid {color};border-radius:3px;padding:1px 6px;font-size:11px">
               {group}</span></td>
          <td style="font-family:monospace;color:#e0e6f0">{val:.6f}</td>
          <td><div style="background:{color};height:10px;width:{bar_w}px;
               border-radius:3px;opacity:.7"></div></td>
        </tr>"""
    return f"""
    <table style="width:100%;border-collapse:collapse;font-size:13px">
      <thead>
        <tr style="color:#7a9cc9;border-bottom:1px solid #1e2d3d;text-align:left">
          <th style="padding:6px 8px">#</th>
          <th style="padding:6px 8px">Feature</th>
          <th style="padding:6px 8px">Group</th>
          <th style="padding:6px 8px">Mean |SHAP|</th>
          <th style="padding:6px 8px">Importance</th>
        </tr>
      </thead>
      <tbody style="color:#c8d8e8">{rows}</tbody>
    </table>"""


def build_report():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Discover which tickers have output CSVs
    csvs = glob.glob(os.path.join(OUTPUT_DIR, "*_mean_abs_shap.csv"))
    tickers_found = []
    for c in sorted(csvs):
        base = Path(c).stem.replace("_mean_abs_shap", "")
        # Map safe name back to ticker
        for t in ALL_TICKERS:
            if t.replace(".", "_") == base:
                tickers_found.append((t, base, c))
                break

    if not tickers_found:
        print("  [WARN]  No SHAP CSVs found. Run shap_explainer.py first.")
        return

    # ── Ticker sections ──
    ticker_sections = ""
    all_series = {}
    for ticker, safe, csv_path in tickers_found:
        df = pd.read_csv(csv_path).set_index("feature")["mean_abs_shap"]
        all_series[ticker] = df

        summary_img  = os.path.join(OUTPUT_DIR, f"{safe}_shap_summary.png")
        heatmap_img  = os.path.join(OUTPUT_DIR, f"{safe}_shap_heatmap.png")
        attn_img     = os.path.join(OUTPUT_DIR, f"{safe}_attn_vs_shap.png")
        top_feat     = df.index[0]
        top_val      = df.iloc[0]
        top_group    = get_group(top_feat)
        top_color    = GROUP_COLORS.get(top_group, "#888")

        ticker_sections += f"""
        <section style="margin:40px 0;padding:28px;background:#111b26;border-radius:12px;
                         border:1px solid #1e2d3d">
          <h2 style="color:#4A90D9;margin:0 0 6px">{ticker}</h2>
          <p style="color:#7a9cc9;margin:0 0 20px;font-size:13px">
            Most influential feature:
            <code style="color:{top_color}">{top_feat}</code>
            <span style="color:#aaa">({top_group} group) — mean |SHAP| = {top_val:.6f}</span>
          </p>

          <div style="display:grid;grid-template-columns:1fr 1fr;gap:20px">
            <div>
              <h3 style="color:#a0b8d0;font-size:14px;margin:0 0 10px">Feature Importance Table</h3>
              {feature_table(df)}
            </div>
            <div>
              <h3 style="color:#a0b8d0;font-size:14px;margin:0 0 10px">Summary Bar Chart</h3>
              {img_tag(summary_img, f"{ticker} SHAP summary")}
            </div>
          </div>

          <div style="margin-top:20px">
            <h3 style="color:#a0b8d0;font-size:14px;margin:0 0 10px">SHAP × Time-Step Heat-map</h3>
            {img_tag(heatmap_img, f"{ticker} heat-map")}
          </div>

          <div style="margin-top:20px">
            <h3 style="color:#a0b8d0;font-size:14px;margin:0 0 10px">Attention Weights vs. SHAP Importance</h3>
            {img_tag(attn_img, f"{ticker} attention vs shap")}
          </div>
        </section>"""

    # ── Cross-ticker table ──
    cross_path = os.path.join(OUTPUT_DIR, "cross_ticker_shap.csv")
    cross_html = ""
    if os.path.exists(cross_path):
        cross = pd.read_csv(cross_path, index_col=0)
        tickers_in_cross = [c for c in cross.columns if c != "avg"]
        header = "<tr style='color:#7a9cc9;border-bottom:1px solid #1e2d3d'>"
        header += "<th style='padding:6px 10px;text-align:left'>Feature</th>"
        header += "<th style='padding:6px 10px'>Group</th>"
        for t in tickers_in_cross:
            header += f"<th style='padding:6px 10px'>{t}</th>"
        header += "<th style='padding:6px 10px'>AVG</th></tr>"

        body = ""
        for feat, row in cross.head(18).iterrows():
            group = get_group(feat)
            color = GROUP_COLORS.get(group, "#888")
            cells = f"<td style='padding:5px 10px'><code style='color:{color}'>{feat}</code></td>"
            cells += f"<td style='padding:5px 10px'><span style='color:{color};font-size:11px'>{group}</span></td>"
            for t in tickers_in_cross:
                v = row.get(t, 0)
                cells += f"<td style='padding:5px 10px;font-family:monospace;color:#c8d8e8;text-align:center'>{v:.5f}</td>"
            avg = row.get("avg", 0)
            cells += f"<td style='padding:5px 10px;font-family:monospace;color:#4A90D9;font-weight:bold;text-align:center'>{avg:.5f}</td>"
            body += f"<tr>{cells}</tr>"

        cross_html = f"""
        <section style="margin:40px 0;padding:28px;background:#111b26;border-radius:12px;
                         border:1px solid #1e2d3d">
          <h2 style="color:#4A90D9;margin:0 0 16px">Cross-Ticker Feature Ranking</h2>
          <p style="color:#7a9cc9;font-size:13px;margin:0 0 16px">
            Mean |SHAP| per feature averaged across all tickers —
            shows which signals matter universally vs. per-stock.
          </p>
          <div style="overflow-x:auto">
            <table style="width:100%;border-collapse:collapse;font-size:13px">
              <thead>{header}</thead>
              <tbody>{body}</tbody>
            </table>
          </div>
        </section>"""

    # ── Legend ──
    legend_items = "".join(
        f'<span style="margin-right:20px"><span style="display:inline-block;width:12px;height:12px;'
        f'border-radius:2px;background:{c};vertical-align:middle;margin-right:5px"></span>'
        f'<span style="color:#aaa;font-size:12px">{g}</span></span>'
        for g, c in GROUP_COLORS.items()
    )

    # ── Full HTML ──
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>SHAP Explainability Report — Stock Predictor</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #0a1017;
    color: #c8d8e8;
    padding: 32px;
    max-width: 1280px;
    margin: 0 auto;
    line-height: 1.6;
  }}
  code {{ font-family: "SF Mono", "Fira Code", monospace; font-size: 12px; }}
  table tr:hover {{ background: #0f1923; }}
  h1 {{ font-size: 26px; font-weight: 700; color: #e0e6f0; }}
  h2 {{ font-size: 20px; font-weight: 600; }}
  h3 {{ font-size: 15px; font-weight: 600; }}
  a  {{ color: #4A90D9; text-decoration: none; }}
</style>
</head>
<body>

<header style="margin-bottom:36px;padding-bottom:20px;border-bottom:1px solid #1e2d3d">
  <h1 style="margin-bottom:8px">[S] SHAP Explainability Report</h1>
  <p style="color:#7a9cc9;font-size:14px">
    Step 3 — DeepExplainer (SHAP) applied to LSTM + Attention model<br>
    Tickers covered: <strong style="color:#e0e6f0">{", ".join(t for t,_,_ in tickers_found)}</strong>
  </p>
  <div style="margin-top:14px">{legend_items}</div>
</header>

<section style="padding:20px;background:#111b26;border-radius:10px;border:1px solid #1e2d3d;margin-bottom:36px">
  <h2 style="color:#a0b8d0;font-size:15px;margin-bottom:10px">How to read this report</h2>
  <ul style="color:#8a9eb8;font-size:13px;padding-left:18px;line-height:1.8">
    <li><strong style="color:#c8d8e8">Mean |SHAP|</strong> — average absolute SHAP value across all test sequences and time steps. Higher = more influential.</li>
    <li><strong style="color:#c8d8e8">Heat-map</strong> — SHAP values per feature per day. Red = pushed prediction up, Blue = pushed it down.</li>
    <li><strong style="color:#c8d8e8">Attention vs. SHAP</strong> — compares the model's internal attention weights with SHAP's external attribution. Alignment = model is consistent.</li>
    <li><strong style="color:#c8d8e8">Cross-ticker table</strong> — aggregates importance across all stocks to surface universally predictive signals.</li>
  </ul>
</section>

{ticker_sections}
{cross_html}

<footer style="margin-top:48px;padding-top:16px;border-top:1px solid #1e2d3d;
               color:#4a6070;font-size:12px;text-align:center">
  Generated by stock_predictor / explainability/feature_report.py
</footer>

</body>
</html>"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"\n  [OK]  Report saved → {REPORT_PATH}")
    return REPORT_PATH


if __name__ == "__main__":
    build_report()
