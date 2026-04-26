# explainability/shap_explainer.py
# Step 3a — SHAP-based feature importance for LSTM + Attention model
#
# Approach: DeepExplainer (exact SHAP for deep learning)
#   - Wraps the LSTM+Attention model in a thin PyTorch wrapper
#     that returns only the scalar prediction (SHAP doesn't need attn weights)
#   - Uses a background sample from the training set as the SHAP baseline
#   - Computes SHAP values for a batch of test sequences
#   - Aggregates across time steps → per-feature importance
#
# Output artefacts (saved to explainability/outputs/):
#   {ticker}_shap_values.npy       — raw SHAP array (n_samples, seq_len, n_features)
#   {ticker}_mean_abs_shap.csv     — mean |SHAP| per feature, ranked
#   {ticker}_shap_summary.png      — bar chart of top-N features
#   {ticker}_shap_heatmap.png      — SHAP × time-step heat-map for one sample
#
# Usage:
#   python explainability/shap_explainer.py           # runs all tickers in config
#   python explainability/shap_explainer.py --ticker AAPL --n_samples 50

import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import torch
import shap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_TICKERS, PROCESSED_DIR
from model.dataset import load_ticker_data, FEATURE_COLS, SEQUENCE_LENGTH
from model.lstm_attention import LSTMAttentionModel

warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────────

CHECKPOINT_DIR = "model/saved"
OUTPUT_DIR     = "explainability/outputs"
TOP_N_FEATURES = 10          # features shown in summary bar chart
BG_SAMPLES     = 100         # background samples for DeepExplainer baseline
N_EXPLAIN      = 50          # test samples to explain
HIDDEN_SIZE    = 128
NUM_LAYERS     = 2
DROPOUT        = 0.3


# ── Thin wrapper (scalar output) ───────────────────────────────────────────────

class _ScalarModel(torch.nn.Module):
    """
    Strips the attention-weight output so SHAP sees a model with a single
    scalar output: (batch, seq_len, n_features) → (batch, 1).
    """
    def __init__(self, base_model: LSTMAttentionModel):
        super().__init__()
        self.base = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.base(x)
        return out   # (batch, 1)


# ── Loader helpers ─────────────────────────────────────────────────────────────

def _load_model(ticker: str, device: torch.device) -> _ScalarModel:
    ckpt = os.path.join(CHECKPOINT_DIR, f"{ticker.replace('.', '_')}_best.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(
            f"No checkpoint for {ticker}. Run model/train.py first.\n  Expected: {ckpt}"
        )
    base = LSTMAttentionModel(
        n_features=len(FEATURE_COLS),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)
    base.load_state_dict(torch.load(ckpt, map_location=device))
    base.eval()
    return _ScalarModel(base).to(device)


# ── Core explainer ─────────────────────────────────────────────────────────────

def compute_shap(
    ticker:    str,
    n_explain: int = N_EXPLAIN,
    bg_samples: int = BG_SAMPLES,
    device:    torch.device = None,
) -> dict:
    """
    Compute SHAP values for `n_explain` test samples of `ticker`.

    Returns dict:
        shap_values  : np.ndarray  (n_explain, seq_len, n_features)
        X_test       : np.ndarray  (n_explain, seq_len, n_features)
        feature_cols : list[str]
        mean_abs     : pd.Series   (n_features,) — mean |SHAP| per feature
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\n{'='*55}")
    print(f"  SHAP: {ticker}")
    print(f"{'='*55}")

    # ── Load data ──
    X_train, _, _, _, X_test, _, _, _ = load_ticker_data(ticker)

    # Background: random subset of training sequences
    bg_idx = np.random.choice(len(X_train), size=min(bg_samples, len(X_train)), replace=False)
    background = torch.tensor(X_train[bg_idx], dtype=torch.float32).to(device)

    # Explain: first n_explain test sequences
    n_explain = min(n_explain, len(X_test))
    X_explain = torch.tensor(X_test[:n_explain], dtype=torch.float32).to(device)

    # ── Build scalar model ──
    model = _load_model(ticker, device)

    # ── DeepExplainer ──
    print(f"  Computing SHAP (background={bg_samples}, explain={n_explain}) ...")
    explainer   = shap.DeepExplainer(model, background)
    shap_values = explainer.shap_values(X_explain, check_additivity=False)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.array(shap_values)

    # ── Aggregate: mean |SHAP| across time steps and samples ──
    # Shape: (n_explain, seq_len, n_features) → (n_features,)
    mean_abs = pd.Series(
        np.abs(shap_values).mean(axis=(0, 1)).flatten(),
        index=FEATURE_COLS,
        name="mean_abs_shap",
    ).sort_values(ascending=False)

    print(f"  [OK]  Done — top feature: {mean_abs.index[0]}  ({mean_abs.iloc[0]:.5f})")

    return {
        "shap_values":  shap_values,
        "X_test":       X_explain.cpu().numpy(),
        "feature_cols": FEATURE_COLS,
        "mean_abs":     mean_abs,
    }


# ── Visualisation helpers ──────────────────────────────────────────────────────

PALETTE = {
    "bar":        "#4A90D9",
    "bar_top":    "#E84545",
    "heatmap":    "RdBu_r",
    "background": "#0F1923",
    "text":       "#E0E6F0",
    "grid":       "#1E2D3D",
}

def _style_axes(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PALETTE["background"])
    ax.tick_params(colors=PALETTE["text"], labelsize=9)
    for spine in ax.spines.values():
        spine.set_edgecolor(PALETTE["grid"])
    ax.title.set_color(PALETTE["text"])
    ax.xaxis.label.set_color(PALETTE["text"])
    ax.yaxis.label.set_color(PALETTE["text"])
    if title:   ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    if xlabel:  ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:  ax.set_ylabel(ylabel, fontsize=9)
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.6, linestyle="--")


def plot_summary_bar(mean_abs: pd.Series, ticker: str, out_path: str, top_n: int = TOP_N_FEATURES):
    """Horizontal bar chart — top-N features by mean |SHAP|."""
    top = mean_abs.head(top_n).iloc[::-1]   # reverse so highest is at top

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(PALETTE["background"])

    colors = [PALETTE["bar_top"] if i == len(top) - 1 else PALETTE["bar"]
              for i in range(len(top))]

    bars = ax.barh(top.index, top.values, color=colors, edgecolor="none", height=0.65)

    # Value labels
    for bar, val in zip(bars, top.values):
        ax.text(val + max(top.values) * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.5f}", va="center", ha="left",
                color=PALETTE["text"], fontsize=8)

    _style_axes(ax,
                title=f"{ticker} — SHAP Feature Importance (Mean |SHAP| over Test Set)",
                xlabel="Mean |SHAP value|",
                ylabel="Feature")
    ax.set_xlim(0, max(top.values) * 1.20)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out_path}")


def plot_shap_heatmap(
    shap_values: np.ndarray,
    feature_cols: list,
    ticker: str,
    out_path: str,
    sample_idx: int = 0,
    top_n: int = TOP_N_FEATURES,
):
    """
    Heat-map of SHAP values for a single sequence.
    Rows = top-N features (by mean |SHAP| across time), Columns = time steps (days ago → today).
    """
    # Pick top-N features for this sample
    sample_shap = shap_values[sample_idx]          # (seq_len, n_features)
    feat_importance = np.abs(sample_shap).mean(axis=0)
    top_idx = np.argsort(feat_importance)[::-1][:top_n].astype(int).tolist()
    top_feats = np.array(feature_cols)[top_idx].tolist()
    hm_data   = sample_shap[:, top_idx]
    if hm_data.ndim == 3:
        hm_data = hm_data.squeeze()
    hm_data = hm_data.T       # (top_n, seq_len)          # (top_n, seq_len)

    seq_len = hm_data.shape[1]
    x_labels = [f"t-{seq_len - i - 1}" if (seq_len - i - 1) % 5 == 0 else ""
                for i in range(seq_len)]

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor(PALETTE["background"])

    vmax = np.abs(hm_data).max()
    hm_data = np.squeeze(hm_data)

    if hm_data.ndim > 2:
        hm_data = hm_data[0]

    
    im = ax.imshow(hm_data, aspect="auto", cmap=PALETTE["heatmap"],
                   vmin=-vmax, vmax=vmax, interpolation="nearest")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.ax.tick_params(colors=PALETTE["text"], labelsize=8)
    cbar.set_label("SHAP value", color=PALETTE["text"], fontsize=9)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_feats, fontsize=9)
    ax.set_xticks(range(seq_len))
    ax.set_xticklabels(x_labels, fontsize=7, rotation=45, ha="right")

    _style_axes(ax,
                title=f"{ticker} — SHAP × Time-Step Heat-map (Sample #{sample_idx})",
                xlabel="Time step (days before prediction)",
                ylabel="Feature")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out_path}")


def plot_attention_vs_shap(
    shap_values: np.ndarray,
    attn_weights: np.ndarray,
    ticker: str,
    out_path: str,
    sample_idx: int = 0,
):
    """
    Dual-axis line plot comparing attention weights vs. total |SHAP| per time step.
    Useful to see whether attention and SHAP agree on which days matter most.
    """
    sample_shap = shap_values[sample_idx]               # (seq_len, n_features)
    shap_per_step = np.abs(sample_shap).sum(axis=1)     # (seq_len,)
    shap_norm     = shap_per_step / shap_per_step.sum()

    if attn_weights.ndim == 2:
        attn = attn_weights[sample_idx]
    else:
        attn = attn_weights   # already 1-D

    seq_len = len(shap_norm)
    x = np.arange(seq_len)
    x_labels = [f"t-{seq_len - i - 1}" for i in range(seq_len)]

    fig, ax1 = plt.subplots(figsize=(12, 4))
    fig.patch.set_facecolor(PALETTE["background"])
    ax1.set_facecolor(PALETTE["background"])

    ax1.fill_between(x, shap_norm, alpha=0.35, color="#4A90D9", label="|SHAP| (normalised)")
    ax1.plot(x, shap_norm, color="#4A90D9", linewidth=1.5)
    ax1.set_ylabel("Normalised |SHAP|", color="#4A90D9", fontsize=9)
    ax1.tick_params(axis="y", labelcolor="#4A90D9", labelsize=8)

    ax2 = ax1.twinx()
    ax2.set_facecolor(PALETTE["background"])
    ax2.plot(x, attn, color="#E84545", linewidth=1.5, linestyle="--", label="Attention weight")
    ax2.set_ylabel("Attention weight", color="#E84545", fontsize=9)
    ax2.tick_params(axis="y", labelcolor="#E84545", labelsize=8)

    ax1.set_xticks(x[::5])
    ax1.set_xticklabels(x_labels[::5], fontsize=7, rotation=45, ha="right")
    ax1.set_xlabel("Time step (days before prediction)", color=PALETTE["text"], fontsize=9)
    ax1.tick_params(axis="x", colors=PALETTE["text"])

    for spine in (*ax1.spines.values(), *ax2.spines.values()):
        spine.set_edgecolor(PALETTE["grid"])

    ax1.set_title(
        f"{ticker} — Attention vs. SHAP per Time Step (Sample #{sample_idx})",
        color=PALETTE["text"], fontsize=12, fontweight="bold", pad=10,
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    leg = ax1.legend(lines1 + lines2, labels1 + labels2,
                     loc="upper left", fontsize=8, framealpha=0.2,
                     facecolor=PALETTE["background"])
    for text in leg.get_texts():
        text.set_color(PALETTE["text"])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: {out_path}")


# ── Full pipeline for one ticker ───────────────────────────────────────────────

def explain_ticker(
    ticker:     str,
    n_explain:  int = N_EXPLAIN,
    bg_samples: int = BG_SAMPLES,
    device:     torch.device = None,
):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    safe = ticker.replace(".", "_")

    # ── Compute SHAP ──
    result = compute_shap(ticker, n_explain=n_explain, bg_samples=bg_samples, device=device)
    shap_values  = result["shap_values"]
    mean_abs     = result["mean_abs"]
    feature_cols = result["feature_cols"]

    # ── Save raw values + CSV ──
    np.save(os.path.join(OUTPUT_DIR, f"{safe}_shap_values.npy"), shap_values)

    csv_path = os.path.join(OUTPUT_DIR, f"{safe}_mean_abs_shap.csv")
    mean_abs.reset_index().rename(columns={"index": "feature"}).to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    # ── Plots ──
    plot_summary_bar(
        mean_abs, ticker,
        out_path=os.path.join(OUTPUT_DIR, f"{safe}_shap_summary.png"),
    )
    plot_shap_heatmap(
        shap_values, feature_cols, ticker,
        out_path=os.path.join(OUTPUT_DIR, f"{safe}_shap_heatmap.png"),
    )

    # Attention vs SHAP — load attention weights from MCPredictor if checkpoint available
    try:
        import pickle
        CKPT = CHECKPOINT_DIR
        sx_path = os.path.join(CKPT, f"{safe}_scaler_X.pkl")
        sy_path = os.path.join(CKPT, f"{safe}_scaler_y.pkl")

        _, _, _, _, X_test_raw, _, scaler_y, scaler_X = load_ticker_data(ticker)
        X_seq = X_test_raw[0]   # first test sequence, already scaled

        model_base = _load_model(ticker, device or torch.device("cpu")).base
        model_base.eval()
        with torch.no_grad():
            x_t = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0)
            _, attn = model_base(x_t)
        attn_np = attn.squeeze().cpu().numpy()

        plot_attention_vs_shap(
            shap_values, attn_np, ticker,
            out_path=os.path.join(OUTPUT_DIR, f"{safe}_attn_vs_shap.png"),
        )
    except Exception as e:
        print(f"  [WARN]  Skipped attention-vs-SHAP plot: {e}")

    # ── Print top features ──
    print(f"\n  Top-{min(TOP_N_FEATURES, len(mean_abs))} features by |SHAP| for {ticker}:")
    print(f"  {'Feature':<22}  Mean |SHAP|")
    print(f"  {'-'*36}")
    for feat, val in mean_abs.head(TOP_N_FEATURES).items():
        print(f"  {feat:<22}  {val:.6f}")

    return result


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SHAP explainability for stock predictor")
    parser.add_argument("--ticker",    type=str,  default=None,        help="Single ticker (default: all)")
    parser.add_argument("--n_samples", type=int,  default=N_EXPLAIN,   help="Test samples to explain")
    parser.add_argument("--bg",        type=int,  default=BG_SAMPLES,  help="Background samples for DeepExplainer")
    args = parser.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tickers = [args.ticker] if args.ticker else ALL_TICKERS

    print(f"\n  Device  : {device}")
    print(f"  Tickers : {tickers}")
    print(f"  Samples : explain={args.n_samples}, background={args.bg}")

    all_results = {}
    for t in tickers:
        try:
            all_results[t] = explain_ticker(
                t, n_explain=args.n_samples, bg_samples=args.bg, device=device
            )
        except FileNotFoundError as e:
            print(f"\n  [WARN]  Skipping {t}: {e}")

    # ── Cross-ticker feature ranking ──
    if len(all_results) > 1:
        print(f"\n{'='*55}")
        print("  Cross-Ticker Feature Ranking (mean |SHAP| averaged)")
        print(f"{'='*55}")
        combined = pd.DataFrame({t: r["mean_abs"] for t, r in all_results.items()})
        combined["avg"] = combined.mean(axis=1)
        combined = combined.sort_values("avg", ascending=False)

        print(f"\n  {'Feature':<22}", end="")
        for t in all_results:
            print(f"  {t:>12}", end="")
        print(f"  {'AVG':>10}")
        print(f"  {'-'*70}")
        for feat, row in combined.head(TOP_N_FEATURES).iterrows():
            print(f"  {feat:<22}", end="")
            for t in all_results:
                print(f"  {row.get(t, 0):>12.5f}", end="")
            print(f"  {row['avg']:>10.5f}")

        out_path = os.path.join(OUTPUT_DIR, "cross_ticker_shap.csv")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        combined.to_csv(out_path)
        print(f"\n  Saved: {out_path}")

    print(f"\n[OK]  SHAP explainability complete! Outputs → {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
