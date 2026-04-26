# model/dataset.py
# Step 2a — Prepare sequences for LSTM training
# - Loads processed CSVs
# - Scales features with MinMaxScaler
# - Creates sliding window sequences (X, y)
# - Splits into train / val / test sets

import os
import sys
import numpy as np
import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROCESSED_DIR

# ── Config ─────────────────────────────────────────────────────────────────────

SEQUENCE_LENGTH = 30        # Look-back window: 30 trading days (~6 weeks)
TRAIN_RATIO     = 0.70
VAL_RATIO       = 0.15
# TEST_RATIO    = 0.15 (remainder)

# Features fed into the LSTM
FEATURE_COLS = [
    "Open", "High", "Low", "Close", "Volume",
    "RSI", "MACD", "MACD_Signal", "MACD_Hist",
    "BB_Upper", "BB_Lower", "BB_Width",
    "EMA_20", "SMA_50",
    "sent_positive", "sent_negative", "sent_neutral", "sent_compound",
]
TARGET_COL = "Next_Close"


# ── Sequence builder ───────────────────────────────────────────────────────────

def make_sequences(features: np.ndarray, targets: np.ndarray, seq_len: int):
    """
    Slide a window of length seq_len over the data.
    X shape: (n_samples, seq_len, n_features)
    y shape: (n_samples,)
    """
    X, y = [], []
    for i in range(len(features) - seq_len):
        X.append(features[i : i + seq_len])
        y.append(targets[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ── Main loader ────────────────────────────────────────────────────────────────

def load_ticker_data(ticker: str, seq_len: int = SEQUENCE_LENGTH):
    """
    Load, scale, and split data for a single ticker.
    Returns: (X_train, y_train, X_val, y_val, X_test, y_test, scaler_y)
    """
    fname = f"{ticker.replace('.', '_')}_dataset.csv"
    path  = os.path.join(PROCESSED_DIR, fname)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed data not found: {path}\nRun build_dataset.py first.")

    df = pd.read_csv(path, parse_dates=["Date"])
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Ensure all feature cols exist
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    features_raw = df[FEATURE_COLS].values.astype(np.float32)
    targets_raw  = df[TARGET_COL].values.astype(np.float32).reshape(-1, 1)

    # Scale features
    scaler_X = MinMaxScaler()
    features_scaled = scaler_X.fit_transform(features_raw)

    # Scale target separately (needed for inverse transform at inference)
    scaler_y = MinMaxScaler()
    targets_scaled = scaler_y.fit_transform(targets_raw).flatten()

    # Build sequences
    X, y = make_sequences(features_scaled, targets_scaled, seq_len)

    # Chronological split (no shuffling — time series!)
    n = len(X)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    X_train, y_train = X[:n_train],            y[:n_train]
    X_val,   y_val   = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test,  y_test  = X[n_train+n_val:],       y[n_train+n_val:]

    print(f"  [{ticker}] Sequences → train:{X_train.shape} | val:{X_val.shape} | test:{X_test.shape}")

    return X_train, y_train, X_val, y_val, X_test, y_test, scaler_y, scaler_X


def save_scalers(scaler_X, scaler_y, ticker: str, out_dir: str = "model/saved"):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{ticker.replace('.','_')}_scaler_X.pkl"), "wb") as f:
        pickle.dump(scaler_X, f)
    with open(os.path.join(out_dir, f"{ticker.replace('.','_')}_scaler_y.pkl"), "wb") as f:
        pickle.dump(scaler_y, f)


if __name__ == "__main__":
    from config import ALL_TICKERS
    for t in ALL_TICKERS:
        try:
            load_ticker_data(t)
        except FileNotFoundError as e:
            print(f"  [WARN]  {e}")
