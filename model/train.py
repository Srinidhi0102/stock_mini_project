# model/train.py
# Step 2c — Training loop for LSTM + Attention model
# Features:
#   - Early stopping (patience=10)
#   - Learning rate scheduler (ReduceLROnPlateau)
#   - Saves best model checkpoint
#   - Logs train/val loss per epoch
#   - Evaluates on test set with RMSE, MAE, R², Directional Accuracy

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_TICKERS
from model.dataset import load_ticker_data, save_scalers, FEATURE_COLS
from model.lstm_attention import LSTMAttentionModel
from model.evaluate import compute_metrics, print_metrics

# ── Hyperparameters ────────────────────────────────────────────────────────────

HIDDEN_SIZE  = 128
NUM_LAYERS   = 2
DROPOUT      = 0.3
BATCH_SIZE   = 64
LEARNING_RATE = 1e-3
MAX_EPOCHS   = 100
PATIENCE     = 10          # early stopping
CHECKPOINT_DIR = "model/saved"


# ── Training ───────────────────────────────────────────────────────────────────

def train_ticker(ticker: str, device: torch.device):
    print(f"\n{'='*55}")
    print(f"  Training: {ticker}")
    print(f"{'='*55}")

    # Load data
    X_train, y_train, X_val, y_val, X_test, y_test, scaler_y, scaler_X = load_ticker_data(ticker)
    save_scalers(scaler_X, scaler_y, ticker, CHECKPOINT_DIR)

    # DataLoaders
    def to_loader(X, y, shuffle=False):
        ds = TensorDataset(torch.tensor(X), torch.tensor(y))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=True)
    val_loader   = to_loader(X_val,   y_val)

    # Model
    n_features = X_train.shape[2]
    model = LSTMAttentionModel(
        n_features=n_features,
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, 
    )

    # Training loop
    best_val_loss  = float("inf")
    patience_count = 0
    history        = {"train_loss": [], "val_loss": []}
    ckpt_path      = os.path.join(CHECKPOINT_DIR, f"{ticker.replace('.','_')}_best.pt")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"\n  {'Epoch':>6}  {'Train Loss':>12}  {'Val Loss':>10}  {'LR':>10}")
    print(f"  {'-'*46}")

    for epoch in range(1, MAX_EPOCHS + 1):
        # ── Train ──
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds, _ = model(X_batch)
            loss = criterion(preds.squeeze(), y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # ── Validate ──
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds, _ = model(X_batch)
                val_losses.append(criterion(preds.squeeze(), y_batch).item())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        lr_now     = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        scheduler.step(val_loss)

        print(f"  {epoch:>6}  {train_loss:>12.6f}  {val_loss:>10.6f}  {lr_now:>10.2e}")

        # ── Early stopping ──
        if val_loss < best_val_loss:
            best_val_loss  = val_loss
            patience_count = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break

    print(f"\n  Best val loss: {best_val_loss:.6f}  → checkpoint: {ckpt_path}")

    # ── Test evaluation ──
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    X_test_t = torch.tensor(X_test).to(device)
    with torch.no_grad():
        preds_scaled, attn = model(X_test_t)

    preds_scaled = preds_scaled.squeeze().cpu().numpy()
    preds_actual = scaler_y.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    y_actual     = scaler_y.inverse_transform(y_test.reshape(-1, 1)).flatten()

    metrics = compute_metrics(y_actual, preds_actual)
    print_metrics(ticker, metrics)

    return model, history, metrics


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Device: {device}")

    all_metrics = {}
    for ticker in ALL_TICKERS:
        try:
            _, _, metrics = train_ticker(ticker, device)
            all_metrics[ticker] = metrics
        except FileNotFoundError as e:
            print(f"  [WARN]  Skipping {ticker}: {e}")

    # Summary table
    print(f"\n{'='*65}")
    print(f"  {'Ticker':20s}  {'RMSE':>8}  {'MAE':>8}  {'R²':>8}  {'Dir Acc':>8}")
    print(f"  {'-'*55}")
    for ticker, m in all_metrics.items():
        print(f"  {ticker:20s}  {m['RMSE']:>8.4f}  {m['MAE']:>8.4f}  {m['R2']:>8.4f}  {m['Dir_Acc']:>7.2f}%")
    print(f"\n[OK]  Training complete!")


if __name__ == "__main__":
    main()
