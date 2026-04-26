# model/predict.py
# Step 2e — Inference with Monte Carlo Dropout (uncertainty quantification)
#
# Instead of a single prediction, we run the model N times with dropout active.
# This gives a distribution of predictions → we report mean ± 95% confidence interval.
#
# Usage:
#   from model.predict import MCPredictor
#   predictor = MCPredictor(ticker="AAPL")
#   result = predictor.predict(X_sequence)
#   print(result)  # {'mean': 182.3, 'lower_95': 178.1, 'upper_95': 186.5, 'std': 2.1}

import os
import sys
import pickle
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.lstm_attention import LSTMAttentionModel
from model.dataset import FEATURE_COLS

CHECKPOINT_DIR = "model/saved"
MC_SAMPLES     = 100     # number of forward passes for MC Dropout
N_FEATURES     = len(FEATURE_COLS)


class MCPredictor:
    """
    Loads a trained LSTM+Attention checkpoint and runs Monte Carlo Dropout
    inference to produce prediction intervals.
    """

    def __init__(self, ticker: str, device: str = None):
        self.ticker = ticker
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._load_model()
        self._load_scalers()

    def _load_model(self):
        ckpt = os.path.join(CHECKPOINT_DIR, f"{self.ticker.replace('.','_')}_best.pt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"No checkpoint found: {ckpt}\nRun model/train.py first.")

        self.model = LSTMAttentionModel(
            n_features=N_FEATURES,
            mc_dropout=True,    # keeps dropout ON during inference
        ).to(self.device)
        self.model.load_state_dict(torch.load(ckpt, map_location=self.device))
        print(f"  Loaded checkpoint: {ckpt}")

    def _load_scalers(self):
        sx_path = os.path.join(CHECKPOINT_DIR, f"{self.ticker.replace('.','_')}_scaler_X.pkl")
        sy_path = os.path.join(CHECKPOINT_DIR, f"{self.ticker.replace('.','_')}_scaler_y.pkl")
        with open(sx_path, "rb") as f:
            self.scaler_X = pickle.load(f)
        with open(sy_path, "rb") as f:
            self.scaler_y = pickle.load(f)

    def predict(self, X_raw: np.ndarray, n_samples: int = MC_SAMPLES) -> dict:
        """
        Args:
            X_raw     : numpy array of shape (seq_len, n_features) — raw (unscaled) feature values
            n_samples : number of MC Dropout forward passes

        Returns:
            dict with keys: mean, std, lower_95, upper_95, attention_weights
        """
        # Scale input
        seq_len = X_raw.shape[0]
        X_scaled = self.scaler_X.transform(X_raw)                  # (seq_len, n_features)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        X_tensor = X_tensor.unsqueeze(0).to(self.device)            # (1, seq_len, n_features)

        # MC Dropout forward passes
        preds_scaled = []
        attn_weights_all = []

        self.model.train()   # keeps dropout active
        with torch.no_grad():
            for _ in range(n_samples):
                out, attn = self.model(X_tensor)
                preds_scaled.append(out.squeeze().cpu().item())
                attn_weights_all.append(attn.squeeze().cpu().numpy())

        preds_scaled = np.array(preds_scaled)

        # Inverse transform to actual price scale
        preds_actual = self.scaler_y.inverse_transform(
            preds_scaled.reshape(-1, 1)
        ).flatten()

        mean_attn = np.mean(attn_weights_all, axis=0)

        return {
            "mean":            round(float(np.mean(preds_actual)),              4),
            "std":             round(float(np.std(preds_actual)),               4),
            "lower_95":        round(float(np.percentile(preds_actual,  2.5)),  4),
            "upper_95":        round(float(np.percentile(preds_actual, 97.5)),  4),
            "attention_weights": mean_attn.tolist(),   # length = seq_len
        }


# ── Quick test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import pandas as pd
    from config import PROCESSED_DIR

    ticker = "AAPL"
    df = pd.read_csv(os.path.join(PROCESSED_DIR, "AAPL_dataset.csv"))
    X_raw = df[FEATURE_COLS].values[-30:]   # last 30 days as test sequence

    predictor = MCPredictor(ticker)
    result    = predictor.predict(X_raw)

    print(f"\n  Prediction for {ticker} (next close):")
    print(f"    Mean     : ${result['mean']:.2f}")
    print(f"    Std      : ${result['std']:.2f}")
    print(f"    95% CI   : [${result['lower_95']:.2f}, ${result['upper_95']:.2f}]")
    print(f"    Top-3 attention time steps: {sorted(range(30), key=lambda i: result['attention_weights'][i], reverse=True)[:3]}")
