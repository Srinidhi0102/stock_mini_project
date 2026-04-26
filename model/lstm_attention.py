# model/lstm_attention.py
# Step 2b — LSTM + Self-Attention model architecture (PyTorch)
#
# Architecture:
#   Input (batch, seq_len, n_features)
#       ↓
#   LSTM (2 layers, hidden_size=128, dropout=0.3)
#       ↓
#   Self-Attention (scores each time step's importance)
#       ↓
#   Context vector (weighted sum of LSTM outputs)
#       ↓
#   Fully Connected → single output (next close price)
#
# The attention weights are saved per prediction → used by SHAP in Step 3

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    Additive (Bahdanau-style) self-attention over LSTM time steps.
    Returns:
      context  — weighted sum of hidden states  (batch, hidden_size)
      weights  — attention weights per time step (batch, seq_len)
    """
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Linear(hidden_size, 1)

    def forward(self, lstm_out: torch.Tensor):
        # lstm_out: (batch, seq_len, hidden_size)
        scores  = self.attention(lstm_out)          # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)          # (batch, seq_len, 1)
        context = (weights * lstm_out).sum(dim=1)   # (batch, hidden_size)
        return context, weights.squeeze(-1)         # weights: (batch, seq_len)


class LSTMAttentionModel(nn.Module):
    """
    LSTM + Self-Attention stock price predictor.

    Args:
        n_features   : number of input features (default 18)
        hidden_size  : LSTM hidden units (default 128)
        num_layers   : LSTM depth (default 2)
        dropout      : dropout rate applied between LSTM layers and FC (default 0.3)
        mc_dropout   : if True, dropout stays active at inference (Monte Carlo Dropout)
    """
    def __init__(
        self,
        n_features:  int   = 18,
        hidden_size: int   = 128,
        num_layers:  int   = 2,
        dropout:     float = 0.3,
        mc_dropout:  bool  = False,
    ):
        super().__init__()
        self.mc_dropout  = mc_dropout
        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.attention  = AttentionLayer(hidden_size)
        self.dropout    = nn.Dropout(dropout)
        self.fc         = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor):
        """
        x: (batch, seq_len, n_features)
        Returns:
            out          : (batch, 1)  — predicted next close (scaled)
            attn_weights : (batch, seq_len) — attention over time steps
        """
        # Enable dropout at inference if MC Dropout mode
        if self.mc_dropout:
            self.lstm.train()
            self.dropout.train()

        lstm_out, _ = self.lstm(x)                  # (batch, seq_len, hidden)
        context, attn_weights = self.attention(lstm_out)
        context = self.dropout(context)
        out     = self.fc(context)                  # (batch, 1)
        return out, attn_weights


# ── Quick sanity check ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    batch, seq_len, n_feat = 8, 30, 18
    dummy = torch.randn(batch, seq_len, n_feat)

    model = LSTMAttentionModel(n_features=n_feat)
    model.eval()

    with torch.no_grad():
        pred, weights = model(dummy)

    print(f"Input shape:   {dummy.shape}")
    print(f"Output shape:  {pred.shape}")       # (8, 1)
    print(f"Weights shape: {weights.shape}")    # (8, 30)
    print(f"Weights sum:   {weights[0].sum():.4f}")  # should be ~1.0
    print("[OK]  Model architecture OK")
