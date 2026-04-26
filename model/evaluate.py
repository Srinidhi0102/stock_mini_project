# model/evaluate.py
# Step 2d — Evaluation metrics for stock prediction
# Metrics: RMSE, MAE, R², Directional Accuracy, MAPE

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute regression + directional accuracy metrics.
    Both arrays should be in original price scale (inverse transformed).
    """
    rmse    = np.sqrt(mean_squared_error(y_true, y_pred))
    mae     = mean_absolute_error(y_true, y_pred)
    r2      = r2_score(y_true, y_pred)

    # MAPE — Mean Absolute Percentage Error
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    # Directional Accuracy — did the model predict up/down correctly?
    actual_dir = np.sign(np.diff(y_true))
    pred_dir   = np.sign(np.diff(y_pred))
    dir_acc    = np.mean(actual_dir == pred_dir) * 100

    return {
        "RMSE":    round(rmse,   4),
        "MAE":     round(mae,    4),
        "R2":      round(r2,     4),
        "MAPE":    round(mape,   4),
        "Dir_Acc": round(dir_acc, 2),
    }


def print_metrics(ticker: str, metrics: dict):
    print(f"\n  ── Test Results: {ticker} ──")
    print(f"     RMSE              : {metrics['RMSE']}")
    print(f"     MAE               : {metrics['MAE']}")
    print(f"     R²                : {metrics['R2']}")
    print(f"     MAPE              : {metrics['MAPE']}%")
    print(f"     Directional Acc.  : {metrics['Dir_Acc']}%")
