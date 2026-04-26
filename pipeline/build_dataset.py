# pipeline/build_dataset.py
# Step 1d — Merge OHLCV + technical indicators + FinBERT sentiment
# Input:  data/raw/prices/all_prices.csv
#         data/raw/news/all_news_sentiment.csv
# Output: data/processed/<TICKER>_dataset.csv  (one per ticker)
#         data/processed/all_dataset.csv        (combined)
#
# Merge strategy:
#   - Left join price data with daily sentiment on (Date, Ticker)
#   - Missing sentiment days filled with 0 (neutral)
#   - Final columns scaled in Step 2 (model training)

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RAW_PRICE_DIR, RAW_NEWS_DIR, PROCESSED_DIR, ALL_TICKERS


SENTIMENT_FILL_VALUE = 0.0   # neutral sentiment for days with no news


def load_prices() -> pd.DataFrame:
    path = os.path.join(RAW_PRICE_DIR, "all_prices.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Price data not found: {path}\nRun fetch_prices.py first.")
    df = pd.read_csv(path, parse_dates=["Date"])
    df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
    print(f"  Prices loaded:    {df.shape}  ({df['Ticker'].nunique()} tickers)")
    return df


def load_sentiment() -> pd.DataFrame:
    path = os.path.join(RAW_NEWS_DIR, "all_news_sentiment.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Sentiment data not found: {path}\nRun sentiment.py first.")
    df = pd.read_csv(path, parse_dates=["Date"])
    df["Date"] = pd.to_datetime(df["Date"])
    print(f"  Sentiment loaded: {df.shape}")
    return df


def merge_and_clean(prices: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    """
    Left-join prices with sentiment on Date + Ticker.
    Fill missing sentiment with neutral (0.0).
    Add a 'Next_Close' target column (next trading day close).
    """
    # Normalise Date to date-only (remove time component)
    prices["Date"]    = prices["Date"].dt.normalize()
    sentiment["Date"] = sentiment["Date"].dt.normalize()

    merged = prices.merge(sentiment, on=["Date", "Ticker"], how="left")

    # Fill sentiment NaNs with neutral
    sent_cols = ["sent_positive", "sent_negative", "sent_neutral", "sent_compound"]
    for col in sent_cols:
        if col in merged.columns:
            merged[col].fillna(SENTIMENT_FILL_VALUE, inplace=True)
        else:
            merged[col] = SENTIMENT_FILL_VALUE

    # Sort by ticker + date before creating target
    merged.sort_values(["Ticker", "Date"], inplace=True)
    merged.reset_index(drop=True, inplace=True)

    # Target: next day's closing price (per ticker)
    merged["Next_Close"] = merged.groupby("Ticker")["Close"].shift(-1)

    # Drop the last row per ticker (no future close available)
    merged.dropna(subset=["Next_Close"], inplace=True)

    return merged


def save_datasets(df: pd.DataFrame):
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # Save combined
    combined_path = os.path.join(PROCESSED_DIR, "all_dataset.csv")
    df.to_csv(combined_path, index=False)
    print(f"\n  Combined dataset → {combined_path}  ({df.shape})")

    # Save per ticker
    for ticker in df["Ticker"].unique():
        sub = df[df["Ticker"] == ticker].copy()
        fname = f"{ticker.replace('.', '_')}_dataset.csv"
        fpath = os.path.join(PROCESSED_DIR, fname)
        sub.to_csv(fpath, index=False)
        print(f"  {ticker:20s} → {fpath}  ({sub.shape})")


def print_summary(df: pd.DataFrame):
    print(f"\n{'='*55}")
    print("  Final Dataset Summary")
    print(f"{'='*55}")
    print(f"  Rows:    {len(df):,}")
    print(f"  Columns: {df.shape[1]}")
    print(f"  Tickers: {sorted(df['Ticker'].unique())}")
    print(f"  Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(f"\n  Columns:\n  {list(df.columns)}\n")
    print(f"  Sample row:\n{df.iloc[0].to_string()}\n")


def main():
    print(f"\n{'='*55}")
    print("  Building Final Dataset")
    print(f"{'='*55}\n")

    prices    = load_prices()
    sentiment = load_sentiment()

    merged = merge_and_clean(prices, sentiment)
    save_datasets(merged)
    print_summary(merged)

    print("[OK]  Pipeline complete! Data ready for model training (Step 2).")


if __name__ == "__main__":
    main()
