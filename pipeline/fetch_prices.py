# pipeline/fetch_prices.py
# Step 1a — Download OHLCV stock data using yfinance
# Saves one CSV per ticker into data/raw/prices/

import os
import yfinance as yf
import pandas as pd
import sys

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_TICKERS, START_DATE, END_DATE, RAW_PRICE_DIR


def fetch_price_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Download OHLCV data for a single ticker from Yahoo Finance.
    Returns a cleaned DataFrame with a DatetimeIndex.
    """
    print(f"  Downloading {ticker} ...", end=" ")
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)

    if df.empty:
        print("[WARN]  No data returned.")
        return pd.DataFrame()

    # Flatten multi-level columns if present (yfinance ≥ 0.2.x)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df["Ticker"] = ticker
    print(f"[OK]  {len(df)} rows  ({df.index.min().date()} → {df.index.max().date()})")
    return df


def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute RSI, MACD, Bollinger Bands, EMA-20, SMA-50 using the `ta` library.
    """
    import ta

    close = df["Close"]

    # RSI
    df["RSI"] = ta.momentum.RSIIndicator(close, window=14).rsi()

    # MACD
    macd = ta.trend.MACD(close, window_fast=12, window_slow=26, window_sign=9)
    df["MACD"]        = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"]   = macd.macd_diff()

    # Bollinger Bands
    bb = ta.volatility.BollingerBands(close, window=20)
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Lower"] = bb.bollinger_lband()
    df["BB_Width"] = bb.bollinger_wband()

    # Moving Averages
    df["EMA_20"] = ta.trend.EMAIndicator(close, window=20).ema_indicator()
    df["SMA_50"] = ta.trend.SMAIndicator(close, window=50).sma_indicator()

    return df


def main():
    os.makedirs(RAW_PRICE_DIR, exist_ok=True)
    print(f"\n{'='*55}")
    print(f"  Fetching price data: {START_DATE} → {END_DATE}")
    print(f"  Tickers: {ALL_TICKERS}")
    print(f"{'='*55}\n")

    all_frames = []

    for ticker in ALL_TICKERS:
        df = fetch_price_data(ticker, START_DATE, END_DATE)
        if df.empty:
            continue

        df = add_technical_indicators(df)

        # Drop rows where indicators are NaN (warm-up period)
        df.dropna(inplace=True)

        # Save individual ticker CSV
        out_path = os.path.join(RAW_PRICE_DIR, f"{ticker.replace('.', '_')}_prices.csv")
        df.to_csv(out_path)
        print(f"    Saved → {out_path}  ({len(df)} rows after indicator warm-up)\n")

        all_frames.append(df)

    # Also save a combined CSV for convenience
    if all_frames:
        combined = pd.concat(all_frames)
        combined_path = os.path.join(RAW_PRICE_DIR, "all_prices.csv")
        combined.to_csv(combined_path)
        print(f"\n[OK]  Combined dataset saved → {combined_path}")
        print(f"    Total rows: {len(combined)}")


if __name__ == "__main__":
    main()
