# config.py — Central configuration for all pipeline scripts

# ── Date range ──────────────────────────────────────────────
START_DATE = "2015-01-01"
END_DATE   = "2024-12-31"

# ── Tickers ──────────────────────────────────────────────────
# NASDAQ stocks
NASDAQ_TICKERS = ["AAPL", "MSFT", "GOOGL"]

# NSE India stocks (yfinance uses .NS suffix)
NSE_TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS"]

ALL_TICKERS = NASDAQ_TICKERS + NSE_TICKERS

# ── NewsAPI ───────────────────────────────────────────────────
# Get a free key at https://newsapi.org/register (500 req/day free)
NEWSAPI_KEY = "YOUR_NEWSAPI_KEY_HERE"

# News search queries mapped to tickers
NEWS_QUERIES = {
    "AAPL":         "Apple stock",
    "MSFT":         "Microsoft stock",
    "GOOGL":        "Google Alphabet stock",
    "RELIANCE.NS":  "Reliance Industries stock",
    "TCS.NS":       "TCS Tata Consultancy stock",
    "INFY.NS":      "Infosys stock",
}

# How many news articles to fetch per ticker per call
NEWS_PAGE_SIZE = 20

# ── FinBERT ────────────────────────────────────────────────────
FINBERT_MODEL = "ProsusAI/finbert"  # HuggingFace model ID

# ── Paths ──────────────────────────────────────────────────────
RAW_PRICE_DIR     = "data/raw/prices"
RAW_NEWS_DIR      = "data/raw/news"
PROCESSED_DIR     = "data/processed"

# ── Technical indicators ───────────────────────────────────────
RSI_WINDOW        = 14
MACD_FAST         = 12
MACD_SLOW         = 26
MACD_SIGNAL       = 9
BOLLINGER_WINDOW  = 20
EMA_WINDOW        = 20
SMA_WINDOW        = 50
