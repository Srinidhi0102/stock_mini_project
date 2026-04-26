# Explainable Stock Market Predictor

## Project Structure
```
stock_predictor/
│
├── data/                   # Raw and processed data
│   ├── raw/                # Downloaded OHLCV CSVs
│   └── processed/          # Merged price + sentiment CSVs
│
├── pipeline/
│   ├── fetch_prices.py     # Step 1a: Download stock data via yfinance
│   ├── fetch_news.py       # Step 1b: Fetch news headlines via NewsAPI
│   ├── sentiment.py        # Step 1c: FinBERT sentiment scoring
│   └── build_dataset.py    # Step 1d: Merge price + sentiment → final CSV
│
├── model/                  # (Step 2) LSTM + Attention model
├── explainability/         # (Step 3) SHAP + MC Dropout
├── dashboard/              # (Step 4) Streamlit app
│
├── requirements.txt        # All dependencies
└── config.py               # Central config (tickers, dates, API keys)
```

## Setup
```bash
pip install -r requirements.txt
```

## Run Pipeline (Step 1)
```bash
python pipeline/fetch_prices.py
python pipeline/fetch_news.py
python pipeline/sentiment.py
python pipeline/build_dataset.py
```

## Stocks Tracked
- NASDAQ: AAPL, MSFT, GOOGL
- NSE India: RELIANCE.NS, TCS.NS, INFY.NS
