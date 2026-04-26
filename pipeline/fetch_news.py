# pipeline/fetch_news.py
# Step 1b — Fetch financial news headlines using NewsAPI
# Saves one CSV per ticker into data/raw/news/
#
# [WARN]  Free NewsAPI tier only returns articles from the last 30 days.
#     For historical data (2015–2024), you need a paid plan OR use the
#     fallback mode below which generates synthetic sentiment-neutral
#     placeholders so the pipeline can still run end-to-end for testing.
#
# Get your free key at: https://newsapi.org/register

import os
import sys
import time
import requests
import pandas as pd
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    NEWSAPI_KEY, NEWS_QUERIES, NEWS_PAGE_SIZE,
    RAW_NEWS_DIR, START_DATE, END_DATE, ALL_TICKERS
)


# ── Helpers ────────────────────────────────────────────────────────────────────

def fetch_headlines_newsapi(query: str, from_date: str, to_date: str) -> list[dict]:
    """
    Call NewsAPI /everything endpoint for a query + date range.
    Returns a list of {date, headline} dicts.
    """
    url = "https://newsapi.org/v2/everything"
    params = {
        "q":        query,
        "from":     from_date,
        "to":       to_date,
        "language": "en",
        "sortBy":   "publishedAt",
        "pageSize": NEWS_PAGE_SIZE,
        "apiKey":   NEWSAPI_KEY,
    }
    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        results = []
        for art in articles:
            pub = art.get("publishedAt", "")[:10]   # "YYYY-MM-DD"
            title = art.get("title", "").strip()
            if title and pub:
                results.append({"Date": pub, "Headline": title})
        return results
    except Exception as e:
        print(f"    [WARN]  NewsAPI error: {e}")
        return []


def generate_placeholder_news(ticker: str, start: str, end: str) -> pd.DataFrame:
    """
    Fallback: generate neutral placeholder rows so the pipeline
    can run without a paid NewsAPI key.
    Each trading day gets one neutral headline.
    """
    dates = pd.bdate_range(start=start, end=end)   # business days only
    df = pd.DataFrame({
        "Date":     dates.strftime("%Y-%m-%d"),
        "Headline": f"[PLACEHOLDER] {ticker} market update",
        "Ticker":   ticker,
    })
    return df


# ── Main ───────────────────────────────────────────────────────────────────────

def fetch_news_for_ticker(ticker: str) -> pd.DataFrame:
    query = NEWS_QUERIES.get(ticker, ticker)
    print(f"  [{ticker}] Querying NewsAPI for: '{query}'")

    if NEWSAPI_KEY == "YOUR_NEWSAPI_KEY_HERE":
        print("    ℹ️  No API key set — using placeholder data for development.")
        return generate_placeholder_news(ticker, START_DATE, END_DATE)

    # Free tier: fetch last 30 days only (NewsAPI limitation)
    to_date   = datetime.today().strftime("%Y-%m-%d")
    from_date = (datetime.today() - timedelta(days=29)).strftime("%Y-%m-%d")

    rows = fetch_headlines_newsapi(query, from_date, to_date)

    if not rows:
        print("    [WARN]  No articles returned — falling back to placeholders.")
        return generate_placeholder_news(ticker, START_DATE, END_DATE)

    df = pd.DataFrame(rows)
    df["Ticker"] = ticker
    print(f"    [OK]  {len(df)} headlines fetched")
    time.sleep(0.5)   # be polite to the API
    return df


def main():
    os.makedirs(RAW_NEWS_DIR, exist_ok=True)
    print(f"\n{'='*55}")
    print("  Fetching news headlines")
    print(f"{'='*55}\n")

    all_frames = []

    for ticker in ALL_TICKERS:
        df = fetch_news_for_ticker(ticker)
        if df.empty:
            continue

        out_path = os.path.join(RAW_NEWS_DIR, f"{ticker.replace('.', '_')}_news.csv")
        df.to_csv(out_path, index=False)
        print(f"    Saved → {out_path}\n")
        all_frames.append(df)

    if all_frames:
        combined = pd.concat(all_frames, ignore_index=True)
        combined_path = os.path.join(RAW_NEWS_DIR, "all_news.csv")
        combined.to_csv(combined_path, index=False)
        print(f"[OK]  Combined news saved → {combined_path}")
        print(f"    Total headlines: {len(combined)}")


if __name__ == "__main__":
    main()
