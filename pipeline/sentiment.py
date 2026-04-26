# pipeline/sentiment.py
# Step 1c — Run FinBERT sentiment scoring on news headlines
# Input:  data/raw/news/all_news.csv
# Output: data/raw/news/all_news_sentiment.csv
#
# FinBERT outputs 3 scores per headline: positive, negative, neutral
# We derive a single compound score: compound = positive - negative

import os
import sys
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FINBERT_MODEL, RAW_NEWS_DIR


# ── FinBERT loader ─────────────────────────────────────────────────────────────

def load_finbert(model_name: str = FINBERT_MODEL):
    """
    Load the FinBERT tokenizer and model from HuggingFace.
    Downloads ~440 MB on first run; cached locally after that.
    """
    print(f"  Loading FinBERT: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model     = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  [OK]  FinBERT loaded on {device.upper()}")
    return tokenizer, model, device


# ── Scoring ────────────────────────────────────────────────────────────────────

def score_batch(headlines: list[str], tokenizer, model, device: str, batch_size: int = 32) -> list[dict]:
    """
    Score a list of headlines in batches.
    Returns a list of dicts with keys: positive, negative, neutral, compound.
    FinBERT label order: positive=0, negative=1, neutral=2
    """
    results = []

    for i in range(0, len(headlines), batch_size):
        batch = headlines[i : i + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits

        probs = F.softmax(logits, dim=-1).cpu().numpy()

        for p in probs:
            # FinBERT label order: positive, negative, neutral
            results.append({
                "sent_positive": round(float(p[0]), 4),
                "sent_negative": round(float(p[1]), 4),
                "sent_neutral":  round(float(p[2]), 4),
                "sent_compound": round(float(p[0]) - float(p[1]), 4),  # ∈ [-1, 1]
            })

        if (i // batch_size) % 5 == 0:
            print(f"    Scored {min(i + batch_size, len(headlines))}/{len(headlines)} headlines...", end="\r")

    print()
    return results


# ── Aggregate to daily ─────────────────────────────────────────────────────────

def aggregate_daily_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Multiple headlines may exist per ticker per day.
    Aggregate by taking the mean of all sentiment scores for that day.
    """
    daily = (
        df.groupby(["Date", "Ticker"])[["sent_positive", "sent_negative", "sent_neutral", "sent_compound"]]
        .mean()
        .reset_index()
    )
    daily["Date"] = pd.to_datetime(daily["Date"])
    return daily


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    input_path  = os.path.join(RAW_NEWS_DIR, "all_news.csv")
    output_path = os.path.join(RAW_NEWS_DIR, "all_news_sentiment.csv")

    print(f"\n{'='*55}")
    print("  FinBERT Sentiment Scoring")
    print(f"{'='*55}\n")

    if not os.path.exists(input_path):
        print(f"❌  Input not found: {input_path}")
        print("    Run fetch_news.py first.")
        return

    df = pd.read_csv(input_path)
    print(f"  Loaded {len(df)} headlines from {input_path}")

    tokenizer, model, device = load_finbert()

    headlines = df["Headline"].fillna("").tolist()
    print(f"\n  Scoring {len(headlines)} headlines...\n")

    scores = score_batch(headlines, tokenizer, model, device)
    scores_df = pd.DataFrame(scores)

    df = pd.concat([df.reset_index(drop=True), scores_df], axis=1)

    # Save full scored headlines
    df.to_csv(output_path.replace("sentiment", "sentiment_raw"), index=False)
    print(f"  Raw scores saved → {output_path.replace('sentiment', 'sentiment_raw')}")

    # Aggregate to daily per ticker
    daily = aggregate_daily_sentiment(df)
    daily.to_csv(output_path, index=False)
    print(f"[OK]  Daily sentiment saved → {output_path}")
    print(f"    Shape: {daily.shape}")
    print(f"\n  Preview:\n{daily.head(6).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
