"""
AI Sentiment Analyzer
------------------------
Analyzes the sentiment (Positive / Negative / Neutral) of text using
VADER (Valence Aware Dictionary and sEntiment Reasoner) — a lexicon
and rule-based sentiment analysis tool well-suited to social-media-style
text (reviews, tweets, comments).

Supports:
  - Single text analysis
  - Bulk analysis from a CSV file of texts
  - A simple keyword-frequency word cloud style summary
  - Visualization of sentiment distribution

Author  : Mohammad Anas Manuwar
Intern ID: CITS6880
"""

import csv
import os
from collections import Counter

import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

analyzer = SentimentIntensityAnalyzer()

# A small set of common stopwords to ignore in keyword summaries
STOPWORDS = {
    "the", "is", "a", "an", "and", "to", "of", "in", "it", "this", "that",
    "i", "was", "for", "on", "with", "as", "but", "are", "be", "at", "my",
    "so", "you", "not", "very", "have", "has", "had", "just", "really",
}


def analyze_text(text):
    """
    Analyze a single piece of text and return a dict with:
    - compound score (-1 to 1)
    - individual pos/neu/neg scores
    - overall sentiment label
    """
    scores = analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "text": text,
        "compound": compound,
        "positive": scores["pos"],
        "neutral": scores["neu"],
        "negative": scores["neg"],
        "sentiment": label,
    }


def analyze_bulk(texts):
    """Analyze a list of texts and return a list of result dicts."""
    return [analyze_text(t) for t in texts]


def print_report(result):
    """Pretty-print a single analysis result."""
    print(f"\nText: {result['text']}")
    print(f"  Sentiment : {result['sentiment']}")
    print(f"  Compound  : {result['compound']:.3f}")
    print(f"  Pos/Neu/Neg: {result['positive']:.2f} / {result['neutral']:.2f} / {result['negative']:.2f}")


def top_keywords(texts, n=10):
    """Return the n most common non-stopword keywords across all texts."""
    words = []
    for t in texts:
        for w in t.lower().split():
            w = "".join(ch for ch in w if ch.isalpha())
            if w and w not in STOPWORDS and len(w) > 2:
                words.append(w)
    return Counter(words).most_common(n)


def plot_sentiment_distribution(results, out_path="sentiment_distribution.png"):
    """Plot a bar chart of sentiment label counts."""
    counts = Counter(r["sentiment"] for r in results)
    labels = ["Positive", "Neutral", "Negative"]
    values = [counts.get(l, 0) for l in labels]
    colors = ["#4CAF50", "#9E9E9E", "#F44336"]

    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=colors)
    plt.title("Sentiment Distribution")
    plt.ylabel("Number of Texts")
    for i, v in enumerate(values):
        plt.text(i, v + 0.05, str(v), ha="center")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"\n📊 Sentiment distribution chart saved to {out_path}")


def analyze_csv_file(input_csv, text_column="text", output_csv="sentiment_results.csv"):
    """Read texts from a CSV column, analyze each, and write results out."""
    texts = []
    with open(input_csv, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row[text_column])

    results = analyze_bulk(texts)

    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "sentiment", "compound", "positive", "neutral", "negative"])
        writer.writeheader()
        writer.writerows(results)

    print(f"📁 Results saved to {output_csv}")
    plot_sentiment_distribution(results)
    return results


if __name__ == "__main__":
    # ---- Demo: analyze a small built-in batch of sample reviews ----
    sample_reviews = [
        "I absolutely love this product! It exceeded all my expectations.",
        "This is the worst purchase I have ever made. Totally disappointed.",
        "The delivery was on time and the packaging was okay.",
        "Customer service was rude and unhelpful, very frustrating experience.",
        "Great quality for the price, I would definitely buy again!",
        "It's fine, nothing special but does the job.",
        "Absolutely fantastic! Highly recommend to everyone.",
        "Terrible. It broke after just two days of use.",
    ]

    print("=== AI Sentiment Analyzer - Demo Run ===")
    results = analyze_bulk(sample_reviews)
    for r in results:
        print_report(r)

    plot_sentiment_distribution(results)

    print("\n🔑 Top Keywords Across All Texts:")
    for word, count in top_keywords(sample_reviews):
        print(f"  {word}: {count}")

    # Save demo results to CSV too
    with open("demo_sentiment_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "sentiment", "compound", "positive", "neutral", "negative"])
        writer.writeheader()
        writer.writerows(results)
    print("\n📁 Demo results saved to demo_sentiment_results.csv")
