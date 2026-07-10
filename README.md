# AI Sentiment Analyzer

| Field | Detail |
|---|---|
| **Intern ID** | CITS6880 |
| **Full Name** | Mohammad Anas Manuwar |
| **No. of Weeks** | 4 |
| **Project Name** | AI Sentiment Analyzer |
| **Project Scope** | An NLP tool that classifies text (reviews, comments, feedback) as Positive, Negative, or Neutral using the VADER sentiment lexicon. Supports single-text and bulk CSV analysis, keyword-frequency extraction, and visualization of sentiment distribution — demonstrating core NLP and AI text-analysis skills. |

## 📌 Features
- Classifies any text as **Positive / Negative / Neutral** with a confidence (compound) score
- Bulk analysis directly from a CSV file of texts
- Extracts top keywords across a batch of texts (basic stopword filtering)
- Generates a bar chart of sentiment distribution
- Exports all results to CSV for further analysis

## 🛠️ Tech Stack
- Python 3
- `vaderSentiment` — lexicon & rule-based sentiment engine
- `matplotlib` — visualization
- `csv`, `collections` — standard library utilities

## 📂 Project Structure
```
03-sentiment-analyzer/
├── sentiment_analyzer.py         # Core analyzer: analyze_text, analyze_bulk, analyze_csv_file
├── sentiment_distribution.png    # Chart from demo run
├── demo_sentiment_results.csv    # Demo output (8 sample reviews analyzed)
├── sample_output.txt             # Captured console output
├── requirements.txt
└── README.md
```

## ▶️ How to Run

Run the built-in demo (8 sample reviews):
```bash
pip install -r requirements.txt
python3 sentiment_analyzer.py
```

Analyze your own CSV file (must have a `text` column):
```python
from sentiment_analyzer import analyze_csv_file
analyze_csv_file("your_reviews.csv")
```

Analyze a single string in your own script:
```python
from sentiment_analyzer import analyze_text
result = analyze_text("This service was amazing!")
print(result["sentiment"], result["compound"])
```

## 🧪 Sample Output
```
Text: I absolutely love this product! It exceeded all my expectations.
  Sentiment : Positive
  Compound  : 0.699

Text: This is the worst purchase I have ever made. Totally disappointed.
  Sentiment : Negative
  Compound  : -0.817
```
Full run (8 sample reviews → 5 Positive, 3 Negative) is in `sample_output.txt`,
and the corresponding chart is in `sentiment_distribution.png`.

## 🚀 Possible Extensions
- Swap in a transformer-based model (e.g. HuggingFace `distilbert-base-uncased-finetuned-sst-2`) for higher accuracy
- Add aspect-based sentiment analysis (sentiment per topic/feature)
- Build a small Streamlit UI for live text input
