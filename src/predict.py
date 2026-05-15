
import re
import joblib
import numpy as np
from pathlib import Path
from nltk.corpus import stopwords
import nltk

nltk.download("stopwords", quiet=True)
STOP_WORDS = set(stopwords.words("english"))

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def clean_tweet(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#(\w+)", r"\1", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in STOP_WORDS and len(w) > 1]
    return " ".join(words)


def load_model():
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    tfidf = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
    return model, tfidf


def predict(tweets, model=None, tfidf=None, has_proba=True):
    if model is None or tfidf is None:
        model, tfidf = load_model()
    if isinstance(tweets, str):
        tweets = [tweets]
    cleaned = [clean_tweet(t) for t in tweets]
    X = tfidf.transform(cleaned)
    preds = model.predict(X)
    if has_proba:
        probs = model.predict_proba(X)[:, 1]
    else:
        scores = model.decision_function(X)
        probs = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    results = []
    for tweet, pred, prob in zip(tweets, preds, probs):
        results.append({
            "tweet":      tweet,
            "sentiment":  "Positive" if pred == 1 else "Negative",
            "confidence": round(float(prob if pred == 1 else 1 - prob), 4),
            "prob_pos":   round(float(prob), 4),
        })
    return results
