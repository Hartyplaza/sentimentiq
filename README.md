---
title: SentimentIQ
emoji: 💬
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
python_version: "3.11"
---

# SentimentIQ — Twitter Sentiment Analysis

An end-to-end NLP system for classifying tweet sentiment using TF-IDF vectorisation and classic machine learning models trained on 1.6 million tweets.

**Live Demo:** https://huggingface.co/spaces/Demerchanthart/sentimentiq

---

## Problem Statement

Twitter generates 500 million tweets per day. Manually reading them to understand public sentiment is impossible. SentimentIQ automates this — classifying any tweet as positive or negative in milliseconds using a classic NLP pipeline that is fast, interpretable, and accurate.

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — Sentiment140](https://www.kaggle.com/datasets/kazanova/sentiment140) |
| Total tweets | 1,600,000 |
| Working sample | 199,019 |
| Class balance | 800K positive / 800K negative (perfectly balanced) |
| Labels | 0 = Negative, 4 = Positive |

---

## Results

### Model Comparison

| Model | Accuracy | F1 | Precision | Recall | ROC-AUC |
|---|---|---|---|---|---|
| **Linear SVM** | **0.7766** | **0.7809** | 0.7660 | **0.7963** | **0.8592** |
| Logistic Regression | 0.7754 | 0.7790 | **0.7666** | 0.7917 | 0.8588 |
| Complement Naive Bayes | 0.7522 | 0.7508 | 0.7546 | 0.7470 | 0.8307 |

> Linear SVM is the best model overall — highest accuracy, F1, recall, and ROC-AUC.
> Logistic Regression is a close second and preferred when interpretability matters (coefficients show which words drive predictions).

### TF-IDF Vectoriser

| Property | Value |
|---|---|
| Vocabulary size | 50,000 features |
| N-gram range | (1, 2) — unigrams and bigrams |
| Min document frequency | 3 |
| Max document frequency | 95% |
| Sublinear TF | True (log normalisation) |
| Train set | 159,215 tweets |
| Test set | 39,804 tweets |

---

## NLP Pipeline

### 1. Text Cleaning
Each tweet goes through a 7-step cleaning pipeline:
- Lowercase all text
- Remove URLs (`http://`, `www.`)
- Remove @mentions
- Remove `#` symbol but keep the hashtag word
- Remove non-alphabetic characters
- Remove stopwords
- Remove words shorter than 2 characters

### 2. Example

| Step | Text |
|---|---|
| Original | `@user I LOVE this!! Check it out: http://example.com #amazing` |
| Cleaned | `love check amazing` |

### 3. TF-IDF Vectorisation
Converts cleaned text to a 50,000-dimensional sparse vector. TF-IDF assigns higher scores to words that are frequent in a tweet but rare across all tweets — making them more discriminative.

### 4. Why Bigrams?
Bigrams capture negation patterns that unigrams miss entirely:
- `not good` → negative signal
- `so happy` → positive signal
- `no fun` → negative signal
- `very bad` → negative signal

---

## Project Structure

```
sentimentiq/
├── .streamlit/
│   └── config.toml
├── data/
│   ├── raw/                   # training.1600000.processed.noemoticon.csv
│   └── processed/             # cleaned_tweets.csv, X_train.npz, X_test.npz
├── notebooks/
│   ├── 01_eda.ipynb           # Class distribution, tweet length, word clouds
│   ├── 02_preprocessing.ipynb # Cleaning, stemming, TF-IDF vectorisation
│   ├── 03_modeling.ipynb      # LR, Naive Bayes, SVM, model comparison
│   └── 04_analysis.ipynb      # Error analysis, bigrams, custom predictions
├── src/
│   ├── config.py              # Paths, TF-IDF settings, label mapping
│   └── predict.py             # Prediction function for the dashboard
├── app/
│   └── streamlit_app.py       # 5-page Streamlit dashboard
├── models/
│   ├── best_model.pkl         # Linear SVM
│   ├── lr_model.pkl           # Logistic Regression (for coefficients)
│   ├── tfidf_vectorizer.pkl   # Fitted TF-IDF vectoriser
│   ├── model_stats.json       # Metrics and top predictive words
│   └── feature_names.json     # TF-IDF vocabulary metadata
├── Dockerfile                 # Hugging Face Spaces deployment
├── requirements.txt
└── README.md
```

---

## Notebooks

### 01 — EDA
- Class distribution — perfectly balanced 800K/800K (no imbalance handling needed)
- Tweet length analysis by sentiment
- Twitter-specific pattern frequency: URLs, @mentions, #hashtags
- Word frequency bar charts per sentiment
- Word clouds (green for positive, red for negative)
- Vocabulary overlap analysis between sentiments

### 02 — Preprocessing
- Step-by-step text cleaning with before/after examples
- Cleaning validation — measures percentage of content removed per tweet
- Stemming with PorterStemmer — vocabulary size reduction
- TF-IDF vectorisation with sparsity analysis
- TF-IDF feature analysis — most discriminative words per class
- Train/test split with stratification

### 03 — Modeling
- Logistic Regression (L2, lbfgs solver)
- Complement Naive Bayes (alpha=0.1)
- Linear SVM (C=0.1)
- ROC curves for all three models on the same axes
- Confusion matrix comparison
- Most predictive words via LR coefficients

### 04 — Analysis
- Error analysis — false positives and false negatives with tweet examples
- Confidence distribution — correct vs error predictions
- High confidence error analysis (most concerning misclassifications)
- Bigram analysis — top predictive two-word phrases
- Custom tweet predictions on 8 hand-crafted examples
- Prediction function saved to `src/predict.py` for dashboard use

---

## Dashboard Pages

| Page | Description |
|---|---|
| Overview | Model metrics, NLP pipeline steps, top predictive words |
| Analyse Tweet | Single tweet input with sentiment result, confidence gauge, cleaned text |
| Batch Analysis | Multiple tweets at once, pie chart summary, colour-coded results table |
| Word Insights | LR coefficient bar charts, positive and negative bigram tags |
| Model Performance | Full metrics table, radar chart, explanation of why classic ML works |

---

## Key Insights

**Classic ML is competitive** — Linear SVM achieves 77.7% accuracy on 40,000 test tweets with no deep learning, no GPU, and no transformer models.

**Bigrams matter** — Phrases like "not good" and "so happy" carry more signal than individual words. Including (1,2) n-grams was a meaningful design choice.

**Sarcasm is the main failure mode** — High confidence errors often involve irony. "Oh great, another Monday" contains positive words but negative meaning. This is a known limitation of bag-of-words models.

**Perfectly balanced dataset** — Unlike FraudShield (577:1 imbalance), Sentiment140 is perfectly balanced. Accuracy is a valid metric here and no resampling is needed.

---

## What Makes This Different From Previous Projects

| Aspect | FraudShield / ChurnGuard | This Project |
|---|---|---|
| Data type | Tabular (numbers) | **Text** |
| Feature engineering | Domain features | **TF-IDF + n-grams** |
| Class balance | Severe imbalance | **Perfectly balanced** |
| Primary metric | PR-AUC | **Accuracy + F1** |
| Interpretability | SHAP values | **LR coefficients** |
| New algorithms | XGBoost | **SVM, Naive Bayes** |

---

## Quickstart

```bash
git clone https://github.com/Hartyplaza/sentimentiq.git
cd sentimentiq
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"

# Download dataset from Kaggle and place in data/raw/
# Then run notebooks in order
jupyter notebook notebooks/01_eda.ipynb
```

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.11 |
| NLP | NLTK, scikit-learn TF-IDF |
| ML | scikit-learn (LinearSVC, LogisticRegression, ComplementNB) |
| Visualisation | matplotlib, seaborn, Plotly, WordCloud |
| Dashboard | Streamlit |
| Deployment | Hugging Face Spaces (Docker) |

---

## Author

**Ofigwe Hart** — Data Scientist / ML Engineer

- LinkedIn: [linkedin.com/in/hart-ofigwe](https://www.linkedin.com/in/hart-ofigwe)
- GitHub: [github.com/Hartyplaza](https://github.com/Hartyplaza)
- Live Demo: [huggingface.co/spaces/Demerchanthart/sentimentiq](https://huggingface.co/spaces/Demerchanthart/sentimentiq)
