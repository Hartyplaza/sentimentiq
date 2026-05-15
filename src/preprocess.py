"""
Text preprocessing pipeline for Twitter sentiment analysis.
"""

import re
import string
import pandas as pd
import numpy as np
from loguru import logger

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
for pkg in ['stopwords', 'punkt']:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

STOP_WORDS = set(stopwords.words('english'))
STEMMER    = PorterStemmer()


def clean_tweet(text: str) -> str:
    """
    Clean a single tweet:
    - Remove URLs
    - Remove mentions (@user)
    - Remove hashtag symbol (keep the word)
    - Remove punctuation and numbers
    - Lowercase
    - Remove extra whitespace
    """
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)       # URLs
    text = re.sub(r'@\w+', '', text)                   # mentions
    text = re.sub(r'#', '', text)                      # hashtag symbol
    text = re.sub(r'[^a-z\s]', '', text)              # non-alpha
    text = re.sub(r'\s+', ' ', text).strip()           # extra spaces
    return text


def remove_stopwords(text: str) -> str:
    return ' '.join([w for w in text.split() if w not in STOP_WORDS])


def stem_text(text: str) -> str:
    return ' '.join([STEMMER.stem(w) for w in text.split()])


def preprocess_tweet(text: str, stem: bool = True) -> str:
    """Full preprocessing pipeline for a single tweet."""
    text = clean_tweet(text)
    text = remove_stopwords(text)
    if stem:
        text = stem_text(text)
    return text


def preprocess_dataframe(df: pd.DataFrame,
                          text_col: str = 'text',
                          stem: bool = True) -> pd.DataFrame:
    """Apply preprocessing to a dataframe of tweets."""
    logger.info(f"Preprocessing {len(df):,} tweets...")
    df = df.copy()
    df['clean_text'] = df[text_col].apply(lambda x: preprocess_tweet(x, stem=stem))
    df['text_length']    = df[text_col].apply(len)
    df['word_count']     = df[text_col].apply(lambda x: len(str(x).split()))
    df['clean_length']   = df['clean_text'].apply(len)
    df['clean_words']    = df['clean_text'].apply(lambda x: len(str(x).split()))
    logger.info("Preprocessing complete")
    return df
