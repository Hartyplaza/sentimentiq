"""Project-wide configuration and paths."""

from pathlib import Path

BASE_DIR           = Path(__file__).resolve().parent.parent
DATA_DIR           = BASE_DIR / "data"
RAW_DATA_DIR       = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR         = BASE_DIR / "models"

# Data
RAW_DATA_FILE      = RAW_DATA_DIR / "training.1600000.processed.noemoticon.csv"
CLEAN_DATA_FILE    = PROCESSED_DATA_DIR / "cleaned_tweets.csv"

# Models
LR_MODEL_FILE      = MODELS_DIR / "lr_model.pkl"
TFIDF_FILE         = MODELS_DIR / "tfidf_vectorizer.pkl"
MODEL_STATS_FILE   = MODELS_DIR / "model_stats.json"

# Training
RANDOM_STATE       = 42
TEST_SIZE          = 0.2
SAMPLE_SIZE        = 200000   # use 200K for speed — full 1.6M takes too long locally
MAX_FEATURES       = 50000    # TF-IDF vocabulary size
NGRAM_RANGE        = (1, 2)   # unigrams and bigrams

# Labels
LABEL_MAP = {0: "Negative", 4: "Positive"}
