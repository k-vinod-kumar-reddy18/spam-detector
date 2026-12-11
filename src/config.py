"""Central configuration: paths, labels and colours."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "spam.csv"
SAMPLE_BATCH_PATH = BASE_DIR / "data" / "sample_batch.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_spam_classifier.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

LABELS = {0: "Ham", 1: "Spam"}
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAX_MESSAGE_CHARS = 5000

# Colour palette used everywhere (UI + charts)
COLOR_HAM = "#0d9488"
COLOR_SPAM = "#e11d48"
COLOR_PRIMARY = "#4f46e5"
COLOR_MUTED = "#64748b"
MODEL_COLORS = {"Naive Bayes": "#4f46e5", "Logistic Regression": "#0ea5e9", "Linear SVM": "#f59e0b"}
