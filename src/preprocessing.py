"""Dataset loading, validation, cleaning and text preprocessing."""
import re
from pathlib import Path

import pandas as pd


class DataError(Exception):
    """Raised when the dataset cannot be loaded or is invalid."""


def clean_text(text) -> str:
    """Same cleaning steps as the original notebook."""
    if not isinstance(text, str):
        text = "" if text is None or pd.isna(text) else str(text)
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)   # urls
    text = re.sub(r"\S+@\S+", " ", text)          # emails
    text = re.sub(r"\d+", " ", text)              # numbers
    text = re.sub(r"[^a-z\s]", " ", text)         # punctuation / symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text


def read_csv_safely(source) -> pd.DataFrame:
    """Read a CSV path or uploaded file, trying utf-8 first and latin-1 next."""
    last_error = None
    for encoding in ("utf-8", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DataError("The CSV file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise DataError(f"The file is not a valid CSV: {exc}") from exc
    raise DataError(f"Could not decode the file: {last_error}")


def load_dataset(path: Path) -> pd.DataFrame:
    """Load spam.csv and return a cleaned DataFrame.

    Columns: label, message, label_num, clean_message, msg_length, word_count
    """
    path = Path(path)
    if not path.exists():
        raise DataError(f"Dataset not found: {path}")

    raw = read_csv_safely(path)
    if not {"v1", "v2"}.issubset(raw.columns):
        raise DataError("spam.csv must contain the columns 'v1' (label) and 'v2' (message).")

    df = raw[["v1", "v2"]].copy()
    df.columns = ["label", "message"]
    df = df.dropna().drop_duplicates()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])].copy()
    if df.empty:
        raise DataError("No valid 'ham'/'spam' rows were found in the dataset.")

    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    df["clean_message"] = df["message"].apply(clean_text)
    df["msg_length"] = df["message"].str.len()
    df["word_count"] = df["message"].str.split().str.len()
    return df.reset_index(drop=True)


def raw_dataset_size(path: Path) -> int:
    """Number of rows in the original file (before cleaning)."""
    return len(read_csv_safely(path))
