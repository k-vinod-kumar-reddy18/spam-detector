"""Train Naive Bayes, Logistic Regression and Linear SVM, then save the best one.

Run from the project root:  python -m src.train_model
"""
import json
import sys

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src import config
from src.preprocessing import DataError, load_dataset, raw_dataset_size


def build_models() -> dict:
    return {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=config.RANDOM_STATE),
        "Linear SVM": LinearSVC(random_state=config.RANDOM_STATE),
    }


def train_and_save(verbose: bool = True) -> dict:
    """Train all models on spam.csv, save the best (by F1) and the metrics."""
    df = load_dataset(config.DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"], df["label_num"],
        test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
        stratify=df["label_num"],
    )

    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                            min_df=2, max_df=0.95, sublinear_tf=True)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    models = build_models()
    results = []
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        y_pred = model.predict(X_test_tfidf)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        results.append({
            "model": name,
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "supports_probability": hasattr(model, "predict_proba"),
        })
        if verbose:
            r = results[-1]
            print(f"{name:20s} acc={r['accuracy']:.4f} prec={r['precision']:.4f} "
                  f"rec={r['recall']:.4f} f1={r['f1']:.4f}")

    best = max(results, key=lambda r: r["f1"])
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": models[best["model"]], "tfidf": tfidf, "name": best["model"]},
                config.MODEL_PATH)

    metrics = {
        "best_model": best["model"],
        "dataset": {
            "raw_rows": raw_dataset_size(config.DATA_PATH),
            "clean_rows": int(len(df)),
            "ham": int((df["label_num"] == 0).sum()),
            "spam": int((df["label_num"] == 1).sum()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "tfidf_features": int(X_train_tfidf.shape[1]),
        },
        "models": results,
    }
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nBest model (by F1): {best['model']}")
        print(f"Saved: {config.MODEL_PATH}\nSaved: {config.METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    try:
        train_and_save()
    except DataError as err:
        print(f"Error: {err}")
        sys.exit(1)
