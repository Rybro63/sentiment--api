"""
Train the sentiment classifier and save it to model/sentiment_model.pkl.

Usage:
    python scripts/train.py

Requirements:
    pip install -r requirements.txt
    pip install datasets  # only needed for training
"""

import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

OUTPUT_PATH = Path(__file__).parent.parent / "model" / "sentiment_model.pkl"


def load_data() -> pd.DataFrame:
    print("[train] Loading IMDB dataset from Hugging Face...")
    try:
        from datasets import load_dataset
        dataset = load_dataset("imdb")
        train_df = pd.DataFrame(dataset["train"])
        print(f"[train] Loaded {len(train_df):,} training examples.")
        return train_df
    except ImportError:
        print("[train] 'datasets' package not found. Install with: pip install datasets")
        sys.exit(1)
    except Exception as e:
        print(f"[train] Failed to load dataset: {e}")
        sys.exit(1)


def train(df: pd.DataFrame) -> Pipeline:
    print("[train] Splitting into train/test sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("[train] Building TF-IDF + Logistic Regression pipeline...")
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=20_000,
            ngram_range=(1, 2),       # unigrams + bigrams
            sublinear_tf=True,        # log-scale TF
            min_df=3,                 # ignore very rare terms
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=5.0,                    # regularisation strength
            solver="lbfgs",
            n_jobs=-1,
        )),
    ])

    print("[train] Training...")
    pipeline.fit(X_train, y_train)

    print("[train] Evaluating on test set...")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy: {acc:.4f} ({acc*100:.2f}%)\n")
    print(classification_report(y_test, y_pred, target_names=["negative", "positive"]))

    return pipeline


def save(pipeline: Pipeline):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, OUTPUT_PATH)
    size_mb = OUTPUT_PATH.stat().st_size / 1_048_576
    print(f"[train] Model saved to {OUTPUT_PATH} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    df = load_data()
    pipeline = train(df)
    save(pipeline)
    print("[train] Done! You can now run the API with: uvicorn app.main:app --reload")
