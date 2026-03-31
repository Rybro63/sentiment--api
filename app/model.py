import joblib
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "model" / "sentiment_model.pkl"

_pipeline = None
CONFIDENCE_THRESHOLD = 0.60


def load_model():
    global _pipeline
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}.\n"
            "Run `python scripts/train.py` first to train and save the model."
        )
    _pipeline = joblib.load(MODEL_PATH)
    print(f"[model] Loaded from {MODEL_PATH}")


def is_loaded() -> bool:
    return _pipeline is not None


def predict(text: str) -> dict:
    if _pipeline is None:
        raise RuntimeError("Model is not loaded. Call load_model() first.")

    proba = _pipeline.predict_proba([text])[0]
    label = int(np.argmax(proba))
    confidence = float(round(proba[label], 4))

    if confidence < CONFIDENCE_THRESHOLD:
        sentiment = "uncertain"
    else:
        sentiment = "positive" if label == 1 else "negative"

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "label": label,
    }
