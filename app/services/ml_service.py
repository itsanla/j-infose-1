import re
import pickle
import os
from functools import lru_cache

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "model", "model.pkl")


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@lru_cache(maxsize=1)
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"model.pkl tidak ditemukan di {MODEL_PATH}. Jalankan scripts/train.py terlebih dahulu.")
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(text: str) -> dict:
    pipeline = load_model()
    clean = preprocess(text)

    label       = pipeline.predict([clean])[0]
    proba_array = pipeline.predict_proba([clean])[0]
    classes     = pipeline.classes_

    probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, proba_array)}
    confidence    = round(float(max(proba_array)), 4)

    return {
        "text":          text,
        "label":         label,
        "confidence":    confidence,
        "probabilities": probabilities,
    }
