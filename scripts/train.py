import os
import re
import csv
import pickle
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "dataset_balanced.csv")
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")
ACCURACY_THRESHOLD = 0.72


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_dataset(path: str):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(preprocess(row["text"]))
            labels.append(row["tag"].strip())
    return texts, labels


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=15000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("rf", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            max_depth=None,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def train():
    print("Memuat dataset...")
    texts, labels = load_dataset(DATASET_PATH)
    print(f"  Total: {len(texts)} sampel, {len(set(labels))} kelas\n")

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"  Train: {len(X_train)}  |  Test: {len(X_test)}\n")

    pipeline = build_pipeline()

    print("Training Random Forest...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  Accuracy (test set): {acc*100:.2f}%")
    print(f"{'='*55}\n")
    print(classification_report(y_test, y_pred, digits=3))

    print("Cross-validation (5-fold)...")
    cv_scores = cross_val_score(pipeline, texts, labels, cv=5, scoring="accuracy", n_jobs=-1)
    print(f"  CV scores : {[f'{s:.3f}' for s in cv_scores]}")
    print(f"  CV mean   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")

    if acc >= ACCURACY_THRESHOLD:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(pipeline, f)
        print(f"Model disimpan ke: {MODEL_PATH}")
        print(f"Accuracy {acc*100:.2f}% >= threshold {ACCURACY_THRESHOLD*100:.0f}% — model.pkl siap dipakai.")
    else:
        print(f"Accuracy {acc*100:.2f}% < threshold {ACCURACY_THRESHOLD*100:.0f}% — model TIDAK disimpan.")
        print("Pertimbangkan tuning hyperparameter atau tambah data.")

    return acc, pipeline


if __name__ == "__main__":
    train()
