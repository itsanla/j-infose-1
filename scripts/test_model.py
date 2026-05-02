"""
Test model.pkl terhadap test_generated.csv (200 data dari Groq).
"""
import os
import csv
import pickle
import re
from collections import defaultdict
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

BASE       = os.path.join(os.path.dirname(__file__), "..", "..")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")
TEST_PATH  = os.path.join(BASE, "test_generated.csv")
CATEGORIES = ["complaint", "inquiry", "potential_buyer", "feedback_positive", "churning"]


def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    with open(MODEL_PATH, "rb") as f:
        pipeline = pickle.load(f)

    texts, labels = [], []
    with open(TEST_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(preprocess(row["text"]))
            labels.append(row["tag"].strip())

    print(f"Total test data: {len(texts)}")

    y_pred = pipeline.predict(texts)
    acc = accuracy_score(labels, y_pred)

    print(f"\nAccuracy: {acc*100:.2f}%\n")
    print(classification_report(labels, y_pred, digits=3))

    print("Confusion Matrix (baris=actual, kolom=predicted):")
    cats = sorted(set(labels))
    cm = confusion_matrix(labels, y_pred, labels=cats)
    header = f"{'':20s}" + "".join(f"{c:18s}" for c in cats)
    print(header)
    for i, cat in enumerate(cats):
        row_str = f"{cat:20s}" + "".join(f"{cm[i][j]:18d}" for j in range(len(cats)))
        print(row_str)

    # Contoh prediksi salah per kategori
    print("\n--- Contoh prediksi salah ---")
    errors = defaultdict(list)
    with open(TEST_PATH, encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))
    for row, pred in zip(raw_rows, y_pred):
        actual = row["tag"].strip()
        if actual != pred:
            errors[actual].append((row["text"], pred))

    for cat in sorted(errors):
        print(f"\n[{cat}]")
        for text, pred in errors[cat][:3]:
            print(f"  Actual={cat} | Pred={pred}")
            print(f"  Text: {text[:80]}")


if __name__ == "__main__":
    main()
