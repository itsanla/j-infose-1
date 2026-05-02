import os, csv, re, pickle

BASE       = os.path.join(os.path.dirname(__file__), "..", "..")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")
TEST_CSV   = os.path.join(BASE, "test_generated.csv")
OUTPUT_CSV = os.path.join(BASE, "hasil", "ml_output.csv")


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)

rows = []
with open(TEST_CSV, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        rows.append(row)

texts_clean = [preprocess(r["text"]) for r in rows]
predicted   = pipeline.predict(texts_clean)
probas      = pipeline.predict_proba(texts_clean)
classes     = pipeline.classes_

with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["text", "actual_tag", "predicted_tag", "confidence", "correct"])
    writer.writeheader()
    for row, pred, proba in zip(rows, predicted, probas):
        writer.writerow({
            "text":          row["text"],
            "actual_tag":    row["tag"].strip(),
            "predicted_tag": pred,
            "confidence":    f"{max(proba):.4f}",
            "correct":       "yes" if row["tag"].strip() == pred else "no",
        })

correct = sum(1 for r, p in zip(rows, predicted) if r["tag"].strip() == p)
print(f"Disimpan ke: {OUTPUT_CSV}")
print(f"Total: {len(rows)} baris | Benar: {correct} | Salah: {len(rows)-correct} | Accuracy: {correct/len(rows)*100:.2f}%")
