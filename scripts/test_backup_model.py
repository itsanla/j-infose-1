"""
Train model dari dataset backup (3,226 baris), lalu test ke test_generated.csv.
Hasilnya dibandingkan dengan model saat ini (5,000 baris).
"""
import os, csv, re, pickle
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE        = os.path.join(os.path.dirname(__file__), "..", "..")
BACKUP_CSV  = os.path.join(BASE, "dataset_backup", "dataset_balanced.csv")
CURRENT_PKL = os.path.join(os.path.dirname(__file__), "..", "model", "model.pkl")
TEST_CSV    = os.path.join(BASE, "test_generated.csv")
CATEGORIES  = {"complaint", "inquiry", "potential_buyer", "feedback_positive", "churning"}


def preprocess(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def read_csv(path):
    texts, labels = [], []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = row["tag"].strip()
            if tag in CATEGORIES:
                texts.append(preprocess(row["text"]))
                labels.append(tag)
    return texts, labels


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=15000,
                                  sublinear_tf=True, min_df=2)),
        ("rf", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                      min_samples_split=5, random_state=42, n_jobs=-1)),
    ])


def evaluate(name, pipeline, test_texts, test_labels):
    y_pred = pipeline.predict(test_texts)
    acc = accuracy_score(test_labels, y_pred)
    print(f"\n{'='*55}")
    print(f"  MODEL: {name}")
    print(f"  Accuracy: {acc*100:.2f}%")
    print(f"{'='*55}")
    print(classification_report(test_labels, y_pred, digits=3))
    return acc


# ─── Load test data ───────────────────────────────────────────
test_texts, test_labels = read_csv(TEST_CSV)
print(f"Test data: {len(test_texts)} baris\n")

# ─── Model BACKUP (train dari dataset backup) ─────────────────
print("Training model dari data backup (3,226 baris)...")
train_texts, train_labels = read_csv(BACKUP_CSV)
print(f"  Dataset backup: {len(train_texts)} baris, {len(set(train_labels))} kelas")
from collections import Counter
print(f"  Distribusi: {dict(Counter(train_labels))}\n")

backup_pipeline = build_pipeline()
backup_pipeline.fit(train_texts, train_labels)
acc_backup = evaluate("BACKUP (3,226 data, tidak seimbang)", backup_pipeline, test_texts, test_labels)

# ─── Model CURRENT (5,000 baris) ─────────────────────────────
print("\nMemuat model saat ini (5,000 baris)...")
with open(CURRENT_PKL, "rb") as f:
    current_pipeline = pickle.load(f)
acc_current = evaluate("CURRENT (5,000 data, 1000/kategori)", current_pipeline, test_texts, test_labels)

# ─── Ringkasan perbandingan ───────────────────────────────────
print(f"\n{'='*55}")
print("  PERBANDINGAN AKHIR")
print(f"{'='*55}")
print(f"  Backup  (3,226 data) : {acc_backup*100:.2f}%")
print(f"  Current (5,000 data) : {acc_current*100:.2f}%")
diff = (acc_current - acc_backup) * 100
sign = "+" if diff >= 0 else ""
print(f"  Selisih              : {sign}{diff:.2f}%")
