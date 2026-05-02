"""
Rebuild dataset_balanced.csv dengan hanya data sesuai konteks:
- inquiry    : semua (sudah bersih 100%)
- complaint  : semua (sudah bersih 100%)
- churning   : buang d1c, pakai d2 + fnb + generated + gap_churning
- potential_buyer : pakai semua yang ada + gap_potential_buyer
- feedback_positive : pakai semua yang ada + gap_feedback_positive
Target: 500 per tag dari 3 tag tersebut
"""

import os, csv, glob, random, subprocess
from collections import defaultdict

random.seed(42)

BASE    = "/media/anla/DATA_B/project-documents/qashierwise"
GEN_DIR = os.path.join(BASE, "generated")

def load_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))

def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "tag"])
        writer.writeheader()
        writer.writerows(rows)

# Sumber data
d1c_texts = {r["text"].strip() for r in load_csv(os.path.join(BASE, "dataset1_cleaned.csv"))}

current   = load_csv(os.path.join(BASE, "dataset_balanced.csv"))

# Pisah per tag dari current (buang d1c)
tag_rows = defaultdict(list)
for r in current:
    text = r["text"].strip()
    tag  = r["tag"].strip()
    if text in d1c_texts:
        continue   # buang semua sisa d1c
    tag_rows[tag].append({"text": text, "tag": tag})

print("=== Data sesuai konteks dari balanced (d1c dibuang) ===")
for tag, rows in sorted(tag_rows.items()):
    print(f"  {tag:<22} {len(rows):>5}")

# Tambahkan gap data
gap_files = {
    "churning":          os.path.join(GEN_DIR, "gap_churning.csv"),
    "potential_buyer":   os.path.join(GEN_DIR, "gap_potential_buyer.csv"),
    "feedback_positive": os.path.join(GEN_DIR, "gap_feedback_positive.csv"),
}

print("\n=== Menambahkan gap data ===")
for tag, path in gap_files.items():
    rows = load_csv(path)
    tag_rows[tag] += [{"text": r["text"].strip(), "tag": tag} for r in rows]
    print(f"  +{len(rows):>3}  {tag}  <- {os.path.basename(path)}")

# Dedup global
seen    = set()
dataset = []
for tag_rows_list in tag_rows.values():
    for r in tag_rows_list:
        key = r["text"].lower()
        if key not in seen:
            seen.add(key)
            dataset.append(r)

random.shuffle(dataset)
save_csv(dataset, os.path.join(BASE, "dataset_balanced.csv"))

# Distribusi akhir
dist = defaultdict(int)
for r in dataset:
    dist[r["tag"]] += 1

tags = ["inquiry","complaint","churning","feedback_positive","potential_buyer"]
print(f"\n{'='*48}")
print(f"Dataset baru: {len(dataset):,} baris\n")
print(f"{'Tag':<22} {'Jumlah':>8}")
print("-" * 32)
for t in tags:
    print(f"{t:<22} {dist[t]:>8,}")
print("-" * 32)
print(f"{'TOTAL':<22} {len(dataset):>8,}")
max_v = max(dist.values())
min_v = min(dist.values())
print(f"\nImbalance ratio: {max_v}/{min_v} = {max_v/min_v:.1f}x")
print(f"{'='*48}")

print("\nMemulai training ulang...")
subprocess.run(["python3", os.path.join(os.path.dirname(__file__), "train.py")], check=True)
