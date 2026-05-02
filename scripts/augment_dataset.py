"""
Backup dataset_balanced.csv, lalu tambah data dari dataset1.csv
agar setiap kategori mencapai 1000 sampel (total 5000).
Data yang ditambahkan unik — tidak ada di dataset_balanced.csv.
"""
import os
import csv
import shutil
from collections import defaultdict

BASE      = os.path.join(os.path.dirname(__file__), "..", "..")
BALANCED  = os.path.join(BASE, "dataset_balanced.csv")
SOURCE    = os.path.join(BASE, "dataset1.csv")
BACKUP_DIR = os.path.join(BASE, "dataset_backup")
TARGET    = 1000
CATEGORIES = {"complaint", "inquiry", "potential_buyer", "feedback_positive", "churning"}


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = row["tag"].strip()
            if tag in CATEGORIES:
                rows.append({"text": row["text"], "tag": tag})
    return rows


def main():
    # 1. Backup
    os.makedirs(BACKUP_DIR, exist_ok=True)
    backup_path = os.path.join(BACKUP_DIR, "dataset_balanced.csv")
    shutil.copy2(BALANCED, backup_path)
    print(f"Backup disimpan ke: {backup_path}")

    # 2. Baca dataset saat ini
    current = read_csv(BALANCED)
    existing_texts = {row["text"] for row in current}

    count_current = defaultdict(int)
    for row in current:
        count_current[row["tag"]] += 1

    print("\nJumlah data saat ini:")
    for cat in sorted(CATEGORIES):
        print(f"  {cat}: {count_current[cat]}")

    # 3. Baca sumber (dataset1.csv), kumpulkan calon tambahan per kategori
    source = read_csv(SOURCE)
    candidates = defaultdict(list)
    for row in source:
        if row["text"] not in existing_texts:
            candidates[row["tag"]].append(row)

    print("\nCandidate unik tersedia dari dataset1.csv:")
    for cat in sorted(CATEGORIES):
        print(f"  {cat}: {len(candidates[cat])}")

    # 4. Pilih data tambahan per kategori
    extras = []
    for cat in sorted(CATEGORIES):
        need = TARGET - count_current[cat]
        if need <= 0:
            print(f"\n  {cat}: sudah >= {TARGET}, tidak perlu tambahan.")
            continue
        available = candidates[cat]
        if len(available) < need:
            print(f"\nWARNING: {cat} hanya punya {len(available)} kandidat, butuh {need}.")
            chosen = available
        else:
            chosen = available[:need]
        extras.extend(chosen)
        print(f"  {cat}: menambah {len(chosen)} baris → total {count_current[cat] + len(chosen)}")

    # 5. Tulis dataset baru
    new_rows = current + extras
    with open(BALANCED, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "tag"])
        writer.writeheader()
        writer.writerows(new_rows)

    count_new = defaultdict(int)
    for row in new_rows:
        count_new[row["tag"]] += 1

    print(f"\nDataset baru ditulis ke: {BALANCED}")
    print(f"Total baris: {len(new_rows)}")
    print("\nJumlah per kategori:")
    for cat in sorted(CATEGORIES):
        print(f"  {cat}: {count_new[cat]}")


if __name__ == "__main__":
    main()
