"""
Rebuild dataset_balanced.csv:
- Hapus data sintetis d1c dari inquiry (463 baris terjemahan mesin)
- Gabungkan semua file generated/*.csv
- Retrain model
"""

import os, csv, glob, random, subprocess

random.seed(42)

BASE_DIR     = os.path.join(os.path.dirname(__file__), "..", "..")
BALANCED_IN  = os.path.join(BASE_DIR, "dataset_balanced.csv")
D2_PATH      = os.path.join(BASE_DIR, "dataset2.csv")
GEN_DIR      = os.path.join(BASE_DIR, "generated")
BALANCED_OUT = os.path.join(BASE_DIR, "dataset_balanced.csv")


def load_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "tag"])
        writer.writeheader()
        writer.writerows(rows)


def main():
    # 1. Muat semua sumber
    current   = load_csv(BALANCED_IN)
    d2_texts  = {r["text"].strip() for r in load_csv(D2_PATH)}

    print(f"Dataset saat ini : {len(current)} baris")

    # 2. Pisahkan per tag, tandai mana yang real (d2) vs sintetis
    from collections import defaultdict
    tag_rows = defaultdict(list)
    for r in current:
        tag_rows[r["tag"].strip()].append(r)

    # 3. Untuk inquiry: buang data sintetis (bukan dari d2), pertahankan d2-nya saja
    inquiry_real      = [r for r in tag_rows["inquiry"] if r["text"].strip() in d2_texts]
    inquiry_synthetic = [r for r in tag_rows["inquiry"] if r["text"].strip() not in d2_texts]
    print(f"\ninquiry real (d2) : {len(inquiry_real)}")
    print(f"inquiry sintetis  : {len(inquiry_synthetic)} → DIHAPUS")

    # 4. Bangun dataset baru dari non-inquiry dulu
    new_dataset = []
    for tag in ["complaint", "churning", "feedback_positive", "potential_buyer"]:
        new_dataset += tag_rows[tag]

    # Masukkan inquiry hanya yang real
    new_dataset += inquiry_real

    # 5. Gabungkan semua file generated
    gen_files = sorted(glob.glob(os.path.join(GEN_DIR, "generated_*.csv")))
    if not gen_files:
        print("\n[WARN] Tidak ada file di generated/ — jalankan generate_data.py dulu")
    else:
        for gf in gen_files:
            rows = load_csv(gf)
            tag  = os.path.basename(gf).replace("generated_", "").replace(".csv", "")
            new_dataset += rows
            print(f"Merge {os.path.basename(gf)} : +{len(rows)} baris [{tag}]")

    # 6. Dedup global
    seen = set()
    deduped = []
    for r in new_dataset:
        key = (r["text"].strip(), r["tag"].strip())
        if key not in seen:
            seen.add(key)
            deduped.append({"text": r["text"].strip(), "tag": r["tag"].strip()})

    # 7. Shuffle dan simpan
    random.shuffle(deduped)
    save_csv(deduped, BALANCED_OUT)

    # 8. Tampilkan distribusi akhir
    from collections import Counter
    dist = Counter(r["tag"] for r in deduped)
    print(f"\n{'='*50}")
    print(f"Dataset baru: {len(deduped)} baris\n")
    print(f"{'Tag':<22} {'Jumlah':>8}")
    print("-" * 32)
    for tag, cnt in sorted(dist.items(), key=lambda x: -x[1]):
        print(f"{tag:<22} {cnt:>8,}")
    print(f"{'TOTAL':<22} {len(deduped):>8,}")
    print(f"{'='*50}")

    # 9. Retrain
    print("\nMemulai training ulang...")
    train_script = os.path.join(os.path.dirname(__file__), "train.py")
    subprocess.run(["python3", train_script], check=True)


if __name__ == "__main__":
    main()
