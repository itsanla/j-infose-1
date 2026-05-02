"""
Labelkan 200 data test menggunakan Groq LLaMA 70B (4 API key bergantian).
Output: hasil/ai_output.csv — format sama dengan ml_output.csv
"""
import os, csv, json, time, glob
from itertools import cycle
from groq import Groq

BASE       = os.path.join(os.path.dirname(__file__), "..", "..")
KEY_DIR    = "/media/anla/DATA_A/key/groq/llma70b"
TEST_CSV   = os.path.join(BASE, "test_generated.csv")
OUTPUT_CSV = os.path.join(BASE, "hasil", "ai_output.csv")
MODEL      = "llama-3.3-70b-versatile"
CATEGORIES = ["complaint", "inquiry", "potential_buyer", "feedback_positive", "churning"]

SYSTEM_PROMPT = """Kamu adalah sistem klasifikasi pesan pelanggan FnB (restoran/makanan).
Tugasmu: tentukan kategori pesan pelanggan berikut.

Kategori yang tersedia:
- complaint        : pelanggan mengeluh (pembayaran gagal, pesanan salah, layanan buruk, dll)
- inquiry          : pelanggan bertanya atau minta informasi (harga, menu, jam buka, cara pakai, dll)
- potential_buyer  : calon pembeli yang tertarik dan tanya detail sebelum beli
- feedback_positive: pelanggan memberi ulasan atau kesan positif, puas, berterima kasih
- churning         : pelanggan memberi sinyal tidak ingin kembali, batalkan, kecewa berat, minta hapus akun

Balas HANYA dengan JSON ini, tanpa teks lain:
{"label": "<kategori>", "confidence": <angka 0.0 sampai 1.0>}"""


def load_keys(key_dir):
    files = sorted(glob.glob(os.path.join(key_dir, "*.txt")))
    return [os.path.splitext(os.path.basename(f))[0] for f in files]


def classify(client, text, retries=3):
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": f'Pesan pelanggan: "{text}"'},
                ],
                temperature=0.1,
                max_tokens=60,
            )
            raw = resp.choices[0].message.content.strip()
            # Ambil JSON dari response
            start, end = raw.find("{"), raw.rfind("}") + 1
            data = json.loads(raw[start:end])
            label = data.get("label", "").strip().lower()
            confidence = float(data.get("confidence", 0.5))
            if label not in CATEGORIES:
                label = "inquiry"  # fallback
            return label, round(confidence, 4)
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
            else:
                print(f"  GAGAL: {e} | teks: {text[:40]}")
                return "inquiry", 0.0


def main():
    keys = load_keys(KEY_DIR)
    key_cycle = cycle(keys)
    print(f"Loaded {len(keys)} API key(s)")

    rows = []
    with open(TEST_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    results = []
    correct_count = 0

    for i, row in enumerate(rows, 1):
        text       = row["text"]
        actual_tag = row["tag"].strip()
        key        = next(key_cycle)
        client     = Groq(api_key=key)

        predicted, confidence = classify(client, text)
        is_correct = "yes" if actual_tag == predicted else "no"
        if is_correct == "yes":
            correct_count += 1

        results.append({
            "text":          text,
            "actual_tag":    actual_tag,
            "predicted_tag": predicted,
            "confidence":    confidence,
            "correct":       is_correct,
        })

        if i % 20 == 0 or i == len(rows):
            acc = correct_count / i * 100
            print(f"  [{i}/{len(rows)}] Running accuracy: {acc:.1f}%")

        time.sleep(0.3)

    with open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "actual_tag", "predicted_tag", "confidence", "correct"])
        writer.writeheader()
        writer.writerows(results)

    acc = correct_count / len(rows) * 100
    print(f"\nDisimpan ke: {OUTPUT_CSV}")
    print(f"Total: {len(rows)} | Benar: {correct_count} | Salah: {len(rows)-correct_count} | Accuracy: {acc:.2f}%")

    # Ringkasan per kategori
    from collections import defaultdict
    per_cat = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in results:
        per_cat[r["actual_tag"]]["total"] += 1
        if r["correct"] == "yes":
            per_cat[r["actual_tag"]]["correct"] += 1

    print("\nPer kategori:")
    for cat in sorted(per_cat):
        t, c = per_cat[cat]["total"], per_cat[cat]["correct"]
        print(f"  {cat:20s}: {c}/{t} ({c/t*100:.1f}%)")


if __name__ == "__main__":
    main()
