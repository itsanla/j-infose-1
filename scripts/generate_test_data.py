"""
Generate 200 test data (40 per kategori x 5 kategori) menggunakan Groq API llama-70b.
API key dibaca dari nama file di /media/anla/DATA_A/key/groq/llma70b/*.txt
4 key dipakai bergantian untuk distribusi request.
"""
import os
import csv
import glob
import time
import json
from itertools import cycle

try:
    from groq import Groq
except ImportError:
    os.system("pip3 install groq -q")
    from groq import Groq

# ─── Konfigurasi ────────────────────────────────────────────────────────────
KEY_DIR     = "/media/anla/DATA_A/key/groq/llma70b"
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "test_generated.csv")
MODEL       = "llama-3.3-70b-versatile"
PER_CATEGORY = 40
BATCH_SIZE   = 10   # jumlah kalimat per request

CATEGORIES = {
    "complaint": (
        "pelanggan yang mengeluh tentang masalah nyata seperti: "
        "pembayaran gagal/tidak masuk, pesanan salah/tidak sesuai, "
        "pengiriman telat, fitur bermasalah, aplikasi error, "
        "layanan tidak memuaskan, antrian panjang, makanan dingin/basi."
    ),
    "inquiry": (
        "pelanggan yang bertanya atau meminta informasi seperti: "
        "jam operasional, menu tersedia, harga produk, cara pembayaran, "
        "status pesanan, cara daftar/login, promo yang berlaku, "
        "cara menggunakan fitur, kebijakan pengembalian."
    ),
    "potential_buyer": (
        "calon pembeli yang tertarik dan menanyakan detail sebelum beli seperti: "
        "harga paket/menu, perbandingan produk, apakah ada diskon, "
        "rekomendasi menu, apakah tersedia di area tertentu, "
        "minimum order, metode pembayaran yang diterima."
    ),
    "feedback_positive": (
        "pelanggan yang memberikan ulasan atau kesan positif seperti: "
        "puas dengan pelayanan, makanan enak, pengiriman cepat, "
        "harga terjangkau, aplikasi mudah digunakan, "
        "akan kembali lagi/merekomendasikan, terima kasih atas bantuan."
    ),
    "churning": (
        "pelanggan yang memberi sinyal tidak ingin kembali atau membatalkan seperti: "
        "minta batalkan pesanan, kecewa dan tidak mau kembali, "
        "pindah ke kompetitor, minta hapus akun, tidak butuh lagi, "
        "terlalu mahal/tidak worth it, sudah makan di tempat lain."
    ),
}

SYSTEM_PROMPT = """Kamu adalah generator dataset pesan pelanggan Indonesia untuk FnB/restoran.
Tugas kamu: buat pesan singkat dan natural seperti chat WhatsApp/ojol.
Aturan WAJIB:
- Bahasa Indonesia sehari-hari, boleh campur sedikit bahasa gaul/slang
- Panjang 5-20 kata per pesan
- JANGAN gunakan tanda kutip atau format JSON di dalam teks pesan
- Setiap pesan di baris baru, tanpa nomor urut, tanpa penjelasan
- Hanya output daftar pesan saja, tidak ada teks lain"""


def load_keys(key_dir):
    files = sorted(glob.glob(os.path.join(key_dir, "*.txt")))
    keys = [os.path.splitext(os.path.basename(f))[0] for f in files]
    print(f"Loaded {len(keys)} API key(s)")
    return keys


def generate_batch(client, category, description, n):
    prompt = (
        f"Buat {n} contoh pesan chat pelanggan kategori '{category}'.\n"
        f"Konteks: {description}\n"
        f"Output: hanya {n} baris pesan, masing-masing satu baris, tanpa penomoran."
    )
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.9,
        max_tokens=800,
    )
    raw = resp.choices[0].message.content.strip()
    lines = [l.strip() for l in raw.splitlines() if l.strip()]
    # Buang baris yang terlalu pendek atau berisi karakter aneh
    lines = [l for l in lines if len(l) > 5 and not l.startswith(("-", "*", "#"))]
    return lines[:n]


def main():
    keys = load_keys(KEY_DIR)
    key_cycle = cycle(keys)

    all_rows = []

    for category, description in CATEGORIES.items():
        print(f"\n[{category}] Generating {PER_CATEGORY} samples...")
        collected = []
        attempt = 0

        while len(collected) < PER_CATEGORY:
            need = PER_CATEGORY - len(collected)
            batch_n = min(BATCH_SIZE, need)
            key = next(key_cycle)
            client = Groq(api_key=key)

            try:
                batch = generate_batch(client, category, description, batch_n)
                # Deduplikasi dalam kategori
                for line in batch:
                    if line not in [r["text"] for r in collected]:
                        collected.append({"text": line, "tag": category})
                print(f"  [{category}] {len(collected)}/{PER_CATEGORY} ...")
            except Exception as e:
                print(f"  ERROR (key ...{key[-8:]}): {e}")
                time.sleep(3)

            attempt += 1
            if attempt > 30:
                print(f"  Berhenti setelah {attempt} attempt, dapat {len(collected)} data.")
                break

            time.sleep(0.5)

        all_rows.extend(collected[:PER_CATEGORY])
        print(f"  [{category}] selesai: {len(collected[:PER_CATEGORY])} baris")

    # Tulis CSV
    output = os.path.abspath(OUTPUT_PATH)
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "tag"])
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nSelesai! {len(all_rows)} baris ditulis ke: {output}")

    # Ringkasan
    from collections import Counter
    counts = Counter(r["tag"] for r in all_rows)
    for cat, n in sorted(counts.items()):
        print(f"  {cat}: {n}")


if __name__ == "__main__":
    main()
