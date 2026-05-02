"""
Generate training data untuk semua tag yang butuh perbaikan
menggunakan Groq LLaMA 70B dengan rotasi 4 API key.

Konteks: customer chat ke kasir/admin restoran F&B / pengguna aplikasi Qashier POS
"""

import os, csv, json, time, re, glob
from groq import Groq

# ── API Keys (dari nama file) ─────────────────────────────────────────────────
KEY_DIR = "/media/anla/DATA_A/key/groq/llma70b"
API_KEYS = [os.path.splitext(os.path.basename(p))[0]
            for p in sorted(glob.glob(f"{KEY_DIR}/*.txt"))]

print(f"API keys loaded: {len(API_KEYS)}")

_key_index = 0
def next_client() -> Groq:
    global _key_index
    client = Groq(api_key=API_KEYS[_key_index % len(API_KEYS)])
    _key_index += 1
    return client


# ── Prompt templates ─────────────────────────────────────────────────────────
SYSTEM_PROMPT = """Kamu adalah generator data training untuk model NLP klasifikasi chat pelanggan.
Tugasmu menghasilkan kalimat chat CUSTOMER dalam Bahasa Indonesia yang natural dan bervariasi.

KONTEKS PENTING:
- Ini adalah chat WhatsApp dari CUSTOMER ke RESTORAN/MERCHANT (bukan ke admin aplikasi)
- Merchant adalah pemilik restoran, cafe, warung, dll yang memakai chatbot WhatsApp
- Customer adalah orang umum yang chat ke nomor WhatsApp restoran tersebut
- Contoh: customer chat ke "Seafood Abdi", "Warung Padang Bu Sri", "Cafe Kopi Kenangan", dll
- Gaya bahasa: santai, informal, seperti chat WhatsApp sehari-hari ke penjual/resto

Output HARUS berupa JSON array of strings. Tidak ada penjelasan lain, hanya JSON."""

PROMPTS = {
    "potential_buyer": {
        "count": 150,
        "batch": 25,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CALON PEMBELI yang belum pernah pesan dan tertarik ingin tahu lebih lanjut atau ingin memesan untuk pertama kali.

Variasikan konteks:
- Tanya menu yang tersedia / ada apa aja
- Tanya harga makanan atau minuman
- Tanya apakah ada delivery / bisa diantar
- Tanya lokasi / alamat restoran
- Tanya jam buka dan tutup
- Tanya apakah bisa pesan untuk acara / catering
- Tanya apakah ada promo atau diskon hari ini
- Tanya minimum order untuk delivery
- Tanya apakah bisa pesan via WA
- Tanya apakah ada paket bundling / hemat

Contoh gaya: "halo bang, ini bisa pesan lewat sini?", "menu nya ada apa aja kak?", "harganya berapa ya buat nasi goreng?", "bisa delivery ke daerah X ga?"
Output: JSON array of {n} strings."""
    },

    "inquiry": {
        "count": 200,
        "batch": 25,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CUSTOMER yang sudah atau sedang memesan dan butuh informasi / konfirmasi tentang pesanan atau layanan restoran.

Variasikan topik:
- Tanya status pesanan yang sudah dipesan
- Konfirmasi pesanan sudah masuk atau belum
- Tanya estimasi waktu tunggu / pengiriman
- Tanya apakah stok menu tertentu masih ada
- Tanya bisa tambah / ubah pesanan
- Tanya metode pembayaran yang diterima (cash, transfer, qris)
- Tanya nomor rekening / info pembayaran
- Minta kirim ulang struk / bukti transaksi
- Tanya apakah pesanan sudah disiapkan
- Tanya apakah bisa minta extra sambal / topping

Contoh gaya: "bang pesanan saya udah diproses belum?", "bayarnya bisa transfer ga?", "nasi goreng spesialnya masih ada ga?", "tadi saya pesan 2, udah masuk ya?"
Output: JSON array of {n} strings."""
    },

    "churning": {
        "count": 100,
        "batch": 25,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CUSTOMER yang ingin membatalkan pesanan, tidak jadi beli, atau menyatakan tidak akan kembali ke restoran.

Variasikan konteks:
- Batalkan pesanan yang sudah masuk (lupa ada acara, sudah kenyang, salah pesan, dll)
- Tidak jadi beli karena harga terlalu mahal
- Tidak jadi karena terlalu lama menunggu
- Kecewa dengan pelayanan / makanan dan tidak mau balik lagi
- Minta refund karena pesanan salah / tidak sesuai
- Tidak jadi karena stok habis
- Batalkan karena perubahan rencana mendadak

Contoh gaya: "bang batalin pesanan saya ya, keburu kenyang", "mahal banget, ngga jadi deh", "udah nungguin 1 jam lebih, cancel aja deh", "ngga balik lagi ah, kecewa"
Output: JSON array of {n} strings."""
    },

    "feedback_positive": {
        "count": 80,
        "batch": 20,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CUSTOMER yang mengungkapkan kepuasan atau memberikan feedback positif ke restoran.

Variasikan konteks:
- Puas dengan rasa makanan / minuman
- Senang dengan pelayanan yang ramah dan cepat
- Apresiasi atas pesanan yang tepat dan sesuai
- Senang dengan harga yang terjangkau / worth it
- Berterima kasih karena pesanan sudah sampai dengan baik
- Puas dengan promo / diskon yang didapat
- Bilang akan kembali lagi atau rekomendasikan ke teman
- Pujian untuk cita rasa atau tampilan makanan

Contoh gaya: "makanannya enak banget bang, suka!", "makasih ya udah cepet, pesanannya lengkap semua", "harganya murah tapi enak, bakal balik lagi nih", "rekomen banget deh restonya ke temen-temen"
Output: JSON array of {n} strings."""
    },
}


# ── Generator ─────────────────────────────────────────────────────────────────
def is_valid(text: str, tag: str) -> bool:
    """Filter kalimat yang tidak sesuai konteks."""
    t = text.strip()
    if len(t) < 5 or len(t) > 300:
        return False
    # Buang yang masih berisi placeholder atau JSON artifacts
    if any(c in t for c in ['[', ']', '{', '}', '"', "'"]):
        return False
    # Buang yang terlalu mirip bahasa Inggris
    english_words = ['the ', 'this ', 'that ', 'your ', 'please ', 'hello ']
    lower = t.lower()
    if sum(1 for w in english_words if w in lower) >= 2:
        return False
    return True


def generate_batch(tag: str, instruction: str, n: int, attempt: int = 0) -> list[str]:
    if attempt >= len(API_KEYS):
        print(f"  [SKIP] Semua key rate-limited untuk batch ini")
        return []

    client = next_client()
    prompt = instruction.replace("{n}", str(n))

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.9,
            max_tokens=2048,
        )
        raw = response.choices[0].message.content.strip()

        # Parse JSON dari response
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if not match:
            print(f"  [WARN] JSON tidak ditemukan, retry...")
            return generate_batch(tag, instruction, n, attempt + 1)

        data = json.loads(match.group())
        valid = [d for d in data if isinstance(d, str) and is_valid(d, tag)]
        return valid

    except Exception as e:
        err = str(e)
        if "rate_limit" in err.lower() or "429" in err:
            print(f"  [RATE LIMIT] key {_key_index % len(API_KEYS)}, ganti key...")
            time.sleep(2)
            return generate_batch(tag, instruction, n, attempt + 1)
        print(f"  [ERROR] {err[:80]}")
        return []


def generate_tag(tag: str, config: dict, out_dir: str):
    total_needed = config["count"]
    batch_size   = config["batch"]
    instruction  = config["instruction"]

    out_path = os.path.join(out_dir, f"generated_{tag}.csv")
    results  = []

    print(f"\n{'='*55}")
    print(f"Generating [{tag}] — target {total_needed} baris")
    print(f"{'='*55}")

    while len(results) < total_needed:
        remaining = total_needed - len(results)
        n = min(batch_size, remaining + 5)  # minta sedikit lebih banyak untuk kompensasi filter

        print(f"  batch: minta {n}, sudah ada {len(results)}/{total_needed} ...")
        batch = generate_batch(tag, instruction, n)

        if not batch:
            print("  [WARN] batch kosong, coba lagi...")
            time.sleep(3)
            continue

        # Dedup terhadap yang sudah ada
        existing = {r["text"] for r in results}
        new      = [t for t in batch if t not in existing]
        results += [{"text": t, "tag": tag} for t in new]
        print(f"  -> +{len(new)} valid ({len(batch)-len(new)} filtered/dup)")
        time.sleep(1)  # jeda antar request

    # Potong tepat target
    results = results[:total_needed]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "tag"])
        writer.writeheader()
        writer.writerows(results)

    print(f"  Tersimpan: {out_path} ({len(results)} baris)")
    return results


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "generated")
    os.makedirs(OUT_DIR, exist_ok=True)

    all_results = {}
    for tag, config in PROMPTS.items():
        all_results[tag] = generate_tag(tag, config, OUT_DIR)

    print(f"\n{'='*55}")
    print("SELESAI — Ringkasan:")
    for tag, rows in all_results.items():
        print(f"  {tag:<22} {len(rows):>5} baris → generated/{f'generated_{tag}.csv'}")
    print(f"{'='*55}")
    print("\nJalankan scripts/rebuild_dataset.py untuk merge ke dataset_balanced.csv")
