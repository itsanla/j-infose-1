"""
Generate data penutup kekurangan ke target 500 per tag
untuk: churning (211), potential_buyer (95), feedback_positive (177)
Konteks: customer chat ke restoran/merchant via WhatsApp
"""

import os, csv, json, time, re, glob
from groq import Groq

KEY_DIR  = "/media/anla/DATA_A/key/groq/llma70b"
API_KEYS = [os.path.splitext(os.path.basename(p))[0]
            for p in sorted(glob.glob(f"{KEY_DIR}/*.txt"))]

print(f"API keys loaded: {len(API_KEYS)}")

_key_index = 0
def next_client() -> Groq:
    global _key_index
    client = Groq(api_key=API_KEYS[_key_index % len(API_KEYS)])
    _key_index += 1
    return client


SYSTEM_PROMPT = """Kamu adalah generator data training NLP.
Hasilkan kalimat chat CUSTOMER dalam Bahasa Indonesia yang natural dan bervariasi.
Konteks: customer chat via WhatsApp ke restoran/merchant (bukan ke aplikasi/support).
Gaya: santai, informal, seperti WhatsApp ke warung, cafe, atau restoran.
Output HARUS berupa JSON array of strings. Tidak ada teks lain di luar JSON."""

PROMPTS = {
    "churning": {
        "count": 211,
        "batch": 25,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CUSTOMER yang membatalkan pesanan, tidak jadi beli, atau tidak mau kembali ke restoran.

Variasikan situasi:
- Batalkan pesanan karena sudah kenyang / ada makanan lain
- Batalkan karena terlalu lama menunggu
- Tidak jadi pesan karena harga terlalu mahal
- Kecewa dengan makanan/pelayanan dan bilang tidak akan balik
- Minta refund karena pesanan salah/tidak sesuai/basi
- Batalkan karena salah pesan atau berubah pikiran
- Tidak jadi karena lokasi terlalu jauh
- Kapok order di sini lagi karena pengalaman buruk

Contoh: "bang cancel pesanan saya ya keburu kenyang", "mahal banget sih ngga jadi deh", "ngga balik lagi ah kecewa", "minta refund bang pesanan saya salah"
Output: JSON array of {n} strings."""
    },

    "potential_buyer": {
        "count": 95,
        "batch": 25,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CALON PEMBELI yang baru pertama kali chat ke restoran dan ingin tahu lebih lanjut sebelum memesan.

Variasikan pertanyaan:
- Tanya ada menu apa saja / rekomendasi menu
- Tanya harga makanan atau minuman tertentu
- Tanya apakah bisa pesan dan diantar (delivery)
- Tanya area delivery / jangkauan pengiriman
- Tanya jam buka dan tutup restoran
- Tanya apakah ada promo atau paket hemat
- Tanya apakah bisa reservasi atau pre-order
- Tanya minimum order untuk delivery
- Tanya cara pemesanan

Contoh: "bang ini bisa order lewat WA?", "menunya ada apa aja kak?", "bisa delivery ke Depok ga?", "ada paket hemat ga?"
Output: JSON array of {n} strings."""
    },

    "feedback_positive": {
        "count": 177,
        "batch": 25,
        "instruction": """Generate {n} kalimat chat WhatsApp dari CUSTOMER yang mengungkapkan kepuasan atau memberikan pujian ke restoran setelah menerima pesanan.

Variasikan ekspresi kepuasan:
- Puji rasa makanan / minuman
- Apresiasi pengiriman yang cepat dan tepat waktu
- Senang pesanan lengkap dan sesuai
- Puas dengan harga yang worth it
- Berterima kasih atas pelayanan yang ramah
- Bilang akan pesan lagi / jadi pelanggan tetap
- Rekomendasikan ke teman atau keluarga
- Puas setelah masalah/komplain diselesaikan

Contoh: "makanannya enak banget bang suka!", "cepet banget nyampenya makasih ya", "worth it banget harganya", "bakal langganan nih di sini"
Output: JSON array of {n} strings."""
    },
}


def is_valid(text: str) -> bool:
    t = text.strip()
    if len(t) < 5 or len(t) > 250:
        return False
    if any(c in t for c in ['{', '}', '[', ']']):
        return False
    english = ['the ', 'this ', 'that ', 'your ', 'please ', ' is ', ' are ']
    if sum(1 for w in english if w in t.lower()) >= 2:
        return False
    return True


def generate_batch(tag: str, instruction: str, n: int, attempt: int = 0) -> list:
    if attempt >= len(API_KEYS):
        print(f"  [SKIP] semua key habis untuk batch ini")
        return []
    client = next_client()
    try:
        resp = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": instruction.replace("{n}", str(n))},
            ],
            temperature=0.92,
            max_tokens=2048,
        )
        raw   = resp.choices[0].message.content.strip()
        match = re.search(r'\[.*?\]', raw, re.DOTALL)
        if not match:
            return generate_batch(tag, instruction, n, attempt + 1)
        data  = json.loads(match.group())
        return [d for d in data if isinstance(d, str) and is_valid(d)]
    except Exception as e:
        err = str(e)
        if "rate_limit" in err.lower() or "429" in err:
            print(f"  [RATE LIMIT] rotate key...")
            time.sleep(2)
            return generate_batch(tag, instruction, n, attempt + 1)
        print(f"  [ERROR] {err[:80]}")
        return []


def generate_tag(tag: str, config: dict, existing: set, out_path: str):
    needed    = config["count"]
    batch_sz  = config["batch"]
    instr     = config["instruction"]
    results   = []

    print(f"\n{'='*52}")
    print(f"[{tag}]  target tambahan: {needed} baris")
    print(f"{'='*52}")

    while len(results) < needed:
        remaining = needed - len(results)
        n         = min(batch_sz, remaining + 5)
        print(f"  minta {n} | terkumpul {len(results)}/{needed} ...")
        batch = generate_batch(tag, instr, n)
        if not batch:
            time.sleep(3)
            continue
        new = [t for t in batch if t not in existing and t not in {r["text"] for r in results}]
        results += [{"text": t, "tag": tag} for t in new]
        print(f"  +{len(new)} valid  ({len(batch)-len(new)} filtered/dup)")
        time.sleep(1)

    results = results[:needed]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "tag"])
        writer.writeheader()
        writer.writerows(results)
    print(f"  Tersimpan: {out_path}")
    return results


if __name__ == "__main__":
    BASE    = "/media/anla/DATA_B/project-documents/qashierwise"
    GEN_DIR = os.path.join(BASE, "generated")
    os.makedirs(GEN_DIR, exist_ok=True)

    # Kumpulkan semua teks yang sudah ada agar tidak duplikat
    existing = set()
    for fp in glob.glob(os.path.join(BASE, "*.csv")) + glob.glob(os.path.join(GEN_DIR, "*.csv")):
        try:
            with open(fp, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    existing.add(r["text"].strip())
        except Exception:
            pass
    print(f"Teks existing (dedup ref): {len(existing):,}\n")

    for tag, config in PROMPTS.items():
        out = os.path.join(GEN_DIR, f"gap_{tag}.csv")
        generate_tag(tag, config, existing, out)

    print(f"\n{'='*52}")
    print("SELESAI. Jalankan scripts/rebuild_clean.py untuk merge.")
    print(f"{'='*52}")
