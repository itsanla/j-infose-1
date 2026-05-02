import csv, os

churning_fnb = [
    # Batalkan pesanan
    "batalkan pesanan saya tadi ya min, ngga jadi",
    "min tolong batalin order saya barusan, lupa ada acara",
    "cancel aja pesanan nomor 312 ya kak, ngga jadi beli",
    "pesanan tadi di cancel aja min, keburu kenyang",
    "halo min bisa batalin pesanan saya? yang tadi pesan nasi goreng",
    "min cancel dulu ordernya, saya salah pesen",
    "batalin aja deh min pesanannya, keburu tutup warungnya",
    "mau cancel pesanan dong min, kelamaan nunggunya",
    "tolong batalkan pesanan saya kak nomor 087, ngga jadi makan di sini",
    "min cancel pesanan saya ya yang tadi, mau pindah tempat makan",

    # Mahal / kaget harga
    "mahal juga ya min ternyata, ngga jadi deh",
    "wah harganya segitu? ngga jadi pesan deh min, mahal",
    "kok mahal banget sih min, cancel aja pesanan saya",
    "ngga jadi deh min, harganya di luar ekspektasi saya",
    "aduh mahal ya, kirain lebih murah. ngga jadi ah",
    "harga segitu buat 1 porsi? batalin aja min",
    "mahal ya min, mending masak sendiri deh",
    "iya deh cancel aja, terlalu mahal buat kantong saya",
    "min harganya udah naik ya? kemarin ga semahal ini. ngga jadi",
    "ngga jadi pesan min, budget saya ga nyampe segitu",

    # Kecewa / tidak akan balik
    "kecewa sih sama pelayanannya, kayaknya ngga balik lagi deh",
    "makanannya ga sesuai ekspektasi, mungkin ngga order di sini lagi",
    "jujur min kurang puas, next time coba tempat lain aja kali ya",
    "udah 2x mesen salah terus, kapok deh order di sini",
    "ngga balik lagi ah min, udah kelamaan nunggu",
    "minta maaf min tapi kayaknya terakhir order di sini deh",
    "sayang banget ya, padahal udah langganan. tapi ngga jadi lagi deh",
    "ngga rekomen sih ke temen temen, kurang puas",
    "min kayaknya saya pindah ke resto lain aja deh",
    "terakhir nih min order di sini, ngga cocok sama seleranya",

    # Minta refund setelah kecewa
    "min minta refund dong, makanannya ngga sesuai yang di foto",
    "bisa refund ga min? makanannya ga enak dan porsinya dikit banget",
    "minta uang balik ya min, pesanan dateng dalam kondisi ngga layak",
    "min minta cancel dan refund, driver ga ketemu ketemu",
    "tolong kembalikan uang saya min, makanannya salah semua",
    "bisa minta refund? pesanan saya udah 1 jam lebih belum dateng",
    "min saya minta refund, ini bukan pesanan saya",
    "makanannya basi min, minta refund ya",
    "cancel dan refund aja min, ga sanggup nunggu lagi",
    "minta refund min, aplikasinya kena charge 2x untuk 1 pesanan",

    # Tidak lanjut / tidak jadi
    "ngga jadi makan di sini deh min, udah nemu tempat lain",
    "min saya skip aja ah, lagi ngga mood makan berat",
    "ga jadi pesan ya min, temennya ngga mau makan di sini",
    "batalin aja deh min, hujan gede males keluar",
    "ngga jadi deh min, perut udah kenyang duluan",
    "cancel min, ternyata temen saya udah beli makanan di tempat lain",
    "skip dulu ya min, lagi bokek haha",
    "ngga jadi order min, nyokap udah masak ternyata",
    "batalin min, ada yang traktir di kantor",
    "cancel pesanan saya ya min, lagi diet soalnya",
]

out = os.path.join(os.path.dirname(__file__), "..", "..", "churning_fnb_50.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["text", "tag"])
    writer.writeheader()
    for text in churning_fnb:
        writer.writerow({"text": text, "tag": "churning"})

print(f"Tersimpan: {out}")
print(f"Total    : {len(churning_fnb)} baris")
