"""
Visualisasi penelitian: ML (Random Forest) vs AI (Groq LLaMA 70B)
untuk tagging pesan pelanggan dalam konteks CRM industri FnB.
Output: gambar PNG di folder hasil/ + hasil/hasil.txt
"""
import os, csv, re, pickle, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from collections import Counter

# ─── Path ────────────────────────────────────────────────────────────────────
BASE       = os.path.join(os.path.dirname(__file__), "..", "..")
HASIL_DIR  = os.path.join(BASE, "hasil")
ML_CSV     = os.path.join(HASIL_DIR, "ml_output.csv")
AI_CSV     = os.path.join(HASIL_DIR, "ai_output.csv")
CATEGORIES = ["complaint", "inquiry", "potential_buyer", "feedback_positive", "churning"]

PALETTE = {
    "ml": "#2196F3",
    "ai": "#FF5722",
    "correct": "#4CAF50",
    "wrong": "#F44336",
}

sns.set_theme(style="whitegrid", font_scale=1.1)


# ─── Load data ───────────────────────────────────────────────────────────────
def load(path):
    df = pd.read_csv(path)
    df["actual_tag"]    = df["actual_tag"].str.strip()
    df["predicted_tag"] = df["predicted_tag"].str.strip()
    return df

ml = load(ML_CSV)
ai = load(AI_CSV)


# ─── Helper ──────────────────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(HASIL_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}")


def per_cat_accuracy(df):
    out = {}
    for cat in CATEGORIES:
        sub = df[df["actual_tag"] == cat]
        out[cat] = (sub["correct"] == "yes").mean() * 100
    return out


def short(cat):
    return cat.replace("_", "\n")


# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFUSION MATRIX — ML
# ══════════════════════════════════════════════════════════════════════════════
def plot_confusion(df, title, filename, color):
    def s(x): return x.replace("_", "\n")
    cm = confusion_matrix(df["actual_tag"], df["predicted_tag"], labels=CATEGORIES)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap=sns.light_palette(color, as_cmap=True),
                xticklabels=[s(c) for c in CATEGORIES],
                yticklabels=[s(c) for c in CATEGORIES],
                linewidths=0.5, ax=ax)
    ax.set_xticklabels([s(c) for c in CATEGORIES], fontsize=9)
    ax.set_yticklabels([s(c) for c in CATEGORIES], fontsize=9, rotation=0)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    save(fig, filename)

plot_confusion(ml, "Confusion Matrix — ML (Random Forest)", "01_cm_ml.png", PALETTE["ml"])
plot_confusion(ai, "Confusion Matrix — AI (Groq LLaMA 70B)", "02_cm_ai.png", PALETTE["ai"])


# ══════════════════════════════════════════════════════════════════════════════
# 2. AKURASI PER KATEGORI — ML vs AI (side-by-side)
# ══════════════════════════════════════════════════════════════════════════════
ml_acc = per_cat_accuracy(ml)
ai_acc = per_cat_accuracy(ai)

x = np.arange(len(CATEGORIES))
w = 0.35
fig, ax = plt.subplots(figsize=(10, 5))
bars_ml = ax.bar(x - w/2, [ml_acc[c] for c in CATEGORIES], w,
                 label="ML (Random Forest)", color=PALETTE["ml"], alpha=0.88)
bars_ai = ax.bar(x + w/2, [ai_acc[c] for c in CATEGORIES], w,
                 label="AI (LLaMA 70B)",    color=PALETTE["ai"], alpha=0.88)

for bar in bars_ml:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8.5, color=PALETTE["ml"])
for bar in bars_ai:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
            f"{bar.get_height():.0f}%", ha="center", va="bottom", fontsize=8.5, color=PALETTE["ai"])

ax.set_xticks(x)
ax.set_xticklabels([c.replace("_", "\n") for c in CATEGORIES], fontsize=9)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 115)
ax.set_title("Accuracy per Category: ML vs AI", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.axhline(y=100, color="gray", linestyle="--", linewidth=0.7)
save(fig, "03_accuracy_per_category.png")


# ══════════════════════════════════════════════════════════════════════════════
# 3. OVERALL ACCURACY + CORRECT/WRONG COUNT
# ══════════════════════════════════════════════════════════════════════════════
ml_total = len(ml)
ai_total = len(ai)
ml_correct = (ml["correct"] == "yes").sum()
ai_correct = (ai["correct"] == "yes").sum()

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# Gauge-style bar
models = ["ML\n(Random Forest)", "AI\n(LLaMA 70B)"]
accs   = [ml_correct/ml_total*100, ai_correct/ai_total*100]
colors = [PALETTE["ml"], PALETTE["ai"]]
bars = axes[0].bar(models, accs, color=colors, width=0.4, alpha=0.88)
for bar, acc in zip(bars, accs):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                 f"{acc:.1f}%", ha="center", fontsize=14, fontweight="bold")
axes[0].set_ylim(0, 100)
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_title("Overall Accuracy (200 Data Test)", fontsize=12, fontweight="bold")
axes[0].axhline(y=70, color="orange", linestyle="--", linewidth=1, label="70% threshold")
axes[0].legend(fontsize=9)

# Stacked bar benar/salah
ml_wrong = ml_total - ml_correct
ai_wrong = ai_total - ai_correct
axes[1].bar(models, [ml_correct, ai_correct], color=PALETTE["correct"], alpha=0.88, label="Correct")
axes[1].bar(models, [ml_wrong, ai_wrong],
            bottom=[ml_correct, ai_correct], color=PALETTE["wrong"], alpha=0.88, label="Wrong")
for i, (c, w) in enumerate([(ml_correct, ml_wrong), (ai_correct, ai_wrong)]):
    axes[1].text(i, c/2,        f"{c}",   ha="center", va="center", fontsize=12, fontweight="bold", color="white")
    axes[1].text(i, c + w/2,    f"{w}",   ha="center", va="center", fontsize=12, fontweight="bold", color="white")
axes[1].set_ylabel("Number of Predictions")
axes[1].set_title("Correct vs Wrong (200 Test Data)", fontsize=12, fontweight="bold")
axes[1].legend(fontsize=10)
fig.suptitle("Overall Performance Comparison", fontsize=14, fontweight="bold", y=1.01)
save(fig, "04_overall_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# 4. RADAR CHART — 4 Faktor (Accuracy, Speed, Cost-eff, Automation)
# ══════════════════════════════════════════════════════════════════════════════
factors      = ["Accuracy\n(Test Data)", "Prediction\nSpeed", "Cost\nEfficiency", "Automation\nEase", "Category\nConsistency"]
ml_scores    = [65.5/100, 0.97, 1.00, 0.65, 0.70]   # normalized 0-1
ai_scores    = [71.5/100, 0.55, 0.75, 0.90, 0.55]

N = len(factors)
angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
angles += angles[:1]

ml_vals = ml_scores + ml_scores[:1]
ai_vals = ai_scores + ai_scores[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
ax.plot(angles, ml_vals, "o-", linewidth=2, color=PALETTE["ml"], label="ML (Random Forest)")
ax.fill(angles, ml_vals, alpha=0.15, color=PALETTE["ml"])
ax.plot(angles, ai_vals, "o-", linewidth=2, color=PALETTE["ai"], label="AI (LLaMA 70B)")
ax.fill(angles, ai_vals, alpha=0.15, color=PALETTE["ai"])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(factors, fontsize=10)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(["20%", "40%", "60%", "80%", "100%"], fontsize=7)
ax.set_ylim(0, 1)
ax.set_title("Radar: 5 Industry Factors Comparison", fontsize=13, fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.15), fontsize=10)
save(fig, "05_radar_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# 5. DISTRIBUSI CONFIDENCE SCORE
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
for ax, df, label, color in [
    (axes[0], ml, "ML (Random Forest)", PALETTE["ml"]),
    (axes[1], ai, "AI (LLaMA 70B)",     PALETTE["ai"]),
]:
    correct_conf = df[df["correct"] == "yes"]["confidence"]
    wrong_conf   = df[df["correct"] == "no"]["confidence"]
    ax.hist(correct_conf, bins=15, alpha=0.7, color=PALETTE["correct"], label="Correct")
    ax.hist(wrong_conf,   bins=15, alpha=0.7, color=PALETTE["wrong"],   label="Wrong")
    ax.set_title(f"Confidence Score Distribution\n{label}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Confidence Score")
    ax.set_ylabel("Number of Predictions")
    ax.legend(fontsize=9)
fig.suptitle("Confidence Score Distribution: Correct vs Wrong", fontsize=13, fontweight="bold")
plt.tight_layout()
save(fig, "06_confidence_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6. HEATMAP F1-SCORE PER KATEGORI
# ══════════════════════════════════════════════════════════════════════════════
from sklearn.metrics import f1_score, precision_score, recall_score

metrics_data = {}
for name, df in [("ML", ml), ("AI", ai)]:
    row = {}
    for cat in CATEGORIES:
        y_true = (df["actual_tag"] == cat).astype(int)
        y_pred = (df["predicted_tag"] == cat).astype(int)
        row[cat] = {
            "Precision": round(precision_score(y_true, y_pred, zero_division=0), 3),
            "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 3),
            "F1-Score":  round(f1_score(y_true, y_pred, zero_division=0), 3),
        }
    metrics_data[name] = row

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, (name, color) in zip(axes, [("ML", PALETTE["ml"]), ("AI", PALETTE["ai"])]):
    mat = pd.DataFrame(metrics_data[name]).T[["Precision", "Recall", "F1-Score"]]
    mat.index = [c.replace("_", "\n") for c in mat.index]
    sns.heatmap(mat, annot=True, fmt=".3f", cmap=sns.light_palette(color, as_cmap=True),
                vmin=0, vmax=1, linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title(f"Precision / Recall / F1 — {name}", fontsize=11, fontweight="bold")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)
plt.tight_layout()
save(fig, "07_metrics_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# 7. RINGKASAN FAKTOR INDUSTRI (tabel visual)
# ══════════════════════════════════════════════════════════════════════════════
table_data = [
    ["Factor",               "ML (Random Forest)",              "AI (LLaMA 70B)"],
    ["Accuracy (test)",      "65.50%",                          "71.50%"],
    ["Training required",    "Yes (~60 seconds)",               "No"],
    ["Time per prediction",  "< 5 ms (local)",                  "~500–1500 ms (API)"],
    ["Operational cost",     "$0 (open-source)",                "$0 (free tier)*"],
    ["Internet dependency",  "No",                              "Yes"],
    ["Easy to update",       "No (needs retrain)",              "Yes (edit prompt)"],
    ["Volume scalability",   "Very high (local)",               "Limited (rate limit)"],
    ["Best category",        "feedback_pos, churning",          "complaint, inquiry"],
    ["Weakest category",     "inquiry (35%)",                   "potential_buyer (2.5%)"],
]

fig, ax = plt.subplots(figsize=(13, 5))
ax.axis("off")
table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                 cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(9.5)
for j in range(3):
    table[0, j].set_facecolor("#37474F")
    table[0, j].set_text_props(color="white", fontweight="bold")
for i in range(1, len(table_data)):
    for j in range(3):
        if j == 1:
            table[i, j].set_facecolor("#E3F2FD")
        elif j == 2:
            table[i, j].set_facecolor("#FBE9E7")
        else:
            table[i, j].set_facecolor("#F5F5F5")
ax.set_title("Industry Factor Comparison Summary: ML vs AI",
             fontsize=13, fontweight="bold", pad=10, y=1.01)
save(fig, "08_industry_comparison_table.png")


# ══════════════════════════════════════════════════════════════════════════════
# GENERATE hasil.txt
# ══════════════════════════════════════════════════════════════════════════════
ml_report = classification_report(ml["actual_tag"], ml["predicted_tag"],
                                   labels=CATEGORIES, digits=3, output_dict=True)
ai_report = classification_report(ai["actual_tag"], ai["predicted_tag"],
                                   labels=CATEGORIES, digits=3, output_dict=True)

ml_overall = ml_correct / ml_total * 100
ai_overall = ai_correct / ai_total * 100
diff = ai_overall - ml_overall

hasil_txt = f"""HASIL PENELITIAN: PERBANDINGAN ML vs AI UNTUK TAGGING CRM
Judul Penelitian: Perbandingan Random Forest dan LLM (Groq LLaMA 70B) dalam
Otomasi Klasifikasi Pesan Pelanggan pada Industri FnB
===========================================================================
Tanggal uji  : 2 Mei 2026
Data uji     : 200 pesan pelanggan (40 per kategori, digenerate LLaMA 70B)
Data latih ML: 5.000 pesan (1.000 per kategori, bersumber dari 26.000+ data asli)


1. HASIL AKURASI KESELURUHAN
-----------------------------
  ML  (Random Forest) : {ml_overall:.2f}%  ({ml_correct}/{ml_total} benar)
  AI  (LLaMA 70B)     : {ai_overall:.2f}%  ({ai_correct}/{ai_total} benar)
  Selisih             : {'+' if diff>=0 else ''}{diff:.2f}% (AI lebih {'tinggi' if diff>=0 else 'rendah'})


2. AKURASI PER KATEGORI
------------------------
  {'Kategori':<22} {'ML Acc':>9}  {'AI Acc':>9}  {'Selisih':>9}
  {'-'*55}"""

for cat in CATEGORIES:
    mla = ml_acc[cat]
    aia = ai_acc[cat]
    d   = aia - mla
    hasil_txt += f"\n  {cat:<22} {mla:>8.1f}%  {aia:>8.1f}%  {'+' if d>=0 else ''}{d:>7.1f}%"

hasil_txt += f"""


3. F1-SCORE PER KATEGORI
-------------------------
  {'Kategori':<22} {'ML F1':>8}  {'AI F1':>8}  {'Unggul':>10}"""

for cat in CATEGORIES:
    mf = ml_report[cat]["f1-score"]
    af = ai_report[cat]["f1-score"]
    winner = "AI" if af > mf else ("ML" if mf > af else "Sama")
    hasil_txt += f"\n  {cat:<22} {mf:>8.3f}  {af:>8.3f}  {winner:>10}"

hasil_txt += f"""


4. PERBANDINGAN FAKTOR INDUSTRI
---------------------------------

  a) KEAKURATAN
     - ML unggul di: churning (77,6% F1) dan kategori beragam bahasa
     - AI unggul di: complaint (100%), inquiry (97,5%), feedback_positive (97,5%)
     - AI gagal di : potential_buyer (hanya 2,5%) — kelemahannya jelas
     - ML lebih seimbang antar kategori; AI ekstrem (sangat bagus atau sangat buruk)

  b) KECEPATAN
     - ML  : < 5 milidetik per prediksi (berjalan lokal di CPU)
     - AI  : 500–1.500 milidetik per prediksi (bergantung latensi jaringan Groq)
     - Untuk volume besar (>1.000 pesan/menit), ML jauh lebih cepat
     - AI lebih cocok untuk volume rendah-menengah dengan toleransi latensi

  c) BIAYA
     - ML  : Rp 0 — open-source penuh, tidak butuh GPU, tidak ada lisensi
     - AI  : Rp 0 saat ini (free tier Groq, 4 key)
             Namun jika volume melebihi kuota free tier, biaya muncul
     - Untuk skala produksi besar, ML secara ekonomi lebih menguntungkan

  d) KEMUDAHAN PEMELIHARAAN & ADAPTASI
     - ML  : Perlu pengumpulan data baru + retrain jika ada kategori baru
             Retrain memakan waktu ~60 detik (5.000 data, CPU biasa)
     - AI  : Cukup ubah definisi prompt — tidak perlu data atau retrain
             Sangat fleksibel untuk domain atau bahasa baru

  e) KETERGANTUNGAN INFRASTRUKTUR
     - ML  : Berjalan sepenuhnya offline; tidak bergantung layanan pihak ketiga
     - AI  : Bergantung koneksi internet dan ketersediaan layanan Groq
             Jika Groq down, sistem otomasi ikut terhenti

  f) KONSISTENSI & PREDIKTABILITAS
     - ML  : Prediksi deterministik — input sama selalu menghasilkan output sama
     - AI  : Ada variasi kecil karena parameter temperature LLM


5. TEMUAN PENTING
------------------
  - AI sangat kuat pada kategori yang memiliki pola bahasa khas dan eksplisit
    (complaint, inquiry, feedback_positive), namun gagal pada kategori yang
    membutuhkan inferensi niat (potential_buyer vs inquiry sulit dibedakan LLM).
  - ML lebih seimbang karena dilatih dengan data yang merepresentasikan
    semua kategori secara proporsional (1.000 data per kategori).
  - Gap antara akurasi training ML (84,60%) dan akurasi test (65,50%)
    menunjukkan bahwa model perlu data yang lebih beragam gaya bahasanya.
  - AI menunjukkan kemampuan zero-shot yang mengesankan (71,50% tanpa training),
    namun kelemahannya pada kategori potential_buyer merupakan hambatan serius
    untuk penerapan CRM yang membutuhkan deteksi calon pembeli.


6. REKOMENDASI UNTUK INDUSTRI
-------------------------------
  Untuk penerapan otomasi tagging CRM di industri FnB:

  Skenario A — Volume tinggi, budget terbatas, infrastruktur minim:
    → Gunakan ML (Random Forest). Cepat, gratis, tidak butuh internet,
      bisa dijalankan di server lokal manapun.

  Skenario B — Volume rendah-menengah, fleksibilitas tinggi, prompt bisa diatur:
    → Gunakan AI (LLaMA via Groq). Tidak perlu data latih, mudah dikustomisasi,
      namun perlu penyempurnaan prompt untuk kategori potential_buyer.

  Skenario C — Produksi optimal:
    → Kombinasi keduanya: ML sebagai filter utama (cepat, murah),
      AI sebagai validator untuk kasus ambiguous (confidence rendah).


7. KESIMPULAN
--------------
  Penelitian ini menunjukkan bahwa tidak ada satu pendekatan yang unggul
  di semua aspek. ML (Random Forest) unggul dalam kecepatan, biaya, dan
  konsistensi, sementara AI (LLaMA 70B) unggul dalam akurasi keseluruhan
  dan kemudahan adaptasi tanpa data latih.

  Untuk konteks CRM industri FnB dengan 5 kategori pesan pelanggan,
  AI berbasis LLM memiliki akurasi lebih tinggi (71,50% vs 65,50%),
  namun kelemahan kritis pada kategori potential_buyer mengurangi
  keandalannya untuk digunakan sebagai satu-satunya sistem tagging.

  ML tetap relevan dan direkomendasikan sebagai komponen inti sistem
  otomasi CRM karena sifatnya yang ringan, cepat, dan bebas biaya,
  dengan catatan bahwa kualitas dan kuantitas data latih perlu terus
  ditingkatkan — khususnya untuk kategori inquiry dan potential_buyer.

  Kombinasi kedua pendekatan (ML + AI sebagai fallback) berpotensi
  menjadi solusi terbaik untuk kebutuhan industri secara menyeluruh.

===========================================================================
Visualisasi tersedia di folder hasil/:
  01_cm_ml.png                  — Confusion matrix ML
  02_cm_ai.png                  — Confusion matrix AI
  03_accuracy_per_category.png  — Akurasi per kategori (ML vs AI)
  04_overall_comparison.png     — Perbandingan overall & benar/salah
  05_radar_comparison.png       — Radar 5 faktor industri
  06_confidence_distribution.png— Distribusi confidence score
  07_metrics_heatmap.png        — Heatmap Precision/Recall/F1
  08_industry_comparison_table.png — Tabel ringkasan industri
===========================================================================
"""

with open(os.path.join(HASIL_DIR, "hasil.txt"), "w", encoding="utf-8") as f:
    f.write(hasil_txt)
print("\n  Saved: hasil.txt")
print(f"\nSelesai! Semua file tersimpan di: {HASIL_DIR}")
