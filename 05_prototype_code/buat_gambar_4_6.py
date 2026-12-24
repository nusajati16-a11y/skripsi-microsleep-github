import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Konfigurasi jalur berkas
csv_path = os.path.join("06_experiment_logs", "e3_lembar_audit_kesalahan.csv")
out_dir = "08_figures_tables"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "e3_grafik_distribusi_kesalahan.png")

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Berkas tidak ditemukan: {csv_path}")

df = pd.read_csv(csv_path)

# 2. Rekap jumlah kasus per kategori (K1-K5 dan K0) dan status perbandingan
kode_list = ["K1", "K2", "K3", "K4", "K5", "K0"]
label_list = [
    "K1: Bayangan Ekstrem\nArea Soket Mata",
    "K2: Penguatan Derau\n(Noise) CLAHE",
    "K3: Kemiripan Ekspresi\nTransisi (Sayu/Pejam)",
    "K4: Posisi Kepala\nMiring / Menunduk",
    "K5: Oklusi Area Mata\n(Kacamata / Refleksi)",
    "K0: Anomali Kualitas &\nAnotasi Dataset",
]

broken = np.array([
    int(((df["kategori_final_peneliti"] == k) & (df["status_perbandingan"] == "Broken_by_CLAHE")).sum())
    for k in kode_list
])
both_wrong = np.array([
    int(((df["kategori_final_peneliti"] == k) & (df["status_perbandingan"] == "Both_Wrong")).sum())
    for k in kode_list
])
fixed = np.array([
    int(((df["kategori_final_peneliti"] == k) & (df["status_perbandingan"] == "Fixed_by_CLAHE")).sum())
    for k in kode_list
])
totals = broken + both_wrong + fixed
n_all = int(totals.sum())

# 3. Buat grafik batang horizontal bertumpuk (Stacked Horizontal Bar) 300 DPI
fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
y = np.arange(len(label_list))
h = 0.58

ax.barh(y, broken, height=h, color="#d95f02", label=f"Broken by CLAHE (n = {broken.sum()})")
ax.barh(y, both_wrong, left=broken, height=h, color="#7570b3", label=f"Both Wrong (n = {both_wrong.sum()})")
ax.barh(y, fixed, left=broken + both_wrong, height=h, color="#1b9e77", label=f"Fixed by CLAHE (n = {fixed.sum()})")

ax.set_yticks(y)
ax.set_yticklabels(label_list, fontsize=9.5)
ax.invert_yaxis()
ax.set_xlabel("Jumlah Citra Uji (Kasus Audit)", fontsize=10.5, fontweight="bold", labelpad=8)
ax.set_xlim(0, max(totals) + 12)
ax.grid(axis="x", linestyle="--", alpha=0.45)
ax.set_axisbelow(True)

for idx, tot in enumerate(totals):
    pct = (tot / n_all * 100) if n_all > 0 else 0.0
    ax.text(
        tot + 0.8, y[idx], f"{tot} kasus ({pct:.2f}%)",
        va="center", ha="left", fontsize=9.5, fontweight="bold", color="#222222"
    )

ax.set_title(
    f"Distribusi Kategori Kesalahan Visual dan Kondisi Batas CLAHE\n(Eksperimen E3, N = {n_all} Kasus Audit)",
    fontsize=12, fontweight="bold", pad=14
)
ax.legend(loc="lower right", frameon=True, fontsize=9.5)

plt.tight_layout()
plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"[BERHASIL] Gambar 4.6 baru tersimpan di: {out_path}")