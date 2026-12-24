import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Konfigurasi jalur berkas
csv_path = os.path.join("06_experiment_logs", "hasil_prediksi_berpasangan_e1.csv")
out_dir = "08_figures_tables"
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "gambar_4_5_confusion_matrix_e1.png")

if not os.path.exists(csv_path):
    raise FileNotFoundError(f"Berkas tidak ditemukan: {csv_path}")

df = pd.read_csv(csv_path)

# 2. Susun matriks konfusi (Baris = Ground Truth, Kolom = Prediksi)
gt_classes = [0, 1, 2]
gt_names = ["Normal (0)", "Mengantuk (1)", "Microsleep (2)"]
pred_classes = [0, 1, 2, -1]
pred_names = ["Normal\n(0)", "Mengantuk\n(1)", "Microsleep\n(2)", "Tidak\nTerdeteksi"]

def build_cm(y_true, y_pred):
    cm = np.zeros((len(gt_classes), len(pred_classes)), dtype=int)
    for r, gt in enumerate(gt_classes):
        for c, pr in enumerate(pred_classes):
            cm[r, c] = int(((y_true == gt) & (y_pred == pr)).sum())
    if cm[:, -1].sum() == 0:
        return cm[:, :-1], pred_names[:-1]
    return cm, pred_names

cm_base, cols_base = build_cm(df["gt_cls"], df["base_pred_cls"])
cm_clahe, cols_clahe = build_cm(df["gt_cls"], df["clahe_pred_cls"])

# 3. Gambar berdampingan dengan jarak antarpanel lebar (bebas tumpang tindih)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=300)
plt.subplots_adjust(left=0.11, right=0.88, bottom=0.16, top=0.82, wspace=0.42)

panels = [
    (axes[0], cm_base, cols_base, "(a) Tanpa CLAHE (Baseline)", True),
    (axes[1], cm_clahe, cols_clahe, "(b) Dengan CLAHE (Usulan)", False),
]

for ax, cm, col_labels, title, show_ylabel in panels:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100

    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(gt_names)))
    ax.set_xticklabels(col_labels, fontsize=9.5)
    ax.set_yticklabels(gt_names, fontsize=9.5)
    ax.set_xlabel("Kelas Prediksi Model", fontsize=10.5, fontweight="bold", labelpad=8)
    if show_ylabel:
        ax.set_ylabel("Kelas Aktual (Ground Truth)", fontsize=10.5, fontweight="bold", labelpad=8)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_pct[i, j]
            text_color = "white" if pct > 55 else "black"
            ax.text(
                j, i, f"{val}\n({pct:.1f}%)",
                ha="center", va="center", color=text_color, fontsize=9.5, fontweight="bold"
            )

cbar_ax = fig.add_axes([0.90, 0.16, 0.018, 0.66])
fig.colorbar(im, cax=cbar_ax, label="Persentase per Kelas Aktual (%)")
fig.suptitle(
    "Perbandingan Confusion Matrix Pengujian Spasial E1 (N = 600 Citra Uji)",
    fontsize=13, fontweight="bold", y=0.95
)

plt.savefig(out_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"[BERHASIL] Gambar 4.5 baru tersimpan di: {out_path}")