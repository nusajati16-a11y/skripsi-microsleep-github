import argparse
import re
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==============================================================================
# KONFIGURASI EKSPERIMEN 3 (E3) - ANALISIS KESALAHAN VISUAL & KONDISI BATAS
# ==============================================================================
# Alur eksekusi 3 tahap berurutan:
#   1. Ekstrak kasus error & gambar panel Baseline vs CLAHE:
#        python 05_prototype_code/e3.py --stage ekstrak
#   2. Audit visual interaktif (tekan tombol 1-5 per gambar, tersimpan otomatis):
#        python 05_prototype_code/e3.py --stage audit
#   3. Rekap tabel CSV & grafik/montase 300 DPI untuk Bab IV:
#        python 05_prototype_code/e3.py --stage rekap

BASE_DATASET_DIR = Path("03_dataset_clahe/dataset_baseline").resolve()
CLAHE_DATASET_DIR = Path("03_dataset_clahe/dataset_clahe").resolve()

MODEL_BASE_PATH = Path("04_models_weights/best_baseline.pt")
MODEL_CLAHE_PATH = Path("04_models_weights/best_clahe.pt")

OUT_LOG_DIR = Path("06_experiment_logs")
OUT_FIG_DIR = Path("08_figures_tables")
OUT_PANEL_DIR = OUT_FIG_DIR / "e3_error_cases"

E1_PAIRED_CSV = OUT_LOG_DIR / "hasil_prediksi_berpasangan_e1.csv"
AUDIT_CSV = OUT_LOG_DIR / "e3_lembar_audit_kesalahan.csv"

IMG_SIZE = 640
IOU_MATCH = 0.50
CONF_EVAL = 0.25

CLASS_NAMES = {
    -1: "TidakTerdeteksi",
    0: "Normal",
    1: "Mengantuk",
    2: "Microsleep",
}

# Lima kategori penyebab kesalahan sesuai Bab III (Subbab 3.5 & 3.7)
ERROR_CATEGORIES = {
    "K1": "Bayangan ekstrem pada area soket mata",
    "K2": "Penguatan derau (noise amplification) akibat CLAHE",
    "K3": "Kemiripan ekspresi transisi (Mengantuk <-> Microsleep / Normal)",
    "K4": "Posisi kepala miring atau menunduk ekstrem",
    "K5": "Oklusi area mata (kacamata, refleksi lensa, atau objek)",
    "K0": "Lainnya / anomali anotasi dataset",
}


def load_gt_boxes(lbl_path: Path, img_w: int, img_h: int):
    """Membaca kotak ground truth YOLO ternormalisasi menjadi piksel [x1, y1, x2, y2]."""
    gts = []
    if not lbl_path.exists():
        return gts
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = (xc - bw / 2.0) * img_w
            y1 = (yc - bh / 2.0) * img_h
            x2 = (xc + bw / 2.0) * img_w
            y2 = (yc + bh / 2.0) * img_h
            gts.append((cls_id, [x1, y1, x2, y2]))
    return gts


def extract_subset_source(filename: str) -> str:
    """Mengambil prefix sumber proyek (misal 'proj04') dari nama berkas citra uji."""
    m = re.match(r"^(proj\d+)", filename.lower())
    if m:
        return m.group(1)
    return filename.split("_")[0][:12]


def classify_error_type(gt_cls: int, pred_cls: int, is_correct: int, iou: float) -> str:
    """Mengelompokkan jenis kesalahan deteksi per model."""
    if int(is_correct) == 1:
        return "Benar"
    if int(pred_cls) == -1:
        return "FN_Tidak_Terdeteksi"
    if int(pred_cls) == int(gt_cls) and float(iou) < IOU_MATCH:
        return "FN_Lokalisasi_IoU_Rendah"
    gt_name = CLASS_NAMES.get(int(gt_cls), str(gt_cls))
    pred_name = CLASS_NAMES.get(int(pred_cls), str(pred_cls))
    return f"Salah_Kelas_{gt_name}_ke_{pred_name}"


def compute_visual_metrics(bgr: np.ndarray, gt_box):
    """Menghitung metrik kuantitatif luminansi (LAB-L) dan derau (variansi Laplacian)."""
    h, w = bgr.shape[:2]
    lab_l = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)

    lum_global = float(np.mean(lab_l))
    noise_global = float(np.var(lap))

    if gt_box is None:
        return lum_global, lum_global, noise_global, noise_global

    x1 = max(0, min(w - 1, int(round(gt_box[0]))))
    y1 = max(0, min(h - 1, int(round(gt_box[1]))))
    x2 = max(x1 + 1, min(w, int(round(gt_box[2]))))
    y2 = max(y1 + 1, min(h, int(round(gt_box[3]))))

    bw = x2 - x1
    bh = y2 - y1

    # Proksi ROI area soket mata: 18%-52% tinggi kotak wajah GT, 10%-90% lebar kotak wajah GT
    ex1 = max(0, min(w - 1, x1 + int(0.10 * bw)))
    ex2 = max(ex1 + 1, min(w, x1 + int(0.90 * bw)))
    ey1 = max(0, min(h - 1, y1 + int(0.18 * bh)))
    ey2 = max(ey1 + 1, min(h, y1 + int(0.52 * bh)))
    lum_eye = float(np.mean(lab_l[ey1:ey2, ex1:ex2]))

    # Masker area latar belakang kabin di luar kotak wajah untuk mengukur noise amplification CLAHE
    bg_mask = np.ones((h, w), dtype=bool)
    bg_mask[y1:y2, x1:x2] = False
    if np.any(bg_mask):
        noise_bg = float(np.var(lap[bg_mask]))
    else:
        noise_bg = noise_global

    noise_face = float(np.var(lap[y1:y2, x1:x2]))
    return lum_global, lum_eye, noise_bg, noise_face


def suggest_initial_category(row_info: dict) -> str:
    """Memberikan saran awal (heuristik) sebagai pembanding; keputusan akhir wajib audit visual."""
    gt_c = int(row_info["gt_cls"])
    pred_c = int(row_info["clahe_pred_cls"]) if int(row_info["clahe_correct"]) == 0 else int(row_info["base_pred_cls"])
    if row_info["noise_bg_ratio"] >= 2.2 and row_info["status_perbandingan"] == "Broken_by_CLAHE":
        return "K2"
    if row_info["lum_eye_base"] < 45.0:
        return "K1"
    if {gt_c, pred_c} in ({1, 2}, {0, 1}):
        return "K3"
    return "K1"


def predict_top1_box(model, img_path: Path):
    """Mengambil kotak prediksi Top-1 dengan konfigurasi identik terhadap e1.py."""
    res = model.predict(
        str(img_path),
        imgsz=IMG_SIZE,
        conf=CONF_EVAL,
        iou=IOU_MATCH,
        agnostic_nms=True,
        verbose=False,
    )[0]
    if len(res.boxes) == 0:
        return None, -1, 0.0
    confs = res.boxes.conf.cpu().numpy()
    clss = res.boxes.cls.cpu().numpy().astype(int)
    boxes = res.boxes.xyxy.cpu().numpy()
    best_idx = int(np.argmax(confs))
    return boxes[best_idx].tolist(), int(clss[best_idx]), float(confs[best_idx])


def draw_annotated_half(
    bgr: np.ndarray,
    title: str,
    gt_cls: int,
    gt_box,
    pred_box,
    pred_cls: int,
    pred_conf: float,
    is_correct: int,
    lum_eye: float,
    noise_bg: float,
) -> np.ndarray:
    """Merender satu sisi panel (Baseline atau CLAHE) lengkap dengan GT, Prediksi, dan header."""
    canvas = cv2.resize(bgr, (520, 520), interpolation=cv2.INTER_LINEAR)
    h_orig, w_orig = bgr.shape[:2]
    sx = 520.0 / float(w_orig)
    sy = 520.0 / float(h_orig)

    # Kotak Ground Truth (Hijau)
    if gt_box is not None:
        gx1, gy1, gx2, gy2 = int(gt_box[0] * sx), int(gt_box[1] * sy), int(gt_box[2] * sx), int(gt_box[3] * sy)
        cv2.rectangle(canvas, (gx1, gy1), (gx2, gy2), (0, 220, 0), 2)
        cv2.putText(
            canvas,
            f"GT: {CLASS_NAMES.get(gt_cls, gt_cls)}",
            (gx1, max(22, gy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 220, 0),
            2,
        )

    # Kotak Prediksi Top-1 (Biru jika benar, Merah jika salah)
    pred_color = (255, 180, 0) if int(is_correct) == 1 else (0, 0, 255)
    if pred_box is not None:
        px1, py1, px2, py2 = int(pred_box[0] * sx), int(pred_box[1] * sy), int(pred_box[2] * sx), int(pred_box[3] * sy)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), pred_color, 2)
        pred_lbl = f"Pred: {CLASS_NAMES.get(pred_cls, pred_cls)} ({pred_conf:.2f})"
        cv2.putText(
            canvas,
            pred_lbl,
            (px1, min(512, py2 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            pred_color,
            2,
        )
    else:
        cv2.putText(
            canvas,
            "Pred: TIDAK TERDETEKSI (FN)",
            (15, 498),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 0, 255),
            2,
        )

    # Header informasi per sisi
    header = np.zeros((64, 520, 3), dtype=np.uint8)
    status_txt = "BENAR" if int(is_correct) == 1 else "SALAH"
    status_col = (0, 220, 0) if int(is_correct) == 1 else (0, 80, 255)
    cv2.putText(header, f"{title} [{status_txt}]", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2)
    cv2.putText(
        header,
        f"Pred: {CLASS_NAMES.get(pred_cls, pred_cls)} ({pred_conf:.2f}) | LumMata: {lum_eye:.1f} | NoiseBG: {noise_bg:.0f}",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (230, 230, 230),
        1,
    )
    return np.vstack([header, canvas])


def stage_ekstrak(use_model: bool = True):
    """Tahap 1: Mengekstrak seluruh kasus error E1, menghitung metrik sinyal, & membuat panel visual."""
    if not E1_PAIRED_CSV.exists():
        raise FileNotFoundError(
            f"Berkas '{E1_PAIRED_CSV}' tidak ditemukan. Jalankan e1.py terlebih dahulu."
        )

    df_e1 = pd.read_csv(E1_PAIRED_CSV)
    df_err = df_e1[(df_e1["base_correct"] == 0) | (df_e1["clahe_correct"] == 0)].copy()

    if df_err.empty:
        print("Tidak ditemukan kasus kesalahan pada hasil E1.")
        return

    # Pertahankan hasil audit manual sebelumnya bila AUDIT_CSV sudah pernah diisi
    prev_audit = {}
    if AUDIT_CSV.exists():
        df_old = pd.read_csv(AUDIT_CSV, dtype={"kategori_final_peneliti": str, "catatan_visual": str})
        for _, r_old in df_old.iterrows():
            fname_old = str(r_old.get("filename", ""))
            prev_audit[fname_old] = (
                str(r_old.get("kategori_final_peneliti", "")).replace("nan", "").strip(),
                str(r_old.get("catatan_visual", "")).replace("nan", "").strip(),
            )

    model_base = None
    model_clahe = None
    if use_model:
        from ultralytics import YOLO

        if not MODEL_BASE_PATH.exists() or not MODEL_CLAHE_PATH.exists():
            raise FileNotFoundError(
                "Bobot model tidak ditemukan di 04_models_weights/. Jalankan dengan --no-model bila hanya memakai CSV."
            )
        model_base = YOLO(str(MODEL_BASE_PATH))
        model_clahe = YOLO(str(MODEL_CLAHE_PATH))

    OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PANEL_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    print(f"Mengekstrak {len(df_err)} kasus kesalahan dari '{E1_PAIRED_CSV}'...")

    for idx, row in df_err.reset_index(drop=True).iterrows():
        fname = str(row["filename"])
        gt_cls = int(row["gt_cls"])
        base_ok = int(row["base_correct"])
        clahe_ok = int(row["clahe_correct"])

        if base_ok == 1 and clahe_ok == 0:
            status = "Broken_by_CLAHE"
        elif base_ok == 0 and clahe_ok == 1:
            status = "Fixed_by_CLAHE"
        else:
            status = "Both_Wrong"

        base_img_path = BASE_DATASET_DIR / "test/images" / fname
        clahe_img_path = CLAHE_DATASET_DIR / "test/images" / fname
        base_lbl_path = BASE_DATASET_DIR / "test/labels" / f"{Path(fname).stem}.txt"

        bgr_base = cv2.imread(str(base_img_path))
        bgr_clahe = cv2.imread(str(clahe_img_path))
        if bgr_base is None or bgr_clahe is None:
            print(f"[PERINGATAN] Citra '{fname}' tidak ditemukan di folder test Baseline/CLAHE, dilewati.")
            continue

        h_img, w_img = bgr_base.shape[:2]
        gts = load_gt_boxes(base_lbl_path, w_img, h_img)
        gt_box = gts[0][1] if gts else None

        lum_g_b, lum_eye_b, noise_bg_b, noise_face_b = compute_visual_metrics(bgr_base, gt_box)
        lum_g_c, lum_eye_c, noise_bg_c, noise_face_c = compute_visual_metrics(bgr_clahe, gt_box)
        noise_bg_ratio = (noise_bg_c / noise_bg_b) if noise_bg_b > 1e-6 else 1.0
        noise_face_ratio = (noise_face_c / noise_face_b) if noise_face_b > 1e-6 else 1.0

        base_pred_box, clahe_pred_box = None, None
        if model_base is not None and model_clahe is not None:
            base_pred_box, _, _ = predict_top1_box(model_base, base_img_path)
            clahe_pred_box, _, _ = predict_top1_box(model_clahe, clahe_img_path)

        # Render panel berdampingan Baseline (kiri) vs CLAHE (kanan)
        left_panel = draw_annotated_half(
            bgr_base,
            "TANPA CLAHE (Baseline)",
            gt_cls,
            gt_box,
            base_pred_box,
            int(row["base_pred_cls"]),
            float(row["base_conf"]),
            base_ok,
            lum_eye_b,
            noise_bg_b,
        )
        right_panel = draw_annotated_half(
            bgr_clahe,
            "DENGAN CLAHE (Usulan)",
            gt_cls,
            gt_box,
            clahe_pred_box,
            int(row["clahe_pred_cls"]),
            float(row["clahe_conf"]),
            clahe_ok,
            lum_eye_c,
            noise_bg_c,
        )
        divider = np.full((left_panel.shape[0], 6, 3), 255, dtype=np.uint8)
        combined = np.hstack([left_panel, divider, right_panel])

        banner = np.zeros((44, combined.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            banner,
            f"Kasus #{idx + 1:03d} | {fname} | GT: {CLASS_NAMES.get(gt_cls, gt_cls)} | Status: {status} | Rasio NoiseBG: {noise_bg_ratio:.2f}x",
            (12, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (0, 255, 255),
            1,
        )
        final_panel = np.vstack([banner, combined])

        status_dir = OUT_PANEL_DIR / status
        status_dir.mkdir(parents=True, exist_ok=True)
        panel_path = status_dir / f"{idx + 1:03d}_{Path(fname).stem}.jpg"
        cv2.imwrite(str(panel_path), final_panel)

        rec = {
            "case_id": idx + 1,
            "filename": fname,
            "subset_source": extract_subset_source(fname),
            "status_perbandingan": status,
            "gt_cls": gt_cls,
            "gt_label": CLASS_NAMES.get(gt_cls, str(gt_cls)),
            "base_correct": base_ok,
            "base_pred_cls": int(row["base_pred_cls"]),
            "base_pred_label": CLASS_NAMES.get(int(row["base_pred_cls"]), str(row["base_pred_cls"])),
            "base_conf": round(float(row["base_conf"]), 4),
            "base_iou": round(float(row["base_iou"]), 4),
            "tipe_error_base": classify_error_type(gt_cls, int(row["base_pred_cls"]), base_ok, float(row["base_iou"])),
            "clahe_correct": clahe_ok,
            "clahe_pred_cls": int(row["clahe_pred_cls"]),
            "clahe_pred_label": CLASS_NAMES.get(int(row["clahe_pred_cls"]), str(row["clahe_pred_cls"])),
            "clahe_conf": round(float(row["clahe_conf"]), 4),
            "clahe_iou": round(float(row["clahe_iou"]), 4),
            "tipe_error_clahe": classify_error_type(gt_cls, int(row["clahe_pred_cls"]), clahe_ok, float(row["clahe_iou"])),
            "lum_global_base": round(lum_g_b, 2),
            "lum_global_clahe": round(lum_g_c, 2),
            "lum_eye_base": round(lum_eye_b, 2),
            "lum_eye_clahe": round(lum_eye_c, 2),
            "noise_bg_base": round(noise_bg_b, 2),
            "noise_bg_clahe": round(noise_bg_c, 2),
            "noise_bg_ratio": round(noise_bg_ratio, 3),
            "noise_face_ratio": round(noise_face_ratio, 3),
            "panel_path": panel_path.as_posix(),
        }
        rec["saran_kategori_awal"] = suggest_initial_category(rec)
        prev_cat, prev_note = prev_audit.get(fname, ("", ""))
        rec["kategori_final_peneliti"] = prev_cat
        rec["catatan_visual"] = prev_note
        rows.append(rec)

    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(AUDIT_CSV, index=False)

    print("\n=== EKSTRAKSI E3 SELESAI ===")
    print(df_audit["status_perbandingan"].value_counts().to_string())
    print(f"\nLembar kerja audit tersimpan di : {AUDIT_CSV}")
    print(f"Panel perbandingan tersimpan di : {OUT_PANEL_DIR}")
    print("Langkah selanjutnya: jalankan 'python 05_prototype_code/e3.py --stage audit' untuk pelabelan cepat 5 kategori.")


def stage_audit(restart: bool = False):
    """Tahap 2: Mode audit visual interaktif untuk mengisi kategori K1-K5 (tersimpan otomatis)."""
    if not AUDIT_CSV.exists():
        raise FileNotFoundError(
            f"Berkas '{AUDIT_CSV}' belum ada. Jalankan '--stage ekstrak' terlebih dahulu."
        )

    df = pd.read_csv(AUDIT_CSV, dtype={"kategori_final_peneliti": str, "catatan_visual": str})
    df["kategori_final_peneliti"] = df["kategori_final_peneliti"].fillna("").astype(str)
    df["catatan_visual"] = df["catatan_visual"].fillna("").astype(str)

    if restart:
        idx = 0
    else:
        empty_indices = df.index[df["kategori_final_peneliti"].str.strip() == ""].tolist()
        if not empty_indices:
            print("Seluruh kasus pada lembar audit sudah terisi! Gunakan '--restart' untuk meninjau ulang atau langsung '--stage rekap'.")
            return
        idx = empty_indices[0]

    total = len(df)
    print("=== MODE AUDIT VISUAL E3 ===")
    print("Tekan tombol angka pada jendela gambar untuk menetapkan kategori:")
    for code, desc in ERROR_CATEGORIES.items():
        print(f"  [{code[-1]}] {code} -> {desc}")
    print("  [b] Mundur 1 gambar | [s] Lewati | [q] Simpan & keluar\n")

    win_name = "Eksperimen E3 - Audit Visual Kesalahan (Tekan 1-5, 0, b, s, q)"

    while 0 <= idx < total:
        row = df.iloc[idx]
        panel_path = Path(str(row["panel_path"]))
        if not panel_path.exists():
            print(f"[PERINGATAN] Panel '{panel_path}' tidak ditemukan, dilewati.")
            idx += 1
            continue

        img = cv2.imread(str(panel_path))
        footer = np.zeros((135, img.shape[1], 3), dtype=np.uint8)
        cur_cat = row["kategori_final_peneliti"].strip() or "BELUM DIISI"
        saran = row["saran_kategori_awal"]

        cv2.putText(
            footer,
            f"Progres: {idx + 1}/{total} | Kategori saat ini: {cur_cat} | Saran heuristik: {saran}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
        )
        cv2.putText(
            footer,
            "[1] K1: Bayangan ekstrem mata   [2] K2: Noise amplification CLAHE   [3] K3: Transisi ekspresi",
            (12, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            footer,
            "[4] K4: Pose kepala ekstrem     [5] K5: Oklusi mata (kacamata)      [0] K0: Lainnya / Anomali",
            (12, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            footer,
            "Kontrol: [b] Mundur | [s] Lewati | [q] Simpan & Keluar",
            (12, 116),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (160, 255, 160),
            1,
        )

        view = np.vstack([img, footer])
        cv2.imshow(win_name, view)
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == ord("b"):
            idx = max(0, idx - 1)
        elif key == ord("s"):
            idx += 1
        elif chr(key) in {"0", "1", "2", "3", "4", "5"}:
            chosen = f"K{chr(key)}"
            df.at[idx, "kategori_final_peneliti"] = chosen
            df.to_csv(AUDIT_CSV, index=False)
            print(f"[{idx + 1:03d}/{total}] {row['filename']} ({row['status_perbandingan']}) -> {chosen}")
            idx += 1

    cv2.destroyAllWindows()
    df.to_csv(AUDIT_CSV, index=False)
    done_cnt = int((df["kategori_final_peneliti"].str.strip() != "").sum())
    print(f"\nProgres tersimpan di '{AUDIT_CSV}': {done_cnt}/{total} kasus sudah teraudit.")
    if done_cnt == total:
        print("Seluruh kasus selesai diaudit! Jalankan 'python 05_prototype_code/e3.py --stage rekap'.")


def stage_rekap():
    """Tahap 3: Menghasilkan tabel rekapitulasi CSV dan grafik/montase 300 DPI siap-tempel Bab IV."""
    if not AUDIT_CSV.exists():
        raise FileNotFoundError(
            f"Berkas '{AUDIT_CSV}' belum ada. Jalankan '--stage ekstrak' dan '--stage audit' terlebih dahulu."
        )

    df = pd.read_csv(AUDIT_CSV, dtype={"kategori_final_peneliti": str, "catatan_visual": str})
    df["kategori_final_peneliti"] = df["kategori_final_peneliti"].fillna("").str.strip().str.upper()

    # 1. Rekap Pola Tertukar Kelas (Confusion Pairs) untuk Baseline vs CLAHE
    pair_rows = []
    for model_tag, ok_col, pred_col in [
        ("Tanpa CLAHE (Baseline)", "base_correct", "base_pred_label"),
        ("Dengan CLAHE (Usulan)", "clahe_correct", "clahe_pred_label"),
    ]:
        sub_err = df[df[ok_col] == 0]
        grouped = sub_err.groupby(["gt_label", pred_col]).size().reset_index(name="Jumlah_Kasus")
        for _, g_row in grouped.iterrows():
            pair_rows.append({
                "Model": model_tag,
                "Ground_Truth": g_row["gt_label"],
                "Prediksi_Salah": g_row[pred_col],
                "Jumlah_Kasus": int(g_row["Jumlah_Kasus"]),
            })
    df_pairs = pd.DataFrame(pair_rows).sort_values(
        by=["Model", "Jumlah_Kasus"], ascending=[True, False]
    )
    pairs_csv = OUT_LOG_DIR / "ringkasan_e3_pola_tertukar.csv"
    df_pairs.to_csv(pairs_csv, index=False)

    # 2. Rekap Metrik Sinyal (Luminansi & Penguatan Derau CLAHE) per Status Perbandingan
    df_signal = (
        df.groupby("status_perbandingan", as_index=False)
        .agg(
            Jumlah_Kasus=("filename", "count"),
            Lum_Global_Base_Mean=("lum_global_base", "mean"),
            Lum_Global_CLAHE_Mean=("lum_global_clahe", "mean"),
            Lum_Mata_Base_Mean=("lum_eye_base", "mean"),
            Lum_Mata_CLAHE_Mean=("lum_eye_clahe", "mean"),
            Noise_BG_Base_Mean=("noise_bg_base", "mean"),
            Noise_BG_CLAHE_Mean=("noise_bg_clahe", "mean"),
            Rasio_Noise_BG_Mean=("noise_bg_ratio", "mean"),
        )
        .round(3)
    )
    signal_csv = OUT_LOG_DIR / "ringkasan_e3_sinyal_per_status.csv"
    df_signal.to_csv(signal_csv, index=False)

    # 3. Rekap Distribusi 5 Kategori Penyebab Kesalahan (hanya dari hasil audit final peneliti)
    n_unfilled = int((df["kategori_final_peneliti"] == "").sum())
    if n_unfilled > 0:
        print(f"[PERINGATAN] Masih ada {n_unfilled}/{len(df)} kasus yang kolom 'kategori_final_peneliti'-nya kosong.")
        print("Selesaikan audit visual lewat '--stage audit' (atau isi di Excel) agar rekap 5 kategori lengkap.")
        print(f"Rekap pola tertukar tersimpan di : {pairs_csv}")
        print(f"Rekap metrik sinyal tersimpan di : {signal_csv}")
        return

    # Fokus kondisi batas CLAHE: kasus yang gagal saat CLAHE aktif (Broken_by_CLAHE + Both_Wrong)
    df_clahe_fail = df[df["clahe_correct"] == 0].copy()
    n_all_err = len(df)
    n_clahe_fail = len(df_clahe_fail)

    cat_rows = []
    for code, desc in ERROR_CATEGORIES.items():
        sub_all = df[df["kategori_final_peneliti"] == code]
        sub_fail_c = df_clahe_fail[df_clahe_fail["kategori_final_peneliti"] == code]
        cnt_broken = int((sub_all["status_perbandingan"] == "Broken_by_CLAHE").sum())
        cnt_both = int((sub_all["status_perbandingan"] == "Both_Wrong").sum())
        cnt_fixed = int((sub_all["status_perbandingan"] == "Fixed_by_CLAHE").sum())
        cnt_fail_c = len(sub_fail_c)

        if len(sub_all) == 0 and code == "K0":
            continue

        cat_rows.append({
            "Kode": code,
            "Kategori_Penyebab_Kesalahan": desc,
            "Gagal_Akibat_CLAHE_Broken": cnt_broken,
            "Gagal_Kedua_Model_BothWrong": cnt_both,
            "Total_Gagal_CLAHE": cnt_fail_c,
            "Persen_Dari_Gagal_CLAHE": round((cnt_fail_c / n_clahe_fail * 100.0) if n_clahe_fail > 0 else 0.0, 2),
            "Diperbaiki_CLAHE_Fixed": cnt_fixed,
            "Total_Semua_Kasus_E3": len(sub_all),
            "Persen_Dari_Semua_E3": round((len(sub_all) / n_all_err * 100.0) if n_all_err > 0 else 0.0, 2),
            "GT_Normal": int((sub_fail_c["gt_cls"] == 0).sum()),
            "GT_Mengantuk": int((sub_fail_c["gt_cls"] == 1).sum()),
            "GT_Microsleep": int((sub_fail_c["gt_cls"] == 2).sum()),
        })

    df_cat = pd.DataFrame(cat_rows)
    cat_csv = OUT_LOG_DIR / "ringkasan_e3_kategori_kesalahan.csv"
    df_cat.to_csv(cat_csv, index=False)

    # 4. Grafik Batang Horizontal Distribusi 5 Kategori Kesalahan (300 DPI untuk Bab IV)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_df = df_cat.sort_values("Total_Gagal_CLAHE", ascending=True)
    y_labels = [f"{r['Kode']}: {r['Kategori_Penyebab_Kesalahan']}" for _, r in plot_df.iterrows()]
    y_pos = np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.barh(y_pos, plot_df["Gagal_Akibat_CLAHE_Broken"], color="#d9534f", label="Gagal akibat CLAHE (Broken by CLAHE)")
    ax.barh(
        y_pos,
        plot_df["Gagal_Kedua_Model_BothWrong"],
        left=plot_df["Gagal_Akibat_CLAHE_Broken"],
        color="#f0ad4e",
        label="Gagal pada kedua model (Both Wrong)",
    )

    for idx_bar, (_, r) in enumerate(plot_df.iterrows()):
        tot_v = int(r["Total_Gagal_CLAHE"])
        pct_v = float(r["Persen_Dari_Gagal_CLAHE"])
        ax.text(tot_v + 0.3, idx_bar, f"{tot_v} ({pct_v:.1f}%)", va="center", fontsize=9, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlabel("Jumlah Citra Uji Gagal pada Skenario CLAHE", fontsize=10, fontweight="bold")
    ax.set_title("Distribusi Kategori Penyebab Kesalahan Visual pada Kondisi Batas CLAHE (Eksperimen E3)", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(5, int(plot_df["Total_Gagal_CLAHE"].max()) * 1.25))
    ax.grid(axis="x", linestyle="--", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    chart_path = OUT_FIG_DIR / "e3_grafik_distribusi_kesalahan.png"
    fig.savefig(chart_path, dpi=300)
    plt.close(fig)

    # 5. Montase Perwakilan Visual (1 contoh representatif per kategori K1-K5)
    sample_items = []
    for code in ["K1", "K2", "K3", "K4", "K5"]:
        sub = df_clahe_fail[df_clahe_fail["kategori_final_peneliti"] == code]
        if sub.empty:
            sub = df[df["kategori_final_peneliti"] == code]
        if not sub.empty:
            sub_pref = sub[sub["status_perbandingan"] == "Broken_by_CLAHE"]
            pick = sub_pref.iloc[0] if not sub_pref.empty else sub.iloc[0]
            p_file = Path(str(pick["panel_path"]))
            if p_file.exists():
                sample_items.append((code, ERROR_CATEGORIES[code], pick["filename"], p_file))

    montage_path = OUT_FIG_DIR / "e3_montase_contoh_5_kategori.png"
    if sample_items:
        n_items = len(sample_items)
        fig_m, axes = plt.subplots(n_items, 1, figsize=(11.0, 4.4 * n_items), dpi=220)
        if n_items == 1:
            axes = [axes]
        for ax_m, (code, desc, fname, p_file) in zip(axes, sample_items):
            rgb = cv2.cvtColor(cv2.imread(str(p_file)), cv2.COLOR_BGR2RGB)
            ax_m.imshow(rgb)
            ax_m.set_title(f"{code} — {desc} (Contoh: {fname})", fontsize=10.5, fontweight="bold", pad=6)
            ax_m.axis("off")
        plt.tight_layout()
        fig_m.savefig(montage_path, dpi=220)
        plt.close(fig_m)

    print("\n=== RINGKASAN EKSPERIMEN E3: 5 KATEGORI PENYEBAB KESALAHAN ===")
    print(df_cat.to_string(index=False))
    print("\n=== POLA TERTUKAR KELAS (BASELINE vs CLAHE) ===")
    print(df_pairs.to_string(index=False))
    print("\nBerkas keluaran E3 untuk Bab IV:")
    print(f"- {cat_csv}")
    print(f"- {pairs_csv}")
    print(f"- {signal_csv}")
    print(f"- {chart_path}")
    if sample_items:
        print(f"- {montage_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Eksperimen E3: Analisis Kesalahan Visual (Visual Error Analysis) & Kondisi Batas CLAHE"
    )
    parser.add_argument(
        "--stage",
        choices=["ekstrak", "audit", "rekap"],
        default="ekstrak",
        help="Tahap E3: 'ekstrak' (buat panel & CSV), 'audit' (pelabelan K1-K5), atau 'rekap' (tabel & grafik Bab IV).",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Hanya untuk tahap ekstrak: lewati inferensi ulang kotak prediksi bila bobot .pt tidak tersedia.",
    )
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Hanya untuk tahap audit: mulai peninjauan dari kasus ke-1 meskipun sudah terisi.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.stage == "ekstrak":
        stage_ekstrak(use_model=not args.no_model)
    elif args.stage == "audit":
        stage_audit(restart=args.restart)
    elif args.stage == "rekap":
        stage_rekap()


if __name__ == "__main__":
    main()