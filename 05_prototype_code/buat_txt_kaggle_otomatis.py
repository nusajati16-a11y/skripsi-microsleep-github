import shutil
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import imagehash

# 1. Konfigurasi Folder & Target Kuota (Total = 2.000 Citra)
KAGGLE_DIR = Path("kaggle_raw")                 # Folder tempat ekstrak dataset Kaggle Anda
OUT_RAW_DIR = Path("02_dataset_raw/all_data")
PREVIEW_DIR = Path("08_figures_tables/preview_anotasi_kaggle")

QUOTA_PER_CLASS = {
    0: 667,  # Normal (mata terbuka jelas & mulut tertutup)
    1: 667,  # Mengantuk (mata sayu dan/atau menguap)
    2: 666   # Microsleep (mata terpejam rapat)
}

MIN_LUMINANCE = 8.0

# Detektor wajah utuh & detektor mata (mendukung pengemudi berkacamata)
face_default = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
face_alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
eye_glasses = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

clahe_helper = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
GAMMA_LUT = np.array([((i / 255.0) ** (1.0 / 1.6)) * 255 for i in range(256)], dtype="uint8")

def parse_class_from_name_and_folder(img_path: Path):
    """Membaca kelas target dari nama file dan nama folder induk."""
    text = f"{img_path.parent.name.lower()} {img_path.stem.lower()}"

    # Prioritaskan kata kunci spesifik sebelum kata umum 'drowsy'
    if any(k in text for k in ["notdrowsy", "non_drowsy", "nondrowsy", "non drowsy", "normal", "awake", "alert", "no_yawn"]):
        return 0
    if any(k in text for k in ["sleepycombination", "microsleep", "eyes_closed", "closed", "asleep"]):
        return 2
    if any(k in text for k in ["yawning", "yawn", "slowblink", "mengantuk", "droopy", "fatigue", "tired"]):
        return 1
    if "drowsy" in text:
        return 1
    return None

def has_drawn_colored_boxes(bgr_img):
    """Mendeteksi apakah gambar grayscale sudah tercetak garis kotak warna (hijau/biru/merah)."""
    b, g, r = cv2.split(bgr_img)
    color_diff = np.maximum(np.maximum(b, g), r) - np.minimum(np.minimum(b, g), r)
    # Jika > 0.3% piksel punya saturasi warna tajam di gambar IR grayscale, berarti ada garis kotak tercetak
    colored_ratio = np.mean(color_diff > 45)
    return colored_ratio > 0.003

def detect_face_and_eye_state(bgr_img):
    """Mendeteksi kotak wajah utuh (dahi-dagu) dan mengecek apakah mata terbuka."""
    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray_enh = clahe_helper.apply(cv2.LUT(gray, GAMMA_LUT))

    pad_y, pad_x = int(h * 0.25), int(w * 0.25)
    padded = cv2.copyMakeBorder(gray_enh, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
    min_dim = (int(w * 0.20), int(h * 0.20))

    faces = face_default.detectMultiScale(padded, scaleFactor=1.05, minNeighbors=3, minSize=min_dim)
    if len(faces) == 0:
        faces = face_alt2.detectMultiScale(padded, scaleFactor=1.05, minNeighbors=3, minSize=min_dim)

    if len(faces) == 0:
        return None, None

    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    fx -= pad_x
    fy -= pad_y

    # Cek keterbukaan mata pada bagian atas wajah (ROI mata)
    ey1 = max(0, int(fy + 0.15 * fh))
    ey2 = min(h, int(fy + 0.55 * fh))
    ex1 = max(0, int(fx + 0.10 * fw))
    ex2 = min(w, int(fx + 0.90 * fw))
    eye_roi = gray_enh[ey1:ey2, ex1:ex2]

    eyes_open_count = 0
    if eye_roi.size > 0:
        eyes = eye_glasses.detectMultiScale(eye_roi, scaleFactor=1.1, minNeighbors=3, minSize=(int(fw * 0.12), int(fh * 0.08)))
        eyes_open_count = len(eyes)

    # Bingkai wajah utuh: perluas ke dahi (+18%) dan dagu (+14%)
    x1 = max(0.0, fx - 0.08 * fw)
    y1 = max(0.0, fy - 0.18 * fh)
    x2 = min(float(w), fx + fw + 0.08 * fw)
    y2 = min(float(h), fy + fh + 0.14 * fh)

    box_w = (x2 - x1) / w
    box_h = (y2 - y1) / h
    x_center = ((x1 + x2) / 2.0) / w
    y_center = ((y1 + y2) / 2.0) / h

    if box_w < 0.18 or box_h < 0.18:
        return None, None

    return (x_center, y_center, box_w, box_h), eyes_open_count

def build_yolo_dataset_from_kaggle():
    if not KAGGLE_DIR.exists():
        raise FileNotFoundError(f"Folder '{KAGGLE_DIR}' tidak ditemukan.")

    all_imgs = sorted(
        list(KAGGLE_DIR.rglob("*.png")) +
        list(KAGGLE_DIR.rglob("*.jpg")) +
        list(KAGGLE_DIR.rglob("*.jpeg"))
    )
    print(f"Memindai {len(all_imgs)} citra di '{KAGGLE_DIR}'...")

    seen_hashes = set()
    candidates = []
    skipped_drawn_box = 0
    skipped_eye_mismatch = 0

    for img_path in all_imgs:
        cls_id = parse_class_from_name_and_folder(img_path)
        if cls_id is None:
            continue

        # Cek duplikat cepat menggunakan pHash
        try:
            with Image.open(img_path) as pil_img:
                phash_str = str(imagehash.phash(pil_img))
        except Exception:
            continue

        if phash_str in seen_hashes:
            continue
        seen_hashes.add(phash_str)

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        # Tolak gambar yang sudah ada garis kotak warna tercetak pada pikselnya
        if has_drawn_colored_boxes(bgr):
            skipped_drawn_box += 1
            continue

        mean_lum = float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]))
        if mean_lum < MIN_LUMINANCE:
            continue

        yolo_box, eyes_open = detect_face_and_eye_state(bgr)
        if yolo_box is None:
            continue

        # Validasi konsistensi mata:
        # - Kelas 0 (Normal): mata harus terdeteksi terbuka (>= 1)
        # - Kelas 2 (Microsleep): mata harus terpejam (0 mata terbuka terdeteksi)
        if cls_id == 0 and eyes_open == 0:
            skipped_eye_mismatch += 1
            continue
        if cls_id == 2 and eyes_open >= 1:
            skipped_eye_mismatch += 1
            continue

        # Ekstrak kode subjek (misal '001' dari '001_glasses_...') agar split per subjek akurat
        subj_code = img_path.stem.split("_")[0][:8]
        candidates.append({
            "img_path": img_path,
            "class_id": cls_id,
            "mean_luminance": round(mean_lum, 2),
            "subject_id": f"kgl{subj_code}",
            "source_name": img_path.name,
            "phash": phash_str,
            "box": yolo_box
        })

    print(f"Dilewati (ada garis kotak tercetak): {skipped_drawn_box} | Dilewati (kondisi mata tidak cocok): {skipped_eye_mismatch}")

    df_all = pd.DataFrame(candidates)
    if df_all.empty:
        raise RuntimeError("Tidak ada citra bersih yang lolos. Pastikan gambar di 'kaggle_raw' adalah foto mentah tanpa garis kotak warna.")

    # Siapkan folder tujuan bersih
    if OUT_RAW_DIR.exists():
        shutil.rmtree(OUT_RAW_DIR)
    (OUT_RAW_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_RAW_DIR / "labels").mkdir(parents=True, exist_ok=True)
    if PREVIEW_DIR.exists():
        shutil.rmtree(PREVIEW_DIR)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    selected_rows = []
    for cls_id, quota in QUOTA_PER_CLASS.items():
        df_cls = df_all[df_all["class_id"] == cls_id].sort_values(by="mean_luminance", ascending=True)
        print(f"Kelas {cls_id}: Tersedia {len(df_cls)} citra valid | Target kuota: {quota}")
        if len(df_cls) < quota:
            raise ValueError(
                f"Kelas {cls_id} baru memiliki {len(df_cls)} citra valid (kurang {quota - len(df_cls)}). "
                f"Tambahkan dataset citra bersih untuk kelas {cls_id} ke folder '{KAGGLE_DIR}'."
            )
        selected_rows.append(df_cls.iloc[:quota])

    df_selected = pd.concat(selected_rows, ignore_index=True)
    doc_records = []
    preview_counts = {0: 0, 1: 0, 2: 0}

    for idx, row in df_selected.iterrows():
        src_img = Path(row["img_path"])
        cls_id = int(row["class_id"])
        new_stem = f"{row['subject_id']}_cls{cls_id}_{idx:04d}"
        dst_img = OUT_RAW_DIR / "images" / f"{new_stem}.jpg"
        dst_lbl = OUT_RAW_DIR / "labels" / f"{new_stem}.txt"

        bgr = cv2.imread(str(src_img))
        cv2.imwrite(str(dst_img), bgr)

        xc, yc, bw, bh = row["box"]
        with open(dst_lbl, "w") as lf:
            lf.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        if preview_counts[cls_id] < 5:
            h_img, w_img = bgr.shape[:2]
            x1, y1 = int((xc - bw / 2) * w_img), int((yc - bh / 2) * h_img)
            x2, y2 = int((xc + bw / 2) * w_img), int((yc + bh / 2) * h_img)
            vis = bgr.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"Kelas {cls_id}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imwrite(str(PREVIEW_DIR / f"cek_{new_stem}.jpg"), vis)
            preview_counts[cls_id] += 1

        doc_records.append({
            "new_filename": dst_img.name,
            "original_filename": row["source_name"],
            "class_id": cls_id,
            "mean_luminance_LAB": row["mean_luminance"],
            "phash": row["phash"]
        })

    pd.DataFrame(doc_records).to_csv("02_dataset_raw/sumber_dataset_dan_seleksi_2000.csv", index=False)
    print(f"Selesai! Tepat {len(doc_records)} citra + file .txt YOLO tersimpan di {OUT_RAW_DIR}")
    print(f"Cek hasil kotak pembatas wajah di folder: {PREVIEW_DIR}")

if __name__ == "__main__":
    build_yolo_dataset_from_kaggle()