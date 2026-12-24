import shutil
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import imagehash

# 1. Konfigurasi Folder Sumber Kaggle & Tujuan Dataset Bersih
KAGGLE_DIR = Path("kaggle_raw")
OUT_RAW_DIR = Path("02_dataset_raw/all_data")
PREVIEW_DIR = Path("08_figures_tables/preview_anotasi_kaggle")

QUOTA_PER_CLASS = {
    0: 667,  # Normal (notdrowsy)
    1: 667,  # Mengantuk (yawning + slowBlinkWithNodding)
    2: 666   # Microsleep (sleepyCombination)
}

# 2. Pemetaan Nama Folder Kaggle (NTHU-DDD Multi class & dataset serupa)
EXACT_FOLDER_MAP = {
    # Kelas 0: Normal
    "notdrowsy": 0, "non drowsy": 0, "nondrowsy": 0, "non_drowsy": 0,
    "normal": 0, "open": 0, "no_yawn": 0, "noyawn": 0, "awake": 0, "alert": 0,
    # Kelas 1: Mengantuk (menguap dan/atau mata sayu)
    "yawning": 1, "yawn": 1, "slowblinkwithnodding": 1, "slowblink": 1,
    "mengantuk": 1, "drowsy": 1, "droopy": 1, "fatigue": 1, "tired": 1,
    # Kelas 2: Microsleep (mata terpejam rapat)
    "sleepycombination": 2, "microsleep": 2, "closed": 2,
    "sleep": 2, "sleeping": 2, "asleep": 2, "eyes_closed": 2
}

MIN_LUMINANCE = 8.0
FRAME_STEP = 2  # Ambil tiap frame ke-5 agar variasi subjek merata & pemindaian 66rb file cepat

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
clahe_helper = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

def get_class_from_path(img_path: Path):
    """Membaca label kelas dari nama folder induk (prioritas kecocokan persis)."""
    folder_name = img_path.parent.name.lower().strip()
    if folder_name in EXACT_FOLDER_MAP:
        return EXACT_FOLDER_MAP[folder_name]
    for key, cls_id in EXACT_FOLDER_MAP.items():
        if key in folder_name and not (key == "drowsy" and "not" in folder_name):
            return cls_id
    return None

def detect_whole_face_yolo_box(bgr_img):
    """Mendeteksi area wajah utuh (dahi hingga dagu) dengan bantuan CLAHE sementara untuk citra gelap."""
    h, w = bgr_img.shape[:2]
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray_enhanced = clahe_helper.apply(gray)

    pad_y, pad_x = int(h * 0.20), int(w * 0.20)
    padded_gray = cv2.copyMakeBorder(gray_enhanced, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)

    faces = face_cascade.detectMultiScale(
        padded_gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(int(w * 0.22), int(h * 0.22))
    )

    if len(faces) == 0:
        return None

    fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
    fx -= pad_x
    fy -= pad_y

    # Bingkai wajah utuh: perluas sedikit ke dahi (+18%) dan dagu (+12%)
    x1 = max(0.0, fx - 0.08 * fw)
    y1 = max(0.0, fy - 0.18 * fh)
    x2 = min(float(w), fx + fw + 0.08 * fw)
    y2 = min(float(h), fy + fh + 0.12 * fh)

    box_w = (x2 - x1) / w
    box_h = (y2 - y1) / h
    x_center = ((x1 + x2) / 2.0) / w
    y_center = ((y1 + y2) / 2.0) / h

    if box_w < 0.18 or box_h < 0.18:
        return None

    return (x_center, y_center, box_w, box_h)

def process_kaggle_png_to_yolo(hash_threshold=2):
    if not KAGGLE_DIR.exists():
        raise FileNotFoundError(f"Folder '{KAGGLE_DIR}' tidak ditemukan.")

    seen_hashes = {}
    candidates = []
    no_face_count = 0

    all_imgs = sorted(
        list(KAGGLE_DIR.rglob("*.png")) +
        list(KAGGLE_DIR.rglob("*.jpg")) +
        list(KAGGLE_DIR.rglob("*.jpeg"))
    )
    sampled_imgs = all_imgs[::FRAME_STEP]
    print(f"Total file di '{KAGGLE_DIR}': {len(all_imgs)} | Memindai sampel ({len(sampled_imgs)} citra)...")

    for img_path in sampled_imgs:
        cls_id = get_class_from_path(img_path)
        if cls_id is None:
            continue

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue

        mean_lum = float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]))
        if mean_lum < MIN_LUMINANCE:
            continue

        yolo_box = detect_whole_face_yolo_box(bgr)
        if yolo_box is None:
            no_face_count += 1
            continue

        try:
            with Image.open(img_path) as pil_img:
                phash = imagehash.phash(pil_img)
        except Exception:
            continue

        if any(abs(phash - h_val) <= hash_threshold for h_val in seen_hashes.values()):
            continue
        seen_hashes[f"{img_path.parent.name}_{img_path.name}"] = phash

        # Format subject_id tanpa underscore tambahan agar step1_split_data membagi per subjek
        subj_code = img_path.stem.split("_")[0][:8]
        candidates.append({
            "img_path": img_path,
            "class_id": cls_id,
            "mean_luminance": round(mean_lum, 2),
            "subject_id": f"kgl{subj_code}",
            "source_folder": img_path.parent.name,
            "phash": str(phash),
            "box": yolo_box
        })

    print(f"Kandidat valid berwajah utuh: {len(candidates)} | Dilewati (wajah tidak terdeteksi): {no_face_count}")

    df_all = pd.DataFrame(candidates)
    if df_all.empty:
        raise RuntimeError("Tidak ada kandidat valid ditemukan.")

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
        print(f"Kelas {cls_id}: Tersedia {len(df_cls)} citra unik | Target kuota: {quota}")
        if len(df_cls) < quota:
            raise ValueError(
                f"Kelas {cls_id} baru memiliki {len(df_cls)} citra (kurang {quota - len(df_cls)}). "
                f"Ubah FRAME_STEP menjadi 2 atau 3 di baris 33 lalu jalankan ulang."
            )
        selected_rows.append(df_cls.iloc[:quota])

    df_selected = pd.concat(selected_rows, ignore_index=True)
    doc_records = []

    for idx, row in df_selected.iterrows():
        src_img = Path(row["img_path"])
        new_stem = f"{row['subject_id']}_cls{row['class_id']}_{idx:04d}"
        dst_img = OUT_RAW_DIR / "images" / f"{new_stem}.jpg"
        dst_lbl = OUT_RAW_DIR / "labels" / f"{new_stem}.txt"

        bgr = cv2.imread(str(src_img))
        cv2.imwrite(str(dst_img), bgr)

        xc, yc, bw, bh = row["box"]
        with open(dst_lbl, "w") as lf:
            lf.write(f"{row['class_id']} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

        # Simpan 5 pratinjau per kelas untuk verifikasi visual kotak wajah
        if len([r for r in doc_records if r["class_id"] == row["class_id"]]) < 5:
            h_img, w_img = bgr.shape[:2]
            x1 = int((xc - bw / 2) * w_img)
            y1 = int((yc - bh / 2) * h_img)
            x2 = int((xc + bw / 2) * w_img)
            y2 = int((yc + bh / 2) * h_img)
            vis = bgr.copy()
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis, f"Kelas {row['class_id']}", (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imwrite(str(PREVIEW_DIR / f"cek_{new_stem}.jpg"), vis)

        doc_records.append({
            "new_filename": dst_img.name,
            "original_filename": src_img.name,
            "source_folder": row["source_folder"],
            "class_id": row["class_id"],
            "mean_luminance_LAB": row["mean_luminance"],
            "phash": row["phash"]
        })

    pd.DataFrame(doc_records).to_csv("02_dataset_raw/sumber_dataset_dan_seleksi_2000.csv", index=False)
    print(f"Selesai! Tepat 2.000 citra + file label YOLO (.txt) tersimpan di {OUT_RAW_DIR}")
    print(f"Cek contoh kotak pembatas wajah di folder: {PREVIEW_DIR}")

if __name__ == "__main__":
    process_kaggle_png_to_yolo()