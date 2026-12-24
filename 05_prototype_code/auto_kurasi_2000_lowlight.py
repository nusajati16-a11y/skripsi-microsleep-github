import zipfile
import shutil
import yaml
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import imagehash

# 1. Konfigurasi Folder dan Kuota Kelas (Total = 2.000 Citra)
ZIP_DIR = Path("roboflow_export")
EXTRACT_DIR = ZIP_DIR / "extracted_projects"
OUT_RAW_DIR = Path("02_dataset_raw/all_data")

QUOTA_PER_CLASS = {
    0: 667,  # Normal
    1: 667,  # Mengantuk (mata sayu dan/atau menguap)
    2: 666   # Microsleep (mata terpejam rapat)
}

# 2. Kamus Pemetaan Nama Kelas Otomatis dari Berbagai Dataset Publik
CLASS_KEYWORDS = {
    0: ["normal", "awake", "alert", "open", "non-drowsy", "nondrowsy", "active", "focused"],
    1: ["mengantuk", "drowsy", "yawn", "yawning", "droopy", "fatigue", "tired", "sleepy"],
    2: ["microsleep", "sleep", "sleeping", "closed", "asleep", "eyes_closed", "eye_closed"]
}

# Batas kecerahan (0-255): hindari foto rusak hitam pekat (<12) dan utamakan citra redup
MIN_LUMINANCE = 12.0
MIN_FACE_BOX_SIZE = 0.15  # Filter agar hanya mengambil bounding box wajah utuh (bukan potongan mata kecil)

def map_class_name_to_id(raw_name):
    clean = str(raw_name).lower().strip()
    for target_id, keywords in CLASS_KEYWORDS.items():
        for kw in keywords:
            if kw == clean or kw in clean:
                return target_id
    return None

def extract_all_zips():
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    zip_files = list(ZIP_DIR.glob("*.zip"))
    if not zip_files:
        print(f"Tidak ditemukan file .zip di {ZIP_DIR}. Mengecek folder yang sudah diekstrak...")
        return

    for idx, zf_path in enumerate(zip_files, start=1):
        target_sub = EXTRACT_DIR / f"proj{idx:02d}_{zf_path.stem[:20]}"
        if not target_sub.exists():
            print(f"Mengekstrak {zf_path.name} -> {target_sub.name}...")
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(target_sub)

def collect_and_score_candidates(hash_threshold=2):
    extract_all_zips()
    search_root = EXTRACT_DIR if EXTRACT_DIR.exists() and any(EXTRACT_DIR.iterdir()) else ZIP_DIR

    seen_hashes = {}
    candidates = []

    for yaml_path in sorted(search_root.rglob("data.yaml")):
        proj_dir = yaml_path.parent
        proj_name = proj_dir.name

        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        names = cfg.get("names", [])
        if isinstance(names, dict):
            id_map = {int(k): map_class_name_to_id(v) for k, v in names.items()}
        else:
            id_map = {i: map_class_name_to_id(v) for i, v in enumerate(names)}

        for subset in ["train", "valid", "test"]:
            img_dir = proj_dir / subset / "images"
            lbl_dir = proj_dir / subset / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue

            for img_path in sorted(img_dir.glob("*.*")):
                if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                    continue
                lbl_path = lbl_dir / f"{img_path.stem}.txt"
                if not lbl_path.exists():
                    continue

                # Baca dan saring kotak pembatas wajah utuh
                valid_boxes = []
                with open(lbl_path, "r") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            old_cls = int(parts[0])
                            new_cls = id_map.get(old_cls)
                            x, y, w, h = map(float, parts[1:])
                            if new_cls is not None and w >= MIN_FACE_BOX_SIZE and h >= MIN_FACE_BOX_SIZE:
                                valid_boxes.append((new_cls, x, y, w, h))

                if not valid_boxes:
                    continue

                primary_cls = valid_boxes[0][0]

                # Cek duplikat dengan imagehash (pHash)
                try:
                    with Image.open(img_path) as pil_img:
                        phash = imagehash.phash(pil_img)
                except Exception:
                    continue

                if any(abs(phash - h_val) <= hash_threshold for h_val in seen_hashes.values()):
                    continue
                seen_hashes[img_path.name] = phash

                # Hitung tingkat keredupan pada kanal Luminansi (LAB)
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
                mean_lum = float(np.mean(lab[:, :, 0]))
                if mean_lum < MIN_LUMINANCE:
                    continue

                # Buat kode subjek dari nama proyek + awalan nama berkas
                raw_prefix = img_path.stem.split("_")[0][:8]
                subject_id = f"{proj_name[:6]}{raw_prefix}"

                candidates.append({
                    "img_path": img_path,
                    "class_id": primary_cls,
                    "mean_luminance": round(mean_lum, 2),
                    "subject_id": subject_id,
                    "source_project": proj_name,
                    "phash": str(phash),
                    "boxes": valid_boxes
                })

    return candidates

def select_2000_darkest_and_save():
    (OUT_RAW_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_RAW_DIR / "labels").mkdir(parents=True, exist_ok=True)

    candidates = collect_and_score_candidates()
    df_all = pd.DataFrame(candidates)
    if df_all.empty:
        raise RuntimeError("Tidak ada citra yang cocok. Pastikan file ZIP YOLOv11 sudah ada di folder roboflow_export.")

    selected_rows = []
    for cls_id, quota in QUOTA_PER_CLASS.items():
        df_cls = df_all[df_all["class_id"] == cls_id].sort_values(by="mean_luminance", ascending=True)
        print(f"Kelas {cls_id}: Tersedia {len(df_cls)} citra unik | Mengambil {quota} citra paling redup...")
        if len(df_cls) < quota:
            raise ValueError(
                f"Kelas {cls_id} baru memiliki {len(df_cls)} citra (kurang {quota - len(df_cls)} citra). "
                f"Tambahkan 1 file ZIP dataset lagi ke folder roboflow_export."
            )
        selected_rows.append(df_cls.iloc[:quota])

    df_selected = pd.concat(selected_rows, ignore_index=True)

    # Salin 2.000 citra terpilih dan tulis label standar (0, 1, 2)
    doc_records = []
    for idx, row in df_selected.iterrows():
        src_img = Path(row["img_path"])
        new_stem = f"{row['subject_id']}_cls{row['class_id']}_{idx:04d}"
        dst_img = OUT_RAW_DIR / "images" / f"{new_stem}{src_img.suffix.lower()}"
        dst_lbl = OUT_RAW_DIR / "labels" / f"{new_stem}.txt"

        shutil.copy(str(src_img), str(dst_img))
        with open(dst_lbl, "w") as lf:
            for b in row["boxes"]:
                lf.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

        doc_records.append({
            "new_filename": dst_img.name,
            "original_filename": src_img.name,
            "source_project": row["source_project"],
            "class_id": row["class_id"],
            "mean_luminance_LAB": row["mean_luminance"],
            "phash": row["phash"]
        })

    doc_csv = Path("02_dataset_raw/sumber_dataset_dan_seleksi_2000.csv")
    pd.DataFrame(doc_records).to_csv(doc_csv, index=False)
    print(f"Selesai! Tepat {len(doc_records)} citra low-light tersimpan di {OUT_RAW_DIR}")
    print(f"Bukti dokumentasi sumber dataset tersimpan di {doc_csv}")

if __name__ == "__main__":
    select_2000_darkest_and_save()