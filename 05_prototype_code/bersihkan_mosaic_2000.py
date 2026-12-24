import zipfile
import shutil
import yaml
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import imagehash

ZIP_DIR = Path("roboflow_export")
EXTRACT_DIR = ZIP_DIR / "extracted_projects"
OUT_RAW_DIR = Path("02_dataset_raw/all_data")

QUOTA_PER_CLASS = {
    0: 667,  # Normal
    1: 667,  # Mengantuk (mata sayu dan/atau menguap)
    2: 666   # Microsleep (mata terpejam rapat)
}

CLASS_KEYWORDS = {
    0: ["normal", "awake", "alert", "open", "non-drowsy", "nondrowsy", "active", "focused"],
    1: ["mengantuk", "drowsy", "yawn", "yawning", "droopy", "fatigue", "tired", "sleepy"],
    2: ["microsleep", "sleep", "sleeping", "closed", "asleep", "eyes_closed", "eye_closed"]
}

MIN_LUMINANCE = 12.0
MIN_FACE_BOX_SIZE = 0.18

def map_class_name_to_id(raw_name):
    clean = str(raw_name).lower().strip()
    for target_id, keywords in CLASS_KEYWORDS.items():
        if clean == str(target_id) or any(kw in clean for kw in keywords):
            return target_id
    return None

def extract_all_zips():
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    for idx, zf_path in enumerate(sorted(ZIP_DIR.glob("*.zip")), start=1):
        target_sub = EXTRACT_DIR / f"proj{idx:02d}_{zf_path.stem[:20]}"
        if not target_sub.exists():
            print(f"Mengekstrak {zf_path.name} -> {target_sub.name}...")
            with zipfile.ZipFile(zf_path, "r") as zf:
                zf.extractall(target_sub)

def is_mosaic_or_corrupted(bgr_img):
    """Mendeteksi gambar kolase Mosaic (garis potong lurus) atau tepi padding hitam."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    margin_x, margin_y = int(w * 0.08), int(h * 0.08)
    diff_x = np.mean(np.abs(gray[:, 1:] - gray[:, :-1]), axis=0)[margin_x:-margin_x]
    diff_y = np.mean(np.abs(gray[1:, :] - gray[:-1, :]), axis=1)[margin_y:-margin_y]

    if len(diff_x) > 0 and len(diff_y) > 0:
        med_x = max(float(np.median(diff_x)), 1.0)
        med_y = max(float(np.median(diff_y)), 1.0)
        if np.max(diff_x) > 3.5 * med_x and np.max(diff_x) > 22.0:
            return True
        if np.max(diff_y) > 3.5 * med_y and np.max(diff_y) > 22.0:
            return True

    if np.std(gray[:int(h * 0.12), :]) < 2.0 or np.std(gray[int(h * 0.88):, :]) < 2.0:
        return True

    return False

def collect_clean_single_face_images(hash_threshold=2):
    extract_all_zips()
    seen_hashes = {}
    candidates = []
    rejected_mosaic = 0
    rejected_multibox = 0

    for yaml_path in sorted(EXTRACT_DIR.rglob("data.yaml")):
        proj_dir = yaml_path.parent
        proj_name = proj_dir.name

        with open(yaml_path, "r", encoding="utf-8", errors="ignore") as f:
            cfg = yaml.safe_load(f) or {}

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

                raw_lines = [ln.strip().split() for ln in lbl_path.read_text(errors="ignore").splitlines() if ln.strip()]
                if len(raw_lines) != 1 or len(raw_lines[0]) != 5:
                    rejected_multibox += 1
                    continue

                old_cls = int(float(raw_lines[0][0]))
                new_cls = id_map.get(old_cls)
                x, y, w, h = map(float, raw_lines[0][1:])

                if new_cls is None or w < MIN_FACE_BOX_SIZE or h < MIN_FACE_BOX_SIZE:
                    continue

                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue

                if is_mosaic_or_corrupted(bgr):
                    rejected_mosaic += 1
                    continue

                mean_lum = float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]))
                if mean_lum < MIN_LUMINANCE:
                    continue

                try:
                    with Image.open(img_path) as pil_img:
                        phash = imagehash.phash(pil_img)
                except Exception:
                    continue

                if any(abs(phash - h_val) <= hash_threshold for h_val in seen_hashes.values()):
                    continue
                seen_hashes[f"{proj_name}_{img_path.name}"] = phash

                raw_prefix = img_path.stem.split("_")[0][:8]
                candidates.append({
                    "img_path": img_path,
                    "class_id": new_cls,
                    "mean_luminance": round(mean_lum, 2),
                    "subject_id": f"{proj_name[:6]}{raw_prefix}",
                    "source_project": proj_name,
                    "phash": str(phash),
                    "box": (new_cls, x, y, w, h)
                })

    print(f"Filter selesai -> Ditolak multi-kotak: {rejected_multibox} | Ditolak kolase Mosaic: {rejected_mosaic}")
    return candidates

def rebuild_clean_2000():
    if OUT_RAW_DIR.exists():
        shutil.rmtree(OUT_RAW_DIR)
    (OUT_RAW_DIR / "images").mkdir(parents=True, exist_ok=True)
    (OUT_RAW_DIR / "labels").mkdir(parents=True, exist_ok=True)

    candidates = collect_clean_single_face_images()
    df_all = pd.DataFrame(candidates)
    if df_all.empty:
        raise RuntimeError("Tidak ada citra bersih ditemukan di roboflow_export.")

    selected_rows = []
    for cls_id, quota in QUOTA_PER_CLASS.items():
        df_cls = df_all[df_all["class_id"] == cls_id].sort_values(by="mean_luminance", ascending=True)
        print(f"Kelas {cls_id}: Tersedia {len(df_cls)} citra tunggal bersih | Mengambil {quota} citra paling redup...")
        if len(df_cls) < quota:
            raise ValueError(
                f"Kelas {cls_id} baru memiliki {len(df_cls)} citra tunggal bersih (kurang {quota - len(df_cls)}). "
                f"Tambahkan 1 file ZIP dataset wajah tunggal dari Roboflow Universe ke folder roboflow_export."
            )
        selected_rows.append(df_cls.iloc[:quota])

    df_selected = pd.concat(selected_rows, ignore_index=True)
    doc_records = []

    for idx, row in df_selected.iterrows():
        src_img = Path(row["img_path"])
        new_stem = f"{row['subject_id']}_cls{row['class_id']}_{idx:04d}"
        dst_img = OUT_RAW_DIR / "images" / f"{new_stem}{src_img.suffix.lower()}"
        dst_lbl = OUT_RAW_DIR / "labels" / f"{new_stem}.txt"

        shutil.copy(str(src_img), str(dst_img))
        b = row["box"]
        with open(dst_lbl, "w") as lf:
            lf.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")

        doc_records.append({
            "new_filename": dst_img.name,
            "original_filename": src_img.name,
            "source_project": row["source_project"],
            "class_id": row["class_id"],
            "mean_luminance_LAB": row["mean_luminance"],
            "phash": row["phash"]
        })

    pd.DataFrame(doc_records).to_csv("02_dataset_raw/sumber_dataset_dan_seleksi_2000.csv", index=False)
    print("Selesai! 2.000 citra wajah tunggal bersih (tanpa Mosaic) siap dibagi.")

if __name__ == "__main__":
    rebuild_clean_2000()