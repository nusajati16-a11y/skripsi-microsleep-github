import cv2
import shutil
import yaml
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

IMG_SIZE = (640, 640)
CLIP_LIMIT = 2.0
TILE_GRID = (8, 8)

def apply_clahe_lab(bgr_img):
    clahe = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
    lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_clahe = clahe.apply(l_ch)
    merged = cv2.merge((l_clahe, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), l_ch, l_clahe

def write_yolo_yaml(dataset_dir: Path, yaml_name: str):
    cfg = {
        "path": f"/content/datasets/{dataset_dir.name}",
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 3,
        "names": {0: "Normal", 1: "Mengantuk", 2: "Microsleep"}
    }
    with open(dataset_dir / yaml_name, "w") as f:
        yaml.dump(cfg, f, sort_keys=False)

def build_datasets_and_plot(split_csv_path, out_root="03_dataset_clahe"):
    df = pd.read_csv(split_csv_path)
    base_dir = Path(out_root) / "dataset_baseline"
    clahe_dir = Path(out_root) / "dataset_clahe"

    for subset in ["train", "val", "test"]:
        (base_dir / subset / "images").mkdir(parents=True, exist_ok=True)
        (base_dir / subset / "labels").mkdir(parents=True, exist_ok=True)
        (clahe_dir / subset / "images").mkdir(parents=True, exist_ok=True)
        (clahe_dir / subset / "labels").mkdir(parents=True, exist_ok=True)

    sample_for_plot = None

    for _, row in df.iterrows():
        img_path = Path(row["img_path"])
        lbl_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        subset = row["subset"]

        img = cv2.imread(str(img_path))
        if img is None:
            continue

        if sample_for_plot is None and row["class_id"] == 2 and subset == "test":
            sample_for_plot = img_path

        # 1. Baseline: resize 640x640 tanpa CLAHE
        img_base = cv2.resize(img, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(base_dir / subset / "images" / img_path.name), img_base)
        shutil.copy(str(lbl_path), str(base_dir / subset / "labels" / lbl_path.name))

        # 2. Usulan: CLAHE pada kanal L (LAB) -> resize 640x640
        img_clahe, _, _ = apply_clahe_lab(img)
        img_clahe = cv2.resize(img_clahe, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(clahe_dir / subset / "images" / img_path.name), img_clahe)
        shutil.copy(str(lbl_path), str(clahe_dir / subset / "labels" / lbl_path.name))

    write_yolo_yaml(base_dir, "data_baseline.yaml")
    write_yolo_yaml(clahe_dir, "data_clahe.yaml")

    # Buat grafik perbandingan visual & histogram untuk Bab IV (Subbab 4.1)
    if sample_for_plot:
        fig_path = Path("08_figures_tables/gambar_4_1_perbandingan_clahe.png")
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        raw_bgr = cv2.resize(cv2.imread(str(sample_for_plot)), IMG_SIZE)
        clahe_bgr, lum_before, lum_after = apply_clahe_lab(raw_bgr)

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes[0, 0].imshow(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title("Citra Minim Cahaya (Tanpa CLAHE)")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title("Citra Hasil CLAHE (Clip Limit 2,0; Tile 8x8)")
        axes[0, 1].axis("off")

        axes[1, 0].hist(lum_before.ravel(), bins=256, range=[0, 256], color="gray")
        axes[1, 0].set_title("Histogram Luminansi Sebelum CLAHE")
        axes[1, 0].set_xlabel("Intensitas Piksel (0-255)")
        axes[1, 0].set_ylabel("Frekuensi")

        axes[1, 1].hist(lum_after.ravel(), bins=256, range=[0, 256], color="steelblue")
        axes[1, 1].set_title("Histogram Luminansi Sesudah CLAHE")
        axes[1, 1].set_xlabel("Intensitas Piksel (0-255)")
        axes[1, 1].set_ylabel("Frekuensi")

        plt.tight_layout()
        plt.savefig(fig_path, dpi=300)
        plt.close()
        print(f"Grafik histogram Subbab 4.1 tersimpan di {fig_path}")

    print("Selesai! Dataset Baseline dan Dataset CLAHE siap untuk pelatihan YOLOv11n.")

if __name__ == "__main__":
    build_datasets_and_plot("02_dataset_raw/daftar_pembagian_dataset_70_15_15.csv")