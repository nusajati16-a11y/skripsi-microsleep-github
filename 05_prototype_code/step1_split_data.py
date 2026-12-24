import random
from pathlib import Path
from PIL import Image
import imagehash
import pandas as pd

SEED = 42
random.seed(SEED)

TARGET_SPLIT = {
    0: {"train": 467, "val": 100, "test": 100},
    1: {"train": 467, "val": 100, "test": 100},
    2: {"train": 466, "val": 100, "test": 100},
}

RAW_DIR = Path("02_dataset_raw/all_data")

def get_primary_class(label_path):
    with open(label_path, "r") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]
    return int(lines[0].split()[0]) if lines else None

def split_dataset_per_subject():
    img_dir = RAW_DIR / "images"
    lbl_dir = RAW_DIR / "labels"
    valid_records = []

    for img_path in sorted(img_dir.glob("*.*")):
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        cls_id = get_primary_class(lbl_path)
        if cls_id not in TARGET_SPLIT:
            continue

        with Image.open(img_path) as img:
            phash = str(imagehash.phash(img))

        subject_id = img_path.stem.split("_")[0]
        valid_records.append({
            "img_path": str(img_path),
            "class_id": cls_id,
            "subject_id": subject_id,
            "phash": phash
        })

    split_records = []
    for cls_id, quotas in TARGET_SPLIT.items():
        cls_items = [r for r in valid_records if r["class_id"] == cls_id]
        subjects = sorted(list(set(r["subject_id"] for r in cls_items)))
        random.shuffle(subjects)
        subj_order = {s: idx for idx, s in enumerate(subjects)}
        cls_items.sort(key=lambda x: subj_order[x["subject_id"]])

        n_train, n_val, n_test = quotas["train"], quotas["val"], quotas["test"]
        for idx, item in enumerate(cls_items[:n_train + n_val + n_test]):
            if idx < n_train:
                item["subset"] = "train"
            elif idx < n_train + n_val:
                item["subset"] = "val"
            else:
                item["subset"] = "test"
            split_records.append(item)

    df_split = pd.DataFrame(split_records)
    out_csv = Path("02_dataset_raw/daftar_pembagian_dataset_70_15_15.csv")
    df_split.to_csv(out_csv, index=False)
    print(f"Pembagian selesai: {len(df_split)} citra tercatat di {out_csv}")
    print(df_split.groupby(["subset", "class_id"]).size())

if __name__ == "__main__":
    split_dataset_per_subject()