import math
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.stats import binomtest
from ultralytics import YOLO

# 1. Konfigurasi Folder & Bobot Model
BASE_DATASET_DIR = Path("03_dataset_clahe/dataset_baseline").resolve()
CLAHE_DATASET_DIR = Path("03_dataset_clahe/dataset_clahe").resolve()

MODEL_BASE_PATH = Path("04_models_weights/best_baseline.pt")
MODEL_CLAHE_PATH = Path("04_models_weights/best_clahe.pt")

OUT_LOG_DIR = Path("06_experiment_logs")
OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "Normal",
    1: "Mengantuk",
    2: "Microsleep"
}

IMG_SIZE = 640
IOU_MATCH = 0.50
CONF_EVAL = 0.25


def create_local_yaml(dataset_dir: Path, yaml_filename: str) -> Path:
    """Membuat berkas YAML lokal agar model.val() berjalan konsisten di mesin lokal."""
    yaml_path = OUT_LOG_DIR / yaml_filename
    cfg = {
        "path": dataset_dir.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 3,
        "names": CLASS_NAMES
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return yaml_path


def compute_iou(box_a, box_b) -> float:
    """Menghitung Intersection over Union (IoU) dua kotak [x1, y1, x2, y2]."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union_area = area_a + area_b - inter_area

    return (inter_area / union_area) if union_area > 0.0 else 0.0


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


def evaluate_paired_test_set(model: YOLO, test_img_dir: Path, test_lbl_dir: Path):
    """Evaluasi berpasangan ketat Top-1 single-box per citra uji pada ambang IoU >= 0.50."""
    records = {}
    img_files = sorted(
        [p for p in test_img_dir.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png"]]
    )

    for img_path in img_files:
        lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        h_img, w_img = bgr.shape[:2]
        gts = load_gt_boxes(lbl_path, w_img, h_img)
        if not gts:
            continue

        primary_gt_cls = gts[0][0]
        # agnostic_nms=True menekan kotak bertumpuk lintas kelas pada wajah yang sama
        res = model.predict(
            str(img_path),
            imgsz=IMG_SIZE,
            conf=CONF_EVAL,
            iou=IOU_MATCH,
            agnostic_nms=True,
            verbose=False
        )[0]

        is_correct = 0
        best_iou = 0.0
        top_pred_cls = -1
        top_conf = 0.0

        if len(res.boxes) > 0:
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            boxes = res.boxes.xyxy.cpu().numpy()

            best_idx = int(np.argmax(confs))
            top_pred_cls = int(clss[best_idx])
            top_conf = float(confs[best_idx])
            top_box = boxes[best_idx]

            # Evaluasi langsung kotak prediksi teratas (Top-1) terhadap ground truth
            for gt_cls, gt_box in gts:
                iou_val = compute_iou(top_box, gt_box)
                if iou_val > best_iou:
                    best_iou = iou_val
                if top_pred_cls == int(gt_cls) and iou_val >= IOU_MATCH:
                    is_correct = 1

        records[img_path.name] = {
            "gt_cls": primary_gt_cls,
            "correct": is_correct,
            "pred_cls": top_pred_cls,
            "conf": round(top_conf, 4),
            "best_iou": round(best_iou, 4)
        }

    return records


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054):
    """Menghitung proporsi dan interval kepercayaan 95% metode Wilson."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z ** 2) / total
    center = (p + (z ** 2) / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half_width)
    high = min(1.0, center + half_width)
    return p, low, high


def newcombe_ci_from_counts(k1: int, k2: int, n10: int, n01: int, n: int, z: float = 1.959963984540054):
    """Newcombe Wilson score interval (Metode 10) untuk selisih proporsi berpasangan p1 - p2."""
    p1 = k1 / n
    p2 = k2 / n
    diff = p1 - p2

    _, l1, u1 = wilson_ci(k1, n, z)
    _, l2, u2 = wilson_ci(k2, n, z)

    n11 = k2 - n10
    n00 = n - k1 - n10
    denom_phi = math.sqrt(max(1e-12, k1 * (n - k1) * k2 * (n - k2)))
    phi = ((n11 * n00) - (n10 * n01)) / denom_phi

    lower = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2)))
    upper = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2.0 * phi * (u1 - p1) * (p2 - l2)))
    return diff, max(-1.0, lower), min(1.0, upper)


def run_e1():
    if not MODEL_BASE_PATH.exists() or not MODEL_CLAHE_PATH.exists():
        raise FileNotFoundError(
            "Pastikan '04_models_weights/best_baseline.pt' dan '04_models_weights/best_clahe.pt' sudah ada."
        )

    yaml_base = create_local_yaml(BASE_DATASET_DIR, "e1_local_baseline.yaml")
    yaml_clahe = create_local_yaml(CLAHE_DATASET_DIR, "e1_local_clahe.yaml")

    model_base = YOLO(str(MODEL_BASE_PATH))
    model_clahe = YOLO(str(MODEL_CLAHE_PATH))

    print("1/3 Menjalankan validasi deteksi objek (model.val) pada split='test'...")
    val_base = model_base.val(
        data=str(yaml_base), split="test", imgsz=IMG_SIZE, iou=IOU_MATCH, conf=CONF_EVAL,
        plots=True, project=str(OUT_LOG_DIR), name="e1_val_baseline"
    )
    val_clahe = model_clahe.val(
        data=str(yaml_clahe), split="test", imgsz=IMG_SIZE, iou=IOU_MATCH, conf=CONF_EVAL,
        plots=True, project=str(OUT_LOG_DIR), name="e1_val_clahe"
    )

    summary_rows = []
    per_class_rows = []
    for label, v_res in [("Tanpa CLAHE (Baseline)", val_base), ("Dengan CLAHE (Usulan)", val_clahe)]:
        p, r, map50, map5095 = v_res.box.mean_results()
        f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
        summary_rows.append({
            "Skenario": label,
            "Precision": round(float(p), 4),
            "Recall": round(float(r), 4),
            "F1_Score": round(float(f1), 4),
            "mAP50": round(float(map50), 4),
            "mAP50_95": round(float(map5095), 4),
        })

        for idx, cls_id in enumerate(v_res.box.ap_class_index):
            c_p, c_r, c_map50, c_map5095 = v_res.box.class_result(idx)
            c_f1 = (2.0 * c_p * c_r / (c_p + c_r)) if (c_p + c_r) > 0 else 0.0
            per_class_rows.append({
                "Skenario": label,
                "Kelas_ID": int(cls_id),
                "Kelas": CLASS_NAMES.get(int(cls_id), str(cls_id)),
                "Precision": round(float(c_p), 4),
                "Recall": round(float(c_r), 4),
                "F1_Score": round(float(c_f1), 4),
                "mAP50": round(float(c_map50), 4),
                "mAP50_95": round(float(c_map5095), 4),
            })

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUT_LOG_DIR / "ringkasan_metrik_e1.csv", index=False)

    df_per_class = pd.DataFrame(per_class_rows)
    df_per_class.to_csv(OUT_LOG_DIR / "ringkasan_metrik_per_kelas_e1.csv", index=False)

    print("2/3 Mengevaluasi prediksi berpasangan ketat Top-1 per citra uji...")
    base_map = evaluate_paired_test_set(
        model_base, BASE_DATASET_DIR / "test/images", BASE_DATASET_DIR / "test/labels"
    )
    clahe_map = evaluate_paired_test_set(
        model_clahe, CLAHE_DATASET_DIR / "test/images", CLAHE_DATASET_DIR / "test/labels"
    )

    common_files = sorted(set(base_map.keys()) & set(clahe_map.keys()))
    paired_rows = []
    for fname in common_files:
        b = base_map[fname]
        c = clahe_map[fname]
        paired_rows.append({
            "filename": fname,
            "gt_cls": b["gt_cls"],
            "gt_label": CLASS_NAMES.get(b["gt_cls"], str(b["gt_cls"])),
            "base_correct": b["correct"],
            "base_pred_cls": b["pred_cls"],
            "base_conf": b["conf"],
            "base_iou": b["best_iou"],
            "clahe_correct": c["correct"],
            "clahe_pred_cls": c["pred_cls"],
            "clahe_conf": c["conf"],
            "clahe_iou": c["best_iou"],
        })

    df_paired = pd.DataFrame(paired_rows)
    paired_csv = OUT_LOG_DIR / "hasil_prediksi_berpasangan_e1.csv"
    df_paired.to_csv(paired_csv, index=False)

    print("3/3 Menghitung Wilson 95% CI, McNemar exact (binomial), dan Newcombe 95% CI...")
    stat_rows = []
    subsets = [("Semua Kelas (Total)", df_paired)]
    for cls_id, cls_label in CLASS_NAMES.items():
        subsets.append((f"Kelas {cls_id}: {cls_label}", df_paired[df_paired["gt_cls"] == cls_id]))

    for group_name, sub_df in subsets:
        n_total = len(sub_df)
        if n_total == 0:
            continue

        k_base = int(sub_df["base_correct"].sum())
        k_clahe = int(sub_df["clahe_correct"].sum())

        p_base, base_low, base_high = wilson_ci(k_base, n_total)
        p_clahe, clahe_low, clahe_high = wilson_ci(k_clahe, n_total)

        # n01 = CLAHE benar & Baseline salah (perbaikan oleh CLAHE)
        # n10 = Baseline benar & CLAHE salah (penurunan/gagal akibat CLAHE)
        n01 = int(((sub_df["clahe_correct"] == 1) & (sub_df["base_correct"] == 0)).sum())
        n10 = int(((sub_df["base_correct"] == 1) & (sub_df["clahe_correct"] == 0)).sum())
        n11 = int(((sub_df["base_correct"] == 1) & (sub_df["clahe_correct"] == 1)).sum())
        n00 = int(((sub_df["base_correct"] == 0) & (sub_df["clahe_correct"] == 0)).sum())

        n_disc = n01 + n10
        p_val = float(binomtest(min(n01, n10), n=n_disc, p=0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

        diff_prop, diff_low, diff_high = newcombe_ci_from_counts(k_clahe, k_base, n10, n01, n_total)
        gain_pp = diff_prop * 100.0

        stat_rows.append({
            "Kelompok": group_name,
            "N_Citra": n_total,
            "Benar_Baseline": k_base,
            "Prop_Baseline": round(p_base, 4),
            "Wilson95_Base_Low": round(base_low, 4),
            "Wilson95_Base_High": round(base_high, 4),
            "Benar_CLAHE": k_clahe,
            "Prop_CLAHE": round(p_clahe, 4),
            "Wilson95_CLAHE_Low": round(clahe_low, 4),
            "Wilson95_CLAHE_High": round(clahe_high, 4),
            "Gain_Poin_Persen": round(gain_pp, 2),
            "n11_Both_Correct": n11,
            "n01_Fixed_By_CLAHE": n01,
            "n10_Broken_By_CLAHE": n10,
            "n00_Both_Wrong": n00,
            "McNemar_Exact_p": round(p_val, 6),
            "Newcombe95_Diff_Low": round(diff_low, 4),
            "Newcombe95_Diff_High": round(diff_high, 4),
        })

    df_stats = pd.DataFrame(stat_rows)
    stats_csv = OUT_LOG_DIR / "analisis_statistik_e1_mcnemar_wilson.csv"
    df_stats.to_csv(stats_csv, index=False)

    print("\n=== RINGKASAN METRIK OBJEK GLOBAL (E1) ===")
    print(df_summary.to_string(index=False))

    print("\n=== RINGKASAN METRIK PER KELAS (E1) ===")
    print(df_per_class.to_string(index=False))

    print("\n=== ANALISIS STATISTIK BERPASANGAN (WILSON CI, MCNEMAR EXACT, NEWCOMBE CI) ===")
    print(df_stats.to_string(index=False))
    print(f"\nBerkas tersimpan di '{OUT_LOG_DIR}':")
    print(f"- {OUT_LOG_DIR / 'ringkasan_metrik_e1.csv'}")
    print(f"- {OUT_LOG_DIR / 'ringkasan_metrik_per_kelas_e1.csv'}")
    print(f"- {paired_csv}")
    print(f"- {stats_csv}")


if __name__ == "__main__":
    run_e1()
