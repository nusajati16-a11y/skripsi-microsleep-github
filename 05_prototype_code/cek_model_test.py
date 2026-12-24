from pathlib import Path
from ultralytics import YOLO

model = YOLO("04_models_weights/best_clahe.pt")
test_img_dir = Path("03_dataset_clahe/dataset_clahe/test/images")
test_lbl_dir = Path("03_dataset_clahe/dataset_clahe/test/labels")

for target_cls, cls_name in [(0, "Normal"), (1, "Mengantuk"), (2, "Microsleep")]:
    samples = []
    for lbl in sorted(test_lbl_dir.glob("*.txt")):
        first_cls = int(lbl.read_text().strip().split()[0])
        if first_cls == target_cls:
            img = test_img_dir / f"{lbl.stem}.jpg"
            if not img.exists():
                img = test_img_dir / f"{lbl.stem}.png"
            if img.exists():
                samples.append(img)
        if len(samples) == 5:
            break

    preds = []
    for s in samples:
        r = model.predict(str(s), imgsz=640, conf=0.25, verbose=False)[0]
        if len(r.boxes) > 0:
            top_i = int(r.boxes.conf.argmax())
            preds.append(f"{model.names[int(r.boxes.cls[top_i])]}({float(r.boxes.conf[top_i]):.2f})")
        else:
            preds.append("TidakTerdeteksi")
    print(f"Ground Truth {cls_name} (cls {target_cls}) -> Prediksi: {preds}")