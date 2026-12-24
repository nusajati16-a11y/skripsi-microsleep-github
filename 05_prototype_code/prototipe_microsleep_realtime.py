import time
import winsound
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

# Konfigurasi Model & Parameter Sistem
MODEL_CLAHE_PATH = "04_models_weights/best_clahe.pt"
MODEL_BASE_PATH = "04_models_weights/best_baseline.pt"

USE_CLAHE = True              # True: Dengan CLAHE | False: Tanpa CLAHE
CONF_BASE = 0.40              # Ambang minimum deteksi wajah (Normal / Mengantuk)
CONF_MICROSLEEP = 0.85        # Ambang ketat kandidat Microsleep agar mata terbuka tidak salah terdeteksi
DURATION_THRESHOLD = 1.5      # Ambang validasi temporal microsleep (detik)
IMG_SIZE = (640, 640)

CLASS_NAMES = {0: "Normal", 1: "Mengantuk", 2: "Microsleep"}
CLASS_COLORS = {
    0: (0, 200, 0),      # Hijau: Normal
    1: (0, 200, 255),    # Kuning: Mengantuk
    2: (0, 0, 255)       # Merah: Kandidat Microsleep
}

clahe_filter = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess_clahe_fast(frame_resized_bgr):
    """Menerapkan CLAHE pada citra 640x640 dan menghitung rata-rata luminansi L."""
    lab = cv2.cvtColor(frame_resized_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    mean_lum = float(np.mean(l_ch))
    l_clahe = clahe_filter.apply(l_ch)
    merged = cv2.merge((l_clahe, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), mean_lum

def run_realtime_prototype():
    model_path = MODEL_CLAHE_PATH if USE_CLAHE else MODEL_BASE_PATH
    mode_label = "dengan_clahe" if USE_CLAHE else "tanpa_clahe"
    model = YOLO(model_path)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        raise RuntimeError("Kamera laptop 720p tidak terdeteksi.")

    consecutive_closed_frames = 0
    closed_start_time = None
    logs = []

    print(f"Prototipe berjalan ({mode_label}). Tekan 'q' untuk berhenti dan menyimpan log E2.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_start = time.perf_counter()

        # 1. Resize dulu ke 640x640 agar operasi CLAHE jauh lebih cepat
        t_prep_start = time.perf_counter()
        frame_640 = cv2.resize(frame, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        if USE_CLAHE:
            input_frame, mean_lum = preprocess_clahe_fast(frame_640)
        else:
            input_frame = frame_640
            mean_lum = float(np.mean(cv2.cvtColor(frame_640, cv2.COLOR_BGR2LAB)[:, :, 0]))
        prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

        # 2. Inferensi Spasial YOLOv11n Per Frame
        t_inf_start = time.perf_counter()
        results = model.predict(input_frame, imgsz=640, conf=CONF_BASE, verbose=False)[0]
        inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

        # 3. Seleksi Kelas dengan Ambang Ketat untuk Microsleep
        detected_cls = None
        conf_score = 0.0
        h_orig, w_orig = frame.shape[:2]
        scale_x, scale_y = w_orig / 640.0, h_orig / 640.0

        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)

            # Cari deteksi valid (kelas 2 wajib >= CONF_MICROSLEEP)
            valid_indices = []
            for idx, (c_id, c_val) in enumerate(zip(clss, confs)):
                if c_id == 2 and c_val < CONF_MICROSLEEP:
                    continue
                valid_indices.append(idx)

            if valid_indices:
                best_idx = max(valid_indices, key=lambda i: confs[i])
                box = boxes[best_idx]
                detected_cls = int(clss[best_idx])
                conf_score = float(confs[best_idx])
            else:
                # Jika hanya ada prediksi Microsleep di bawah 0.85, turunkan status menjadi Normal
                best_idx = int(np.argmax(confs))
                box = boxes[best_idx]
                detected_cls = 0
                conf_score = float(confs[best_idx])

            x1, y1, x2, y2 = int(box[0] * scale_x), int(box[1] * scale_y), int(box[2] * scale_x), int(box[3] * scale_y)
            color = CLASS_COLORS.get(detected_cls, (255, 255, 255))
            label_text = f"{CLASS_NAMES[detected_cls]} ({conf_score:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label_text, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 4. Logika Penghitung Frame Berurutan (Consecutive Frame Counter >= 1,5 detik)
        closed_duration = 0.0
        alert_active = False

        if detected_cls == 2:
            if closed_start_time is None:
                closed_start_time = time.perf_counter()
            consecutive_closed_frames += 1
            closed_duration = time.perf_counter() - closed_start_time

            if closed_duration >= DURATION_THRESHOLD:
                alert_active = True
                if consecutive_closed_frames % 5 == 0:
                    winsound.Beep(1200, 200)
        else:
            consecutive_closed_frames = 0
            closed_start_time = None

        total_ms = (time.perf_counter() - t_start) * 1000.0
        fps = 1000.0 / total_ms if total_ms > 0 else 0.0

        # Tampilan HUD
        light_status = "LOW-LIGHT OK" if mean_lum < 95 else "TERLALU TERANG (Matikan Lampu)"
        light_color = (0, 255, 0) if mean_lum < 95 else (0, 165, 255)

        cv2.putText(frame, f"Mode: {mode_label.upper()} | FPS: {fps:.1f} | Cahaya (L): {mean_lum:.0f} [{light_status}]",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, light_color, 2)
        cv2.putText(frame, f"Prep: {prep_ms:.2f} ms | Inf: {inf_ms:.2f} ms | Durasi Pejam: {closed_duration:.2f}s ({consecutive_closed_frames} frame)",
                    (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        if alert_active:
            cv2.rectangle(frame, (20, 90), (650, 145), (0, 0, 255), -1)
            cv2.putText(frame, "PERINGATAN: MICROSLEEP TERVALIDASI (>= 1,5s)!", (30, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        logs.append({
            "frame_idx": len(logs) + 1,
            "mode": mode_label,
            "mean_luminance": round(mean_lum, 2),
            "prep_ms": round(prep_ms, 3),
            "inf_ms": round(inf_ms, 3),
            "total_ms": round(total_ms, 3),
            "fps": round(fps, 2),
            "detected_cls": detected_cls if detected_cls is not None else -1,
            "conf_score": round(conf_score, 4),
            "consecutive_frames": consecutive_closed_frames,
            "closed_duration_s": round(closed_duration, 3),
            "alert_triggered": int(alert_active)
        })

        cv2.imshow("Prototipe Deteksi Microsleep YOLOv11n + CLAHE", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    log_path = Path(f"06_experiment_logs/log_fps_e2_{mode_label}.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    df_log = pd.DataFrame(logs)
    df_log.to_csv(log_path, index=False)
    print(f"Log E2 tersimpan di {log_path}")
    print(f"Rata-rata FPS: {df_log['fps'].mean():.2f} (SD: {df_log['fps'].std():.2f}) | "
          f"Prep: {df_log['prep_ms'].mean():.2f} ms | Inf: {df_log['inf_ms'].mean():.2f} ms")

if __name__ == "__main__":
    run_realtime_prototype()