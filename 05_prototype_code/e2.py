import argparse
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

# ==============================================================================
# KONFIGURASI EKSPERIMEN 2 (E2) - EVALUASI REAL-TIME & VALIDASI TEMPORAL
# ==============================================================================
# Jalankan 2 sesi berpasangan pada kondisi pencahayaan minim (low-light):
#   Sesi 1 -> python 05_prototype_code/e2.py --mode baseline
#   Sesi 2 -> python 05_prototype_code/e2.py --mode clahe
USE_CLAHE = False

MODEL_BASE_PATH = Path("04_models_weights/best_baseline.pt")
MODEL_CLAHE_PATH = Path("04_models_weights/best_clahe.pt")

OUT_LOG_DIR = Path("06_experiment_logs")
OUT_SNAP_DIR = Path("08_figures_tables/snapshots_e2")

# Parameter sesuai Bab III (Subbab 3.3.6, 3.4, 3.5, & 3.7)
CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720
IMG_SIZE = (640, 640)

CLIP_LIMIT = 2.0
TILE_GRID = (8, 8)
COLOR_SPACE = "LAB"           # Kanal luminansi L pada ruang warna LAB

CONF_BASE = 0.40              # Ambang minimum deteksi wajah (Normal / Mengantuk)
CONF_MICROSLEEP = 0.68        # Titik optimal E1 (recall ~78-79%, spesifisitas 99,5% pada CLAHE)
IOU_NMS = 0.50                # Ambang IoU untuk agnostic NMS lintas kelas (konsisten dengan E1)
DURATION_THRESHOLD = 1.5      # Ambang validasi temporal microsleep (detik)
MAX_MISS_FRAMES = 0           # Ketat berurutan (0 toleransi): 1 frame mata terbuka langsung reset
WARMUP_FRAMES = 5             # Jumlah frame awal untuk pemanasan model (warm-up)
REALTIME_TARGET_FPS = 25.0    # Batas bawah target real-time Hipotesis H2 (25-30 FPS)

CLASS_NAMES = {
    0: "Normal",
    1: "Mengantuk",
    2: "Mata Terpejam",
}
CLASS_COLORS = {
    0: (0, 200, 0),      # Hijau : Normal
    1: (0, 200, 255),    # Kuning: Mengantuk
    2: (0, 140, 255),    # Oranye: Mata terpejam sementara (< 1,5s, belum microsleep)
}

clahe_filter = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
_beep_busy = False


def apply_clahe_640(frame_640_bgr: np.ndarray) -> np.ndarray:
    """Menerapkan CLAHE (clip limit 2.0, tile grid 8x8) pada kanal luminansi citra 640x640."""
    if COLOR_SPACE.upper() == "YCRCB":
        ycrcb = cv2.cvtColor(frame_640_bgr, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        y_clahe = clahe_filter.apply(y_ch)
        return cv2.cvtColor(cv2.merge((y_clahe, cr_ch, cb_ch)), cv2.COLOR_YCrCb2BGR)

    lab = cv2.cvtColor(frame_640_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_clahe = clahe_filter.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_clahe, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def measure_luminance_l(frame_bgr: np.ndarray) -> float:
    """Mengukur rata-rata luminansi kanal L (ruang LAB) untuk pencatatan kondisi low-light."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    return float(np.mean(lab[:, :, 0]))


def compute_ci95_mean(series: pd.Series):
    """Menghitung mean, SD, dan interval kepercayaan 95% (distribusi t-Student)."""
    n = int(series.count())
    if n <= 1:
        val = float(series.mean()) if n == 1 else 0.0
        return val, 0.0, val, val
    mean_val = float(series.mean())
    sd_val = float(series.std(ddof=1))
    se_val = sd_val / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    margin = t_crit * se_val
    return mean_val, sd_val, mean_val - margin, mean_val + margin


def beep_alert_async():
    """Membunyikan peringatan audio secara non-blocking agar tidak menghambat FPS."""
    global _beep_busy
    if winsound is None or _beep_busy:
        return

    def _worker():
        global _beep_busy
        _beep_busy = True
        try:
            winsound.Beep(1200, 180)
        except Exception:
            pass
        finally:
            _beep_busy = False

    threading.Thread(target=_worker, daemon=True).start()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Eksperimen E2: Evaluasi Kecepatan Real-Time (FPS) & Validasi Temporal >= 1,5 Detik"
    )
    parser.add_argument(
        "--mode",
        choices=["baseline", "clahe"],
        default=None,
        help="Skenario pengujian: 'baseline' (tanpa CLAHE) atau 'clahe' (dengan CLAHE).",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Opsional: path khusus bobot model (.pt atau folder OpenVINO).",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=str(CAM_INDEX),
        help="Sumber video: indeks kamera (default: '0') atau path berkas video (.mp4/.avi).",
    )
    parser.add_argument(
        "--conf-microsleep",
        type=float,
        default=CONF_MICROSLEEP,
        help=f"Ambang confidence khusus kelas Microsleep (default: {CONF_MICROSLEEP}).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="",
        help="Opsional: label akhiran nama CSV (misal 'openvino') agar tidak menimpa log lama.",
    )
    return parser.parse_args()


def open_video_source(source_arg: str):
    """Membuka kamera live (jika angka) atau berkas video uji."""
    is_live_cam = source_arg.isdigit()
    src = int(source_arg) if is_live_cam else source_arg
    cap = cv2.VideoCapture(src)
    if is_live_cam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    if not cap.isOpened():
        raise RuntimeError(f"Sumber video '{source_arg}' tidak dapat dibuka.")
    return cap, is_live_cam


def run_e2():
    args = parse_args()
    use_clahe = USE_CLAHE if args.mode is None else (args.mode == "clahe")
    mode_label = "dengan_clahe" if use_clahe else "tanpa_clahe"
    suffix = f"_{args.tag.strip()}" if args.tag.strip() else ""
    conf_microsleep = float(args.conf_microsleep)

    model_path = Path(args.weights) if args.weights else (MODEL_CLAHE_PATH if use_clahe else MODEL_BASE_PATH)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Berkas model '{model_path}' tidak ditemukan. Pastikan bobot tersedia di 04_models_weights/."
        )

    OUT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_SNAP_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path), task="detect")
    cap, is_live_cam = open_video_source(args.source)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if src_fps <= 1.0 or math.isnan(src_fps):
        src_fps = 30.0

    consecutive_closed_frames = 0
    miss_streak = 0
    closed_start_time = None
    alert_events_count = 0
    prev_alert_state = False
    max_closed_duration = 0.0
    logs = []

    print(f"=== EKSPERIMEN E2 BERJALAN [{mode_label.upper()}{suffix.upper()}] ===")
    print(f"Model      : {model_path}")
    print(f"Sumber     : {'Kamera ' + args.source if is_live_cam else args.source} ({actual_w}x{actual_h})")
    print(f"Ambang E2  : CONF_BASE={CONF_BASE}, CONF_MICROSLEEP={conf_microsleep:.2f}, DURASI>={DURATION_THRESHOLD}s")
    print("Kontrol    : [s] Simpan screenshot | [[] / []] Turun/naikkan ambang | [q] Selesai & simpan CSV")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # ------------------------------------------------------------------
        # MULAI PENGUKURAN LATENSI PIPELINE INTI PER FRAME
        # ------------------------------------------------------------------
        t_frame_start = time.perf_counter()

        # 1. Prapemrosesan Citra (resize 640x640 + opsional CLAHE)
        t_prep_start = time.perf_counter()
        frame_640 = cv2.resize(frame, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
        input_frame = apply_clahe_640(frame_640) if use_clahe else frame_640
        prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

        # 2. Inferensi Spasial YOLOv11n per Frame
        t_inf_start = time.perf_counter()
        results = model.predict(
            input_frame,
            imgsz=IMG_SIZE[0],
            conf=CONF_BASE,
            iou=IOU_NMS,
            agnostic_nms=True,
            verbose=False,
        )[0]
        inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

        # 3. Ekstraksi Prediksi Wajah Utama (Top-1) & Filter Ambang Mata Terpejam
        detected_cls = None
        conf_score = 0.0
        raw_top_cls = -1
        raw_top_conf = 0.0
        best_box = None

        if len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            clss = results.boxes.cls.cpu().numpy().astype(int)

            raw_idx = int(np.argmax(confs))
            raw_top_cls = int(clss[raw_idx])
            raw_top_conf = float(confs[raw_idx])

            valid_indices = [
                i for i, (c_id, c_val) in enumerate(zip(clss, confs))
                if not (int(c_id) == 2 and float(c_val) < conf_microsleep)
            ]

            if valid_indices:
                best_idx = max(valid_indices, key=lambda i: float(confs[i]))
                best_box = boxes[best_idx]
                detected_cls = int(clss[best_idx])
                conf_score = float(confs[best_idx])
            else:
                # Kandidat mata terpejam di bawah conf_microsleep (kedipan cepat/setengah tertutup)
                # diklasifikasikan sebagai Mengantuk (1) agar tidak memicu penghitung microsleep
                best_box = boxes[raw_idx]
                detected_cls = 1
                conf_score = raw_top_conf

        # 4. Validasi Durasi Temporal Lintas Frame (>= 1,5 detik berturut-turut)
        closed_duration = 0.0
        alert_active = False

        if detected_cls == 2:
            miss_streak = 0
            consecutive_closed_frames += 1
            if is_live_cam:
                if closed_start_time is None:
                    closed_start_time = time.perf_counter()
                closed_duration = time.perf_counter() - closed_start_time
            else:
                closed_duration = consecutive_closed_frames / src_fps

            if closed_duration > max_closed_duration:
                max_closed_duration = closed_duration

            if closed_duration >= DURATION_THRESHOLD:
                alert_active = True
                if not prev_alert_state:
                    alert_events_count += 1
                if consecutive_closed_frames % 5 == 0:
                    beep_alert_async()
        else:
            # Kedipan singkat (< 1,5 detik) atau 1 frame mata terbuka langsung reset ke 0
            if consecutive_closed_frames > 0 and miss_streak < MAX_MISS_FRAMES:
                miss_streak += 1
                if is_live_cam and closed_start_time is not None:
                    closed_duration = time.perf_counter() - closed_start_time
                else:
                    closed_duration = consecutive_closed_frames / src_fps
                alert_active = prev_alert_state
            else:
                consecutive_closed_frames = 0
                miss_streak = 0
                closed_start_time = None

        prev_alert_state = alert_active

        # AKHIR PENGUKURAN LATENSI PIPELINE INTI
        total_ms = (time.perf_counter() - t_frame_start) * 1000.0
        fps = (1000.0 / total_ms) if total_ms > 0.0 else 0.0

        # ------------------------------------------------------------------
        # VISUALISASI HUD & PENCATATAN LUMINANSI (DI LUAR LATENSI INTI)
        # ------------------------------------------------------------------
        mean_lum = measure_luminance_l(frame_640)

        if best_box is not None:
            h_orig, w_orig = frame.shape[:2]
            scale_x = w_orig / float(IMG_SIZE[0])
            scale_y = h_orig / float(IMG_SIZE[1])

            x1 = int(best_box[0] * scale_x)
            y1 = int(best_box[1] * scale_y)
            x2 = int(best_box[2] * scale_x)
            y2 = int(best_box[3] * scale_y)

            if alert_active:
                color = (0, 0, 255)
                label_text = f"MICROSLEEP TERVALIDASI ({conf_score:.2f})"
            elif detected_cls == 2:
                color = CLASS_COLORS[2]
                label_text = f"Mata Terpejam [{closed_duration:.2f}s/{DURATION_THRESHOLD:.1f}s] ({conf_score:.2f})"
            else:
                color = CLASS_COLORS.get(detected_cls, (255, 255, 255))
                label_text = f"{CLASS_NAMES.get(detected_cls, detected_cls)} ({conf_score:.2f})"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, label_text, (x1, max(30, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2,
            )

        light_tag = "LOW-LIGHT OK" if mean_lum < 95.0 else "TERANG (Redupkan Cahaya)"
        light_col = (0, 255, 0) if mean_lum < 95.0 else (0, 165, 255)
        raw_name = CLASS_NAMES.get(raw_top_cls, "None")

        cv2.putText(
            frame,
            f"E2 [{mode_label.upper()}] | FPS: {fps:.1f} | Lum(L): {mean_lum:.0f} [{light_tag}]",
            (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, light_col, 2,
        )
        cv2.putText(
            frame,
            f"Prep: {prep_ms:.2f} ms | Inf: {inf_ms:.2f} ms | Pejam: {closed_duration:.2f}s ({consecutive_closed_frames}f) | Alarm: {alert_events_count}x",
            (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
        )
        cv2.putText(
            frame,
            f"Raw Top-1: {raw_name} ({raw_top_conf:.2f}) | Ambang Pejam: {conf_microsleep:.2f} ([ / ])",
            (20, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 230, 255), 1,
        )

        if alert_active:
            cv2.rectangle(frame, (20, 112), (690, 166), (0, 0, 255), -1)
            cv2.putText(
                frame, "PERINGATAN: MICROSLEEP TERVALIDASI (>= 1,5s)!",
                (30, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2,
            )

        frame_num = len(logs) + 1
        logs.append({
            "frame_idx": frame_num,
            "is_warmup": int(frame_num <= WARMUP_FRAMES),
            "mode": mode_label,
            "resolution": f"{actual_w}x{actual_h}",
            "mean_luminance": round(mean_lum, 2),
            "prep_ms": round(prep_ms, 3),
            "inf_ms": round(inf_ms, 3),
            "total_ms": round(total_ms, 3),
            "fps": round(fps, 2),
            "detected_cls": detected_cls if detected_cls is not None else -1,
            "conf_score": round(conf_score, 4),
            "raw_top_cls": raw_top_cls,
            "raw_top_conf": round(raw_top_conf, 4),
            "consecutive_frames": consecutive_closed_frames,
            "closed_duration_s": round(closed_duration, 3),
            "alert_triggered": int(alert_active),
        })

        cv2.imshow("Eksperimen E2 - Prototipe Deteksi Microsleep Real-Time", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            snap_file = OUT_SNAP_DIR / f"snap_{mode_label}{suffix}_{frame_num:04d}.jpg"
            cv2.imwrite(str(snap_file), frame)
            print(f"Tangkapan layar tersimpan: {snap_file}")
        elif key == ord("["):
            conf_microsleep = max(0.40, round(conf_microsleep - 0.05, 2))
            print(f"Ambang CONF_MICROSLEEP diturunkan menjadi: {conf_microsleep:.2f}")
        elif key == ord("]"):
            conf_microsleep = min(0.95, round(conf_microsleep + 0.05, 2))
            print(f"Ambang CONF_MICROSLEEP dinaikkan menjadi: {conf_microsleep:.2f}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    if not logs:
        print("Tidak ada frame yang terekam.")
        return

    df_log = pd.DataFrame(logs)
    log_csv = OUT_LOG_DIR / f"log_fps_e2_{mode_label}{suffix}.csv"
    df_log.to_csv(log_csv, index=False)

    df_steady = df_log[df_log["is_warmup"] == 0] if len(df_log) > (WARMUP_FRAMES + 10) else df_log

    fps_mean, fps_sd, fps_ci_low, fps_ci_high = compute_ci95_mean(df_steady["fps"])
    prep_mean, prep_sd, _, _ = compute_ci95_mean(df_steady["prep_ms"])
    inf_mean, inf_sd, _, _ = compute_ci95_mean(df_steady["inf_ms"])
    tot_mean, tot_sd, _, _ = compute_ci95_mean(df_steady["total_ms"])

    summary_e2 = pd.DataFrame([{
        "Skenario": f"{mode_label}{suffix}",
        "Model_Weights": model_path.name,
        "Total_Frame": len(df_log),
        "Steady_Frame": len(df_steady),
        "Luminance_L_Mean": round(float(df_steady["mean_luminance"].mean()), 2),
        "Prep_ms_Mean": round(prep_mean, 3),
        "Prep_ms_SD": round(prep_sd, 3),
        "Inf_ms_Mean": round(inf_mean, 3),
        "Inf_ms_SD": round(inf_sd, 3),
        "Total_ms_Mean": round(tot_mean, 3),
        "Total_ms_SD": round(tot_sd, 3),
        "FPS_Mean": round(fps_mean, 2),
        "FPS_SD": round(fps_sd, 2),
        "FPS_Median": round(float(df_steady["fps"].median()), 2),
        "FPS_CI95_Low": round(fps_ci_low, 2),
        "FPS_CI95_High": round(fps_ci_high, 2),
        "Target_Realtime_25FPS_Met": bool(fps_ci_low >= REALTIME_TARGET_FPS),
        "Max_Closed_Duration_s": round(max_closed_duration, 3),
        "Alert_Events_Count": alert_events_count,
    }])

    summary_csv = OUT_LOG_DIR / f"ringkasan_e2_{mode_label}{suffix}.csv"
    summary_e2.to_csv(summary_csv, index=False)

    print("\n=== RINGKASAN EKSPERIMEN E2 ===")
    print(summary_e2.to_string(index=False))
    print(f"Log frame tersimpan di : {log_csv}")
    print(f"Ringkasan tersimpan di : {summary_csv}")


if __name__ == "__main__":
    run_e2()