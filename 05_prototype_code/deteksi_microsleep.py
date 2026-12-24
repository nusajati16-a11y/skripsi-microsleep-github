import argparse
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import winsound
except ImportError:
    winsound = None

# ==============================================================================
# SISTEM DETEKSI MICROSLEEP REAL-TIME - MODE ADAPTIF (AUTO-CLAHE + OPEN-EYE GUARD)
# ==============================================================================
# Jalankan dari terminal VS Code:
#   python deteksi_microsleep.py
#   python 05_scripts\deteksi_microsleep.py
#   python deteksi_microsleep.py --source 1

CAM_INDEX = 0
CAM_WIDTH = 1280
CAM_HEIGHT = 720
IMG_SIZE = (640, 640)

# Parameter CLAHE Adaptif (aktif otomatis saat kondisi gelap ekstrem)
CLIP_LIMIT = 2.0
TILE_GRID = (8, 8)
LUM_CLAHE_THRESHOLD = 40.0    # Ambang kanal L (LAB) untuk mengaktifkan Auto-CLAHE
LUM_HYSTERESIS = 5.0          # Penahan agar cabang Baseline <-> CLAHE tidak berkedip

# Parameter Deteksi & Validasi Temporal (sesuai E1 & E2)
CONF_BASE = 0.40              # Ambang minimum deteksi wajah utama
CONF_CANDIDATE = 0.25         # Ambang internal untuk cek kelas pesaing (Normal) pada wajah sama
CONF_MICROSLEEP = 0.68        # Titik optimal E1 (low-light)
BRIGHT_LUM_THRESHOLD = 95.0   # Batas pencahayaan terang (ruang lampu penuh)
BRIGHT_CONF_BOOST = 0.05      # Penyesuaian ambang di ruang terang (0.68 -> 0.73)
IOU_NMS = 0.50                # Ambang IoU NMS
DURATION_THRESHOLD = 1.5      # Ambang validasi temporal microsleep (detik)
MAX_MISS_FRAMES = 0           # Ketat berurutan: 1 frame mata terbuka langsung reset

# Parameter Open-Eye Guard (mengurangi false positive saat mata terbuka)
NORMAL_COMPETE_MIN = 0.28     # Skor minimal kelas Normal pada wajah sama untuk menahan Pejam
NORMAL_COMPETE_MARGIN = 0.25  # Selisih maksimal (Pejam - Normal) agar tetap dianggap Normal
EYE_VETO_1_MAX_CONF = 0.84    # 1 mata terbuka menahan Pejam di bawah confidence ini
EYE_VETO_2_MAX_CONF = 0.92    # 2 mata terbuka menahan Pejam di bawah confidence ini
OPEN_EYE_HOLD_FRAMES = 3      # Tahan jitter Haar sesaat (3 frame) saat mata baru saja terlihat terbuka

CLASS_NAMES = {
    0: "Normal",
    1: "Mengantuk",
    2: "Mata Terpejam",
}
CLASS_COLORS = {
    0: (0, 200, 0),      # Hijau : Normal (mata terbuka)
    1: (0, 200, 255),    # Kuning: Mengantuk
    2: (0, 140, 255),    # Oranye: Mata terpejam sementara (< 1,5s)
}

WINDOW_NAME = "Deteksi Microsleep Real-Time (Mode Adaptif)"
OUT_SNAP_DIR = Path("snapshots_microsleep")

clahe_filter = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)
eye_clahe_filter = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
_beep_busy = False


def find_weights_dir() -> Optional[Path]:
    """Cari folder 04_models_weights dari lokasi skrip, folder induk, atau CWD."""
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir / "04_models_weights",
        script_dir.parent / "04_models_weights",
        script_dir.parent.parent / "04_models_weights",
        Path.cwd() / "04_models_weights",
        Path.cwd().parent / "04_models_weights",
    ]
    for path in candidates:
        if path.exists() and path.is_dir():
            return path.resolve()
    return None


def find_weight_file(weights_dir: Path, prefix: str) -> Optional[Path]:
    """Prioritaskan OpenVINO -> ONNX -> PyTorch (.pt)."""
    candidates = [
        weights_dir / f"{prefix}_openvino_model",
        weights_dir / f"{prefix}.onnx",
        weights_dir / f"{prefix}.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_adaptive_models(weights_base_arg: Optional[str], weights_clahe_arg: Optional[str]):
    """Muat model Baseline dan model CLAHE untuk Mode Adaptif."""
    wdir = find_weights_dir()

    if weights_base_arg:
        base_path = Path(weights_base_arg)
    else:
        base_path = find_weight_file(wdir, "best_baseline") if wdir else None

    if weights_clahe_arg:
        clahe_path = Path(weights_clahe_arg)
    else:
        clahe_path = find_weight_file(wdir, "best_clahe") if wdir else None

    if (base_path is None or not base_path.exists()) and (clahe_path is None or not clahe_path.exists()):
        raise FileNotFoundError(
            "Bobot model tidak ditemukan. Pastikan 'best_baseline.pt' dan 'best_clahe.pt' "
            "ada di folder '04_models_weights/'."
        )

    model_base = YOLO(str(base_path), task="detect") if (base_path and base_path.exists()) else None
    model_clahe = YOLO(str(clahe_path), task="detect") if (clahe_path and clahe_path.exists()) else None

    if model_base is None:
        model_base = model_clahe
        base_path = clahe_path
    if model_clahe is None:
        model_clahe = model_base
        clahe_path = base_path

    return model_base, model_clahe, base_path, clahe_path


def load_eye_cascades() -> Tuple[Optional[cv2.CascadeClassifier], Optional[cv2.CascadeClassifier]]:
    """Muat detektor mata bawaan OpenCV (utama + cadangan) tanpa instal pustaka tambahan."""
    hdir = Path(cv2.data.haarcascades)
    c_main = cv2.CascadeClassifier(str(hdir / "haarcascade_eye.xml"))
    c_alt = cv2.CascadeClassifier(str(hdir / "haarcascade_eye_tree_eyeglasses.xml"))
    return (None if c_main.empty() else c_main), (None if c_alt.empty() else c_alt)


def box_iou_xyxy(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Hitung IoU antara dua bounding box format [x1, y1, x2, y2]."""
    ix1 = max(float(box_a[0]), float(box_b[0]))
    iy1 = max(float(box_a[1]), float(box_b[1]))
    ix2 = min(float(box_a[2]), float(box_b[2]))
    iy2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def detect_open_eyes(
    frame_bgr: np.ndarray,
    face_box_px: Tuple[int, int, int, int],
    eye_main: Optional[cv2.CascadeClassifier],
    eye_alt: Optional[cv2.CascadeClassifier],
) -> List[Tuple[int, int, int, int]]:
    """
    Verifikasi mata terbuka pada zona mata wajah (22%-66% tinggi kotak wajah).
    Cepat (~2 ms) dan hanya menandai mata terbuka yang lolos syarat geometri & kontras.
    """
    if eye_main is None and eye_alt is None:
        return []

    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = face_box_px
    x1 = max(0, min(w_img - 1, x1))
    y1 = max(0, min(h_img - 1, y1))
    x2 = max(x1 + 1, min(w_img, x2))
    y2 = max(y1 + 1, min(h_img, y2))

    fw = x2 - x1
    fh = y2 - y1
    if fw < 60 or fh < 60:
        return []

    # Zona mata luas (22%-66% tinggi kotak) agar mata tidak terpotong bila kotak mencakup rambut/dagu
    ex1 = x1 + int(0.06 * fw)
    ex2 = x2 - int(0.06 * fw)
    ey1 = y1 + int(0.22 * fh)
    ey2 = y1 + int(0.66 * fh)
    roi_bgr = frame_bgr[ey1:ey2, ex1:ex2]
    if roi_bgr.size == 0:
        return []

    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    target_w = 180
    scale = target_w / max(1, gray.shape[1])
    target_h = max(36, int(round(gray.shape[0] * scale)))
    gray_norm = cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Tingkatkan kontras lokal ringan bila area mata redup atau kontras datar
    if float(np.mean(gray_norm)) < 105.0 or float(np.std(gray_norm)) < 40.0:
        gray_proc = eye_clahe_filter.apply(gray_norm)
    else:
        gray_proc = gray_norm

    def _run_cascade(cascade: Optional[cv2.CascadeClassifier], min_nb: int) -> List[Tuple[int, int, int, int]]:
        if cascade is None:
            return []
        raw = cascade.detectMultiScale(
            gray_proc,
            scaleFactor=1.08,
            minNeighbors=min_nb,
            minSize=(18, 14),
            maxSize=(72, 60),
        )
        valid: List[Tuple[float, Tuple[int, int, int, int]]] = []
        for rx, ry, rw, rh in raw:
            aspect = rw / max(1, rh)
            cx = rx + rw * 0.5
            cx_ratio = cx / max(1, target_w)
            cy_ratio = (ry + rh * 0.5) / max(1, target_h)

            if not (0.60 <= aspect <= 1.85 and 0.10 <= cx_ratio <= 0.90 and 0.12 <= cy_ratio <= 0.88):
                continue

            patch = gray_norm[ry : ry + rh, rx : rx + rw]
            if patch.size == 0 or float(np.std(patch)) < 9.0:
                continue

            # Hindari duplikat pada sisi mata yang sama
            if any(abs(cx - prev_cx) < 32.0 for prev_cx, _ in valid):
                continue

            gx1 = ex1 + int(round(rx / scale))
            gy1 = ey1 + int(round(ry / scale))
            gx2 = ex1 + int(round((rx + rw) / scale))
            gy2 = ey1 + int(round((ry + rh) / scale))
            valid.append((cx, (gx1, gy1, gx2, gy2)))

        valid.sort(key=lambda item: item[0])
        return [box for _, box in valid[:2]]

    eyes = _run_cascade(eye_main, min_nb=4)
    if not eyes:
        eyes = _run_cascade(eye_alt, min_nb=3)
    return eyes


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
        description="Sistem Deteksi Microsleep Real-Time - Mode Adaptif (Auto-CLAHE + Open-Eye Guard)"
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
        help=f"Ambang confidence dasar kelas Microsleep di low-light (default: {CONF_MICROSLEEP}).",
    )
    parser.add_argument(
        "--lum-clahe",
        type=float,
        default=LUM_CLAHE_THRESHOLD,
        help=f"Ambang luminansi kanal L untuk mengaktifkan Auto-CLAHE (default: {LUM_CLAHE_THRESHOLD}).",
    )
    parser.add_argument(
        "--weights-base",
        type=str,
        default=None,
        help="Opsional: path khusus bobot model Baseline (.pt / OpenVINO).",
    )
    parser.add_argument(
        "--weights-clahe",
        type=str,
        default=None,
        help="Opsional: path khusus bobot model CLAHE (.pt / OpenVINO).",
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


def run_adaptive():
    args = parse_args()
    conf_microsleep = float(args.conf_microsleep)
    lum_clahe_thresh = float(args.lum_clahe)

    model_base, model_clahe, base_path, clahe_path = load_adaptive_models(
        args.weights_base, args.weights_clahe
    )
    eye_main, eye_alt = load_eye_cascades()
    cap, is_live_cam = open_video_source(args.source)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS))
    if src_fps <= 1.0 or math.isnan(src_fps):
        src_fps = 30.0

    use_clahe = False
    open_eye_guard_on = True
    open_eye_hold = 0
    consecutive_closed_frames = 0
    miss_streak = 0
    closed_start_time = None
    alert_events_count = 0
    prev_alert_state = False
    max_closed_duration = 0.0
    frame_count = 0
    clahe_frames_count = 0
    fps_samples = []

    print("=== SISTEM DETEKSI MICROSLEEP REAL-TIME [MODE ADAPTIF + OPEN-EYE GUARD] ===")
    print(f"Model Base : {base_path}")
    print(f"Model CLAHE: {clahe_path}")
    print(f"Sumber     : {'Kamera ' + args.source if is_live_cam else args.source} ({actual_w}x{actual_h})")
    print(
        f"Konfigurasi: CONF_BASE={CONF_BASE}, CONF_MICROSLEEP={conf_microsleep:.2f} "
        f"(Terang +{BRIGHT_CONF_BOOST:.2f}), DURASI>={DURATION_THRESHOLD}s, AUTO-CLAHE<L {lum_clahe_thresh:.0f}"
    )
    print(f"Open-Eye   : {'AKTIF' if (eye_main or eye_alt) else 'NONAKTIF'} (tekan [e] untuk ON/OFF)")
    print("Kontrol    : [s] Screenshot | [[] / []] Turun/naikkan ambang | [e] Guard Mata | [q] Keluar\n")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame_count += 1
            t_frame_start = time.perf_counter()

            # 1. Prapemrosesan Adaptif (resize 640x640 + cek luminansi L -> Auto-CLAHE jika gelap)
            t_prep_start = time.perf_counter()
            frame_640 = cv2.resize(frame, IMG_SIZE, interpolation=cv2.INTER_LINEAR)
            lab = cv2.cvtColor(frame_640, cv2.COLOR_BGR2LAB)
            l_ch, a_ch, b_ch = cv2.split(lab)
            mean_lum = float(np.mean(l_ch))

            if use_clahe and mean_lum > (lum_clahe_thresh + LUM_HYSTERESIS):
                use_clahe = False
            elif not use_clahe and mean_lum < lum_clahe_thresh:
                use_clahe = True

            if use_clahe:
                l_clahe = clahe_filter.apply(l_ch)
                input_frame = cv2.cvtColor(cv2.merge((l_clahe, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
                active_model = model_clahe
                active_branch = "AUTO-CLAHE"
                clahe_frames_count += 1
            else:
                input_frame = frame_640
                active_model = model_base
                active_branch = "BASELINE"

            prep_ms = (time.perf_counter() - t_prep_start) * 1000.0

            # Ambang efektif: low-light tetap conf_microsleep (0.68), ruang terang +0.05 (0.73)
            eff_conf_microsleep = (
                min(0.95, round(conf_microsleep + BRIGHT_CONF_BOOST, 2))
                if (not use_clahe and mean_lum >= BRIGHT_LUM_THRESHOLD)
                else conf_microsleep
            )

            # 2. Inferensi Spasial YOLOv11n (agnostic_nms=False agar kelas Normal pesaing tetap terlihat)
            t_inf_start = time.perf_counter()
            results = active_model.predict(
                input_frame,
                imgsz=IMG_SIZE[0],
                conf=CONF_CANDIDATE,
                iou=IOU_NMS,
                agnostic_nms=False,
                verbose=False,
            )[0]
            inf_ms = (time.perf_counter() - t_inf_start) * 1000.0

            # 3. Ekstraksi Wajah Utama + Disambiguasi Kelas Normal + Open-Eye Guard
            detected_cls = None
            conf_score = 0.0
            raw_top_cls = -1
            raw_top_conf = 0.0
            best_box = None
            face_px = None
            open_eye_boxes: List[Tuple[int, int, int, int]] = []
            guard_note = ""

            if len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                confs = results.boxes.conf.cpu().numpy()
                clss = results.boxes.cls.cpu().numpy().astype(int)

                # Cari kotak wajah utama dengan confidence >= CONF_BASE
                strong_indices = [i for i, c_val in enumerate(confs) if float(c_val) >= CONF_BASE]
                if strong_indices:
                    raw_idx = max(strong_indices, key=lambda i: float(confs[i]))
                    primary_box = boxes[raw_idx]
                    raw_top_cls = int(clss[raw_idx])
                    raw_top_conf = float(confs[raw_idx])

                    # Kumpulkan skor kelas pesaing (Normal / Mengantuk / Pejam) pada wajah yang sama
                    same_face = [
                        i for i in range(len(boxes))
                        if i == raw_idx or box_iou_xyxy(primary_box, boxes[i]) >= 0.40
                    ]
                    class_best = {}
                    for i in same_face:
                        cid = int(clss[i])
                        cval = float(confs[i])
                        if cid not in class_best or cval > class_best[cid][0]:
                            class_best[cid] = (cval, boxes[i])

                    normal_score = class_best[0][0] if 0 in class_best else 0.0
                    drowsy_score = class_best[1][0] if 1 in class_best else 0.0
                    closed_score = class_best[2][0] if 2 in class_best else 0.0

                    # Koordinat wajah pada resolusi asli kamera untuk verifikasi mata terbuka
                    h_orig, w_orig = frame.shape[:2]
                    scale_x = w_orig / float(IMG_SIZE[0])
                    scale_y = h_orig / float(IMG_SIZE[1])
                    face_px = (
                        int(primary_box[0] * scale_x),
                        int(primary_box[1] * scale_y),
                        int(primary_box[2] * scale_x),
                        int(primary_box[3] * scale_y),
                    )

                    if open_eye_guard_on:
                        open_eye_boxes = detect_open_eyes(frame, face_px, eye_main, eye_alt)
                        if len(open_eye_boxes) > 0:
                            open_eye_hold = OPEN_EYE_HOLD_FRAMES
                        elif open_eye_hold > 0:
                            open_eye_hold -= 1
                    else:
                        open_eye_hold = 0

                    open_eyes_count = len(open_eye_boxes)

                    # Tentukan kelas final wajah utama
                    if raw_top_cls == 2:
                        # A. Cek apakah kandidat Pejam berada di bawah ambang efektif
                        if closed_score < eff_conf_microsleep:
                            if normal_score >= CONF_CANDIDATE and normal_score >= drowsy_score:
                                detected_cls = 0
                                conf_score = normal_score
                                best_box = class_best[0][1]
                            elif open_eye_guard_on and (open_eyes_count > 0 or open_eye_hold > 0):
                                detected_cls = 0
                                conf_score = max(normal_score, closed_score)
                                best_box = primary_box
                                guard_note = "Mata Terbuka"
                            elif drowsy_score >= CONF_BASE:
                                detected_cls = 1
                                conf_score = drowsy_score
                                best_box = class_best[1][1]
                            else:
                                detected_cls = 1
                                conf_score = closed_score
                                best_box = primary_box
                        # B. Cek kompetisi kelas Normal pada wajah yang sama (model ragu)
                        elif normal_score >= NORMAL_COMPETE_MIN and (closed_score - normal_score) < NORMAL_COMPETE_MARGIN:
                            detected_cls = 0
                            conf_score = normal_score
                            best_box = class_best[0][1]
                            guard_note = "Normal Pesaing"
                        # C. Open-Eye Guard: mata jelas terdeteksi terbuka oleh detektor mata
                        elif open_eye_guard_on and (
                            (open_eyes_count >= 2 and closed_score < EYE_VETO_2_MAX_CONF)
                            or (open_eyes_count == 1 and closed_score < EYE_VETO_1_MAX_CONF)
                            or (open_eye_hold > 0 and closed_score < 0.80)
                        ):
                            detected_cls = 0
                            conf_score = max(normal_score, 1.0 - closed_score + 0.5) if normal_score == 0.0 else normal_score
                            conf_score = min(0.99, conf_score)
                            best_box = primary_box
                            guard_note = "Mata Terbuka"
                        else:
                            detected_cls = 2
                            conf_score = closed_score
                            best_box = primary_box
                    else:
                        detected_cls = raw_top_cls
                        conf_score = raw_top_conf
                        best_box = primary_box
                else:
                    open_eye_hold = 0
            else:
                open_eye_hold = 0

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
                        ts = datetime.now().strftime("%H:%M:%S")
                        print(
                            f"[{ts}] PERINGATAN: MICROSLEEP TERVALIDASI! "
                            f"(Cabang: {active_branch}, Lum L={mean_lum:.1f}, Conf={conf_score:.2f})"
                        )
                    if consecutive_closed_frames % 5 == 0:
                        beep_alert_async()
            else:
                if consecutive_closed_frames > 0 and miss_streak < MAX_MISS_FRAMES:
                    miss_streak += 1
                    if is_live_cam and closed_start_time is not None:
                        closed_duration = time.perf_counter() - closed_start_time
                    else:
                        closed_duration = consecutive_closed_frames / src_fps
                    alert_active = prev_alert_state
                else:
                    if prev_alert_state:
                        ts = datetime.now().strftime("%H:%M:%S")
                        print(f"[{ts}] Mata terbuka kembali.")
                    consecutive_closed_frames = 0
                    miss_streak = 0
                    closed_start_time = None

            prev_alert_state = alert_active

            total_ms = (time.perf_counter() - t_frame_start) * 1000.0
            fps = (1000.0 / total_ms) if total_ms > 0.0 else 0.0
            if frame_count > 5:
                fps_samples.append(fps)

            # ------------------------------------------------------------------
            # VISUALISASI HUD (NORMAL / MENGANTUK / MATA TERPEJAM / MICROSLEEP)
            # ------------------------------------------------------------------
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
                elif detected_cls == 0:
                    color = CLASS_COLORS[0]
                    if guard_note:
                        label_text = f"Normal - {guard_note}"
                    else:
                        label_text = f"Normal / Mata Terbuka ({conf_score:.2f})"
                else:
                    color = CLASS_COLORS.get(detected_cls, (255, 255, 255))
                    label_text = f"{CLASS_NAMES.get(detected_cls, detected_cls)} ({conf_score:.2f})"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, label_text, (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2,
                )

            if use_clahe:
                light_tag = "GELAP -> AUTO-CLAHE AKTIF"
                light_col = (255, 200, 0)
            elif mean_lum < BRIGHT_LUM_THRESHOLD:
                light_tag = "LOW-LIGHT -> BASELINE"
                light_col = (0, 255, 0)
            else:
                light_tag = "TERANG -> BASELINE"
                light_col = (0, 220, 120)

            raw_name = CLASS_NAMES.get(raw_top_cls, "None")

            cv2.putText(
                frame,
                f"ADAPTIF [{active_branch}] | FPS: {fps:.1f} | Lum(L): {mean_lum:.0f} [{light_tag}]",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, light_col, 2,
            )
            cv2.putText(
                frame,
                f"Prep: {prep_ms:.2f} ms | Inf: {inf_ms:.2f} ms | Pejam: {closed_duration:.2f}s ({consecutive_closed_frames}f) | Alarm: {alert_events_count}x",
                (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
            )
            cv2.putText(
                frame,
                f"Raw Top-1: {raw_name} ({raw_top_conf:.2f}) | Ambang: {eff_conf_microsleep:.2f} ([ / ]) | CLAHE<L{lum_clahe_thresh:.0f}",
                (20, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 230, 255), 1,
            )

            if alert_active:
                cv2.rectangle(frame, (20, 112), (690, 166), (0, 0, 255), -1)
                cv2.putText(
                    frame, "PERINGATAN: MICROSLEEP TERVALIDASI (>= 1,5s)!",
                    (30, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2,
                )

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                OUT_SNAP_DIR.mkdir(parents=True, exist_ok=True)
                snap_file = OUT_SNAP_DIR / f"snap_adaptif_{active_branch.lower()}_{frame_count:04d}.jpg"
                cv2.imwrite(str(snap_file), frame)
                print(f"[INFO] Tangkapan layar tersimpan: {snap_file}")
            elif key == ord("["):
                conf_microsleep = max(0.40, round(conf_microsleep - 0.05, 2))
                print(f"[INFO] Ambang dasar CONF_MICROSLEEP diturunkan menjadi: {conf_microsleep:.2f}")
            elif key == ord("]"):
                conf_microsleep = min(0.90, round(conf_microsleep + 0.05, 2))
                print(f"[INFO] Ambang dasar CONF_MICROSLEEP dinaikkan menjadi: {conf_microsleep:.2f}")
            elif key == ord("e"):
                open_eye_guard_on = not open_eye_guard_on
                open_eye_hold = 0
                print(f"[INFO] Open-Eye Guard: {'AKTIF' if open_eye_guard_on else 'NONAKTIF'}")
            elif key == ord("q"):
                break

            if frame_count > 5:
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    avg_fps = float(np.mean(fps_samples)) if fps_samples else 0.0
    clahe_pct = (clahe_frames_count / frame_count * 100.0) if frame_count > 0 else 0.0
    print("\n=== RINGKASAN SESI DETEKSI MICROSLEEP (MODE ADAPTIF) ===")
    print(f"Total Frame         : {frame_count}")
    print(f"Rata-rata FPS       : {avg_fps:.2f} FPS")
    print(f"Penggunaan CLAHE    : {clahe_frames_count} frame ({clahe_pct:.1f}%)")
    print(f"Durasi Pejam Maks.  : {max_closed_duration:.2f} detik")
    print(f"Total Alarm Aktif   : {alert_events_count}x")


if __name__ == "__main__":
    run_adaptive()