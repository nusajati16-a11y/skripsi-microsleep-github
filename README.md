# Skripsi_Nusa_Microsleep

Repositori kode sumber, bobot model final, dan log hasil evaluasi untuk penelitian deteksi microsleep berbasis YOLOv11n dan CLAHE pada kondisi minim cahaya.

## Struktur Folder

- `02_dataset_raw/` — Catatan sumber dataset dan daftar pembagian data 70:15:15 (`*.csv`).
- `03_dataset_clahe/` — Konfigurasi dataset (`data_baseline.yaml` dan `data_clahe.yaml`).
- `04_models_weights/` — Bobot model terbaik (`best_baseline.pt` dan `best_clahe.pt`).
- `05_prototype_code/` — Skrip kurasi data, CLAHE, evaluasi E1–E3, dan prototipe real-time.
- `06_experiment_logs/` — Log hasil eksperimen, FPS, audit kesalahan, dan uji statistik (`*.csv`, `*.yaml`).
- `08_figures_tables/` — Grafik hasil pelatihan, confusion matrix, dan visualisasi evaluasi.

> **Catatan Dataset:** Citra mentah dan file `.zip` dari Kaggle/Roboflow tidak diunggah karena ukuran file dan lisensi pihak ketiga. Daftar pembagian dan sumber data tersedia pada file CSV di folder `02_dataset_raw/`.

## Cara Menjalankan Singkat

1. Instal pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan prototipe deteksi microsleep dari folder utama:
   ```bash
   python 05_prototype_code/prototype_microsleep_realtime.py
   ```
