---
title: Klasifikasi Daun Tomat
sdk: docker
app_port: 7860
---
# Klasifikasi Penyakit Daun Tomat (MobileNetV2)

UI web (HTML + Flask) yang memanggil model `mobilenetv2_tomat_finetuned.keras`.
Kelas: healthy, leaf mold, yellow leaf curl virus.

## Menjalankan
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python app.py
```
Buka http://127.0.0.1:5000

## Struktur
- `app.py` : server Flask, endpoint `POST /predict`, Grad-CAM
- `templates/index.html` : antarmuka
- `model/` : file model `.keras` dan `class_names.json`

## Pipeline inferensi
ROI crop tengah (UI) -> resize bilinear 224x224x3 -> normalisasi ([-1,1], `PREPROCESS=mobilenet`)
-> MobileNetV2 -> GAP -> Dropout -> Dense softmax (3 kelas) -> confidence & Grad-CAM (`out_relu`).

Ubah normalisasi bila training berbeda: `set PREPROCESS=01` (Windows) / `PREPROCESS=01 python app.py`.
