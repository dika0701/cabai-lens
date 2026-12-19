# ChilliLens AI v2.0 — Sahabat Petani Cabai Indonesia (Streamlit)

Aplikasi Web Lens berbasis **Streamlit**, **Computer Vision (OpenCV)**, **Deep Learning (CNN MobileNetV2)**, dan **Explainable AI (Grad-CAM)** untuk mendeteksi kondisi daun cabai (`Healthy`, `Leaf Curl Virus`, `Yellowish`) beserta estimasi tingkat keparahan, riwayat kebun SQLite, dan ensiklopedia 8 penyakit/hama cabai.

## Arsitektur File

- `streamlit_app.py` — Aplikasi utama Streamlit (Pindai Daun, Riwayat Kebun, Ensiklopedia)
- `cv_engine.py` — Mesin OpenCV (RGB → Grayscale → Thresholding + Otsu → Cropping → Histogram 256 bin → HSV Klorosis → Tekstur Canny/Laplacian → Guard Bukan Daun → Grad-CAM)
- `database.py` — Basis data lokal SQLite (`chillilens.db`) untuk riwayat pemeriksaan, catatan blok lahan, tren 7 hari, dan ekspor CSV
- `knowledge_base.py` — Basis pengetahuan agronomi 3 kelas AI + 5 kelas tambahan dari dataset Kaggle
- `app.py` & `templates/` — Versi Flask (tetap tersedia sebagai arsip)

## Cara Menjalankan (Streamlit)

1. Klik ganda pintasan Desktop **ChilliLens - Sahabat Petani**, atau
2. Di Terminal VS Code jalankan:
   ```powershell
   streamlit run streamlit_app.py
   ```
3. Buka browser di: http://localhost:8501
