# ChilliLens AI — Deteksi Penyakit Daun Cabai

Aplikasi Web Lens berbasis **Computer Vision (OpenCV)** dan **Deep Learning (CNN MobileNetV2)** untuk mendeteksi penyakit daun cabai (`Healthy`, `Leaf Curl Virus`, `Yellowish`) beserta rekomendasi cara penanganannya.

## Struktur Folder
- `app.py` — Backend Flask + Pengolahan Citra Digital OpenCV (RGB → Grayscale → Thresholding → Cropping & Normalisasi) + Prediksi Model AI
- `templates/index.html` — Antarmuka Web Lens (Kamera Live & Upload Foto + Visualisasi 4 Tahap Citra Digital)
- `model_daun_cabai.keras` — Model CNN hasil training Google Colab
- `requirements.txt` — Daftar library Python

## Cara Menjalankan di VS Code
1. Buka folder `deteksi-daun-cabai` di VS Code.
2. Buka Terminal VS Code (`Ctrl + ~`), lalu jalankan:
   ```bash
   python app.py
   ```
3. Tunggu beberapa detik sampai muncul tulisan `Running on http://127.0.0.1:5000`.
4. Buka browser dan akses: http://127.0.0.1:5000
