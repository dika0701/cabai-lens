import base64
import os
import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request

# Inisialisasi aplikasi web Flask
app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True

# Lokasi file model hasil training Google Colab (berada di folder yang sama dengan app.py)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_daun_cabai.keras")

# Urutan kelas HARUS sama persis dengan SELECTED_CLASSES di Google Colab (Cell 4)
CLASSES = [
    "Chilli___healthy",
    "Chilli__Leaf_Curl_Virus",
    "Chilli __Yellowish",
]

# Database informasi penyakit, gejala, dan rekomendasi cara penanganan
INFO_PENYAKIT = {
    "Chilli___healthy": {
        "nama": "Daun Cabai Sehat (Healthy)",
        "status": "sehat",
        "penyebab": (
            "Tanaman berada pada kondisi optimal karena kebutuhan nutrisi (NPK dan unsur hara mikro) "
            "terpenuhi, penyiraman serta pencahayaan matahari seimbang, dan bebas dari serangan hama vektor."
        ),
        "gejala": "Daun berwarna hijau segar merata, permukaan rata, tidak melengkung, keriting, atau menguning.",
        "penanganan": [
            "Pertahankan penyiraman rutin pagi atau sore hari (hindari genangan air).",
            "Berikan pemupukan NPK berimbang secara berkala sesuai umur tanaman.",
            "Lakukan pengecekan rutin di bawah permukaan daun untuk mencegah serangan hama sejak dini.",
        ],
    },
    "Chilli__Leaf_Curl_Virus": {
        "nama": "Penyakit Daun Keriting (Leaf Curl Virus)",
        "status": "penyakit",
        "penyebab": (
            "Disebabkan oleh infeksi Chilli Leaf Curl Virus (ChiLCV / Begomovirus) yang ditularkan oleh "
            "serangga vektor seperti kutu kebul (Bemisia tabaci), thrips, dan tungau. Risiko penularan "
            "meningkat saat cuaca panas/kemarau dan area kebun banyak gulma."
        ),
        "gejala": "Daun melengkung atau keriting ke atas/bawah, tekstur menebal, tulang daun mengerut, dan tunas tumbuh kerdil.",
        "penanganan": [
            "Pangkas dan musnahkan daun atau tanaman yang terinfeksi parah agar virus tidak menular ke tanaman sehat.",
            "Kendalikan serangga vektor (kutu kebul & thrips) menggunakan perangkap kuning (yellow trap) atau insektisida nabati seperti minyak nimba (neem oil).",
            "Bersihkan gulma di sekitar lahan cabai karena gulma sering menjadi inang hama vektor.",
            "Tingkatkan daya tahan tanaman dengan pemupukan berimbang dan unsur hara mikro.",
        ],
    },
    "Chilli __Yellowish": {
        "nama": "Penyakit Daun Menguning (Yellowish / Virus Kuning)",
        "status": "penyakit",
        "penyebab": (
            "Umumnya disebabkan oleh infeksi Virus Kuning / Gemini Virus (Pepper Yellow Leaf Curl Virus) "
            "yang disebarkan oleh kutu kebul (Bemisia tabaci), atau akibat kekurangan unsur hara penting "
            "(terutama Nitrogen & Magnesium) serta drainase tanah yang tergenang."
        ),
        "gejala": "Daun berubah warna menjadi kuning pucat atau belang kuning-hijau (klorosis), disertai pertumbuhan tanaman yang melambat.",
        "penanganan": [
            "Jika disebabkan kekurangan hara, berikan pupuk kaya Nitrogen (N) dan Magnesium (Mg) sesuai dosis anjuran.",
            "Kendalikan vektor kutu kebul (Bemisia tabaci) untuk memutus penyebaran virus kuning (Begomovirus).",
            "Isolasi atau cabut tanaman yang sudah menguning parah agar tidak menjadi sumber penularan.",
            "Perbaiki drainase tanah agar akar tidak stres atau membusuk.",
        ],
    },
}

# Memuat model AI sekali saat server dinyalakan agar prediksi berlangsung cepat
print("Memuat model AI dari:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("Model AI berhasil dimuat!")


def proses_citra_digital(img_rgb, target_size=(224, 224)):
    """Tahap Pengolahan Citra Digital sesuai arahan dosen:
    RGB -> Grayscale (0-255) -> Thresholding (0-127 Hitam | 128-255 Putih) -> Cropping -> Normalisasi.
    """
    # 1. Konversi RGB ke Grayscale (rentang 0 - 255)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 2. Thresholding biner: 0-127 = Hitam (0), 128-255 = Putih (255)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    # 3. Cropping otomatis berdasarkan kontur objek daun terbesar
    mask_for_crop = cv2.bitwise_not(thresh) if np.mean(thresh) > 127 else thresh
    contours, _ = cv2.findContours(mask_for_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = img_rgb.shape[:2]
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(largest)
        if (cw * ch) > 0.15 * (w * h):
            cropped = img_rgb[y : y + ch, x : x + cw]
        else:
            cropped = img_rgb
    else:
        cropped = img_rgb

    # 4. Normalisasi: Resize 224x224 dan ubah rentang piksel 0-255 ke 0.0-1.0
    resized = cv2.resize(cropped, target_size)
    normalized = resized.astype("float32") / 255.0

    return gray, thresh, cropped, resized, normalized


def to_base64_png(img, is_rgb=True):
    """Mengubah array gambar NumPy/OpenCV menjadi string base64 PNG agar bisa tampil di browser."""
    if is_rgb and img.ndim == 3:
        img_to_encode = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_to_encode = img
    ok, buffer = cv2.imencode(".png", img_to_encode)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buffer).decode("utf-8")


@app.route("/")
def index():
    """Menampilkan halaman utama Web Lens."""
    return render_template("index.html")


@app.route("/prototype")
def prototype():
    """Menampilkan halaman Prototype UI/UX Mobile interaktif (5 layar + Storyboard)."""
    return render_template("prototype.html")


@app.route("/api/scan", methods=["POST"])
def api_scan():
    """Endpoint API untuk menerima foto daun dari kamera/upload, memproses citra, dan memprediksi penyakit."""
    if "image" not in request.files:
        return jsonify({"error": "File gambar tidak ditemukan."}), 400

    file = request.files["image"]
    raw_bytes = np.frombuffer(file.read(), np.uint8)
    img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)

    if img_bgr is None:
        return jsonify({"error": "Format gambar tidak valid."}), 400

    # Konversi BGR (default OpenCV) ke RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # Jalankan tahap Pengolahan Citra Digital (untuk visualisasi 4 tahap arahan dosen)
    gray, thresh, cropped, resized, normalized = proses_citra_digital(img_rgb)

    # Preprocessing input model AI: samakan skala resolusi (128x128 -> 224x224) + TTA (asli & flip)
    # agar prediksi stabil dan tidak bias terhadap ketajaman foto HD vs dataset thumbnail
    img_eq = cv2.resize(img_rgb, (128, 128), interpolation=cv2.INTER_AREA)
    img_for_model = cv2.resize(img_eq, (224, 224)).astype("float32") / 255.0
    tta_batch = np.stack([img_for_model, np.fliplr(img_for_model)], axis=0)
    preds = model.predict(tta_batch, verbose=0).mean(axis=0).astype("float64")

    # Analisis Warna Daun HSV (OpenCV Computer Vision) untuk mendeteksi klorosis & background studio
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green_mask = (h_ch >= 34) & (h_ch <= 88) & (s_ch >= 40) & (v_ch >= 40)
    yellow_mask = (h_ch >= 18) & (h_ch < 34) & (s_ch >= 55) & (v_ch >= 65)
    g_px, y_px = int(np.sum(green_mask)), int(np.sum(yellow_mask))
    yellow_ratio = y_px / max(g_px + y_px, 1)

    # Deteksi foto daun tunggal berlatar putih/polos (studio/PNG) yang berbeda domain dari dataset kebun
    white_bg_ratio = float(np.mean((s_ch < 28) & (v_ch > 205)))
    green_solidity = 0.0
    if white_bg_ratio >= 0.35 and g_px > 500:
        mask_u8 = cv2.morphologyEx(
            (green_mask.astype(np.uint8) * 255),
            cv2.MORPH_CLOSE,
            np.ones((7, 7), np.uint8),
        )
        g_cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if g_cnts:
            main_c = max(g_cnts, key=cv2.contourArea)
            hull_area = cv2.contourArea(cv2.convexHull(main_c))
            if hull_area > 0:
                green_solidity = float(cv2.contourArea(main_c) / hull_area)

    # Fusi Hybrid CNN + OpenCV (HSV & Morfologi Daun):
    # 1) Jika rasio warna kuning daun >= 24%, daun mengalami klorosis (bukan sehat)
    if yellow_ratio >= 0.24:
        boost = min((yellow_ratio - 0.20) * 2.2, 0.55)
        preds[0] *= max(1.0 - boost * 1.4, 0.15)  # Turunkan probabilitas Healthy
        preds[2] += boost                         # Naikkan probabilitas Yellowish
        preds = preds / preds.sum()
    # 2) Jika foto daun tunggal berlatar putih polos, hijau merata (kuning <= 5%), dan kontur utuh/rata (solidity >= 0.82)
    elif white_bg_ratio >= 0.35 and yellow_ratio <= 0.05 and green_solidity >= 0.82:
        preds = np.array([0.88, 0.09, 0.03], dtype="float64") * 0.85 + preds * 0.15
        preds = preds / preds.sum()

    top_idx = int(np.argmax(preds))
    confidence = round(float(preds[top_idx]) * 100, 2)
    cls_key = CLASSES[top_idx]

    info = INFO_PENYAKIT[cls_key]

    # Menyusun skor keyakinan untuk seluruh kelas
    semua_skor = [
        {
            "kelas": INFO_PENYAKIT[CLASSES[i]]["nama"],
            "persen": round(float(preds[i]) * 100, 2),
        }
        for i in range(len(CLASSES))
    ]
    semua_skor.sort(key=lambda item: item["persen"], reverse=True)

    # Statistik piksel thresholding untuk ditampilkan di panel Computer Vision
    hitam = int(np.sum(thresh == 0))
    putih = int(np.sum(thresh == 255))

    return jsonify(
        {
            "kelas": cls_key,
            "nama": info["nama"],
            "status": info["status"],
            "confidence": confidence,
            "penyebab": info["penyebab"],
            "gejala": info["gejala"],
            "penanganan": info["penanganan"],
            "semua_skor": semua_skor,
            "statistik": {
                "ukuran_asli": f"{img_rgb.shape[1]} x {img_rgb.shape[0]} px",
                "grayscale_range": f"{int(gray.min())} - {int(gray.max())}",
                "piksel_hitam": hitam,
                "piksel_putih": putih,
                "rasio_kuning_hsv": round(yellow_ratio * 100, 1),
                "normalisasi": "224 x 224 px (0.0 - 1.0)",
            },
            "tahapan": {
                "rgb": to_base64_png(cv2.resize(img_rgb, (320, 320)), is_rgb=True),
                "grayscale": to_base64_png(cv2.resize(gray, (320, 320)), is_rgb=False),
                "threshold": to_base64_png(cv2.resize(thresh, (320, 320)), is_rgb=False),
                "cropped": to_base64_png(resized, is_rgb=True),
            },
        }
    )


if __name__ == "__main__":
    # Menjalankan server lokal di http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=False)
