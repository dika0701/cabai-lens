"""ChilliLens — Aplikasi Deteksi Penyakit Daun Cabai (Streamlit Lens Edition).

Fokus penuh pada pemindaian daun cabai ala Google Lens yang akurat:
- Latar foto perkebunan cabai Indonesia yang jernih (via static serving ringan untuk mobile)
- Tipografi resmi Apple (Apple New York & SF Pro Rounded) dengan teks putih kontras tinggi
- Motion animasi CSS halus yang ringan di HP (GPU-accelerated + prefers-reduced-motion)
- Inferensi AI akurat: 4-View Leaf-Cropped TTA MobileNetV2 + Analisis HSV & Morfologi + Guard Bukan Daun
"""

import os
import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

from cv_engine import (
    analyze_hsv_and_texture,
    estimate_severity,
    smart_leaf_crop,
)
from knowledge_base import INFO_PENYAKIT

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_daun_cabai.keras")

CLASSES = [
    "Chilli___healthy",
    "Chilli__Leaf_Curl_Virus",
    "Chilli __Yellowish",
]

st.set_page_config(
    page_title="ChilliLens — Deteksi Penyakit Daun Cabai",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Menyiapkan model AI ChilliLens...")
def load_ai_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def inject_lens_theme():
    st.markdown(
        """
        <style>
        /* Font resmi Apple disajikan langsung dari /app/static/fonts/ (ringan & ter-cache di browser) */
        @font-face {
            font-family: 'Apple New York';
            src: url('/app/static/fonts/NewYorkLarge-Semibold.otf') format('opentype');
            font-weight: 600; font-display: swap;
        }
        @font-face {
            font-family: 'Apple New York';
            src: url('/app/static/fonts/NewYorkLarge-Bold.otf') format('opentype');
            font-weight: 700; font-display: swap;
        }
        @font-face {
            font-family: 'SF Pro Rounded';
            src: url('/app/static/fonts/SF-Pro-Rounded-Regular.otf') format('opentype');
            font-weight: 400; font-display: swap;
        }
        @font-face {
            font-family: 'SF Pro Rounded';
            src: url('/app/static/fonts/SF-Pro-Rounded-Semibold.otf') format('opentype');
            font-weight: 600; font-display: swap;
        }
        @font-face {
            font-family: 'SF Pro Rounded';
            src: url('/app/static/fonts/SF-Pro-Rounded-Bold.otf') format('opentype');
            font-weight: 700; font-display: swap;
        }

        /* Animasi ringan GPU-accelerated (tidak memberatkan HP) */
        @keyframes fadeUpSoft {
            from { opacity: 0; transform: translate3d(0, 14px, 0); }
            to   { opacity: 1; transform: translate3d(0, 0, 0); }
        }
        @keyframes pulseDot {
            0%, 100% { opacity: 1; transform: scale(1); }
            50%      { opacity: 0.55; transform: scale(0.84); }
        }
        @keyframes barGrow {
            from { transform: scaleX(0); }
            to   { transform: scaleX(1); }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                transition-duration: 0.01ms !important;
            }
        }

        /* Sembunyikan chrome & sidebar bawaan Streamlit */
        header[data-testid="stHeader"],
        section[data-testid="stSidebar"],
        div[data-testid="stSidebarCollapsedControl"],
        #MainMenu, footer {
            display: none !important;
        }

        .stApp {
            background-image:
              linear-gradient(180deg, rgba(10, 24, 15, 0.24) 0%, rgba(10, 24, 15, 0.36) 55%, rgba(8, 18, 12, 0.54) 100%),
              url('/app/static/bg-kebun-cabai.jpg');
            background-size: cover;
            background-attachment: fixed;
            background-position: center;
            font-family: 'SF Pro Rounded', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #ffffff !important;
        }

        html, body, [class*="css"], .stMarkdown, .stMarkdown p, .stMarkdown li,
        .stRadio label, .stRadio p, .stCaption, [data-testid="stCaptionContainer"],
        [data-testid="stWidgetLabel"] p {
            font-family: 'SF Pro Rounded', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #ffffff !important;
        }

        h1, h2, h3, .apple-serif {
            font-family: 'Apple New York', Georgia, serif !important;
            letter-spacing: -0.01em;
            color: #ffffff !important;
        }

        .block-container {
            max-width: 1180px !important;
            padding-top: 1.3rem !important;
            padding-bottom: 3rem !important;
        }

        /* Header Kaca Transparan */
        .lens-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            flex-wrap: wrap;
            padding: 13px 22px;
            margin-bottom: 18px;
            background: rgba(14, 30, 20, 0.50);
            backdrop-filter: blur(16px) saturate(140%);
            -webkit-backdrop-filter: blur(16px) saturate(140%);
            border: 1px solid rgba(255, 255, 255, 0.32);
            border-radius: 999px;
            color: #ffffff;
            box-shadow: 0 14px 36px rgba(6, 18, 10, 0.28);
            animation: fadeUpSoft 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .lens-brand-title {
            font-family: 'Apple New York', Georgia, serif !important;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.05;
            color: #ffffff;
        }
        .lens-brand-sub {
            font-size: 0.78rem;
            color: rgba(242, 250, 245, 0.88);
            font-weight: 500;
        }
        .lens-ready {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 7px 15px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.34);
            color: #ffffff;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .lens-dot {
            width: 8px; height: 8px; border-radius: 50%;
            background: #86efac; box-shadow: 0 0 10px rgba(134, 239, 172, 0.95);
            display: inline-block;
            animation: pulseDot 2s ease-in-out infinite;
        }

        /* Hero Text */
        .lens-hero {
            color: #ffffff;
            text-shadow: 0 4px 24px rgba(6, 18, 10, 0.65);
            margin-bottom: 20px;
            max-width: 70ch;
            animation: fadeUpSoft 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.06s both;
        }
        .lens-hero h1 {
            color: #ffffff !important;
            font-size: clamp(1.85rem, 3.8vw, 2.8rem);
            font-weight: 600;
            line-height: 1.15;
            margin-bottom: 6px;
        }
        .lens-hero p {
            color: rgba(250, 253, 250, 0.95) !important;
            font-size: 1rem;
            font-weight: 500;
        }

        /* Pastikan kedua kolom tidak melar menjadi kotak kosong! */
        div[data-testid="stHorizontalBlock"] {
            align-items: flex-start !important;
            gap: 22px !important;
        }

        div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            background: rgba(14, 30, 20, 0.52) !important;
            backdrop-filter: blur(16px) saturate(135%) !important;
            -webkit-backdrop-filter: blur(16px) saturate(135%) !important;
            border: 1px solid rgba(255, 255, 255, 0.30) !important;
            border-radius: 22px !important;
            padding: 20px 22px !important;
            box-shadow: 0 20px 48px rgba(6, 18, 10, 0.32) !important;
            height: fit-content !important;
            align-self: flex-start !important;
            animation: fadeUpSoft 0.7s cubic-bezier(0.22, 1, 0.36, 1) 0.12s both;
            transition: border-color 0.25s ease, transform 0.25s ease;
        }

        /* File Uploader */
        section[data-testid="stFileUploaderDropzone"] {
            background: rgba(255, 255, 255, 0.92) !important;
            border: 1.5px dashed rgba(26, 86, 52, 0.45) !important;
            border-radius: 16px !important;
        }
        section[data-testid="stFileUploaderDropzone"] * {
            color: #16291e !important;
        }
        div[data-testid="stFileUploaderFile"] {
            background: rgba(255, 255, 255, 0.90) !important;
            border-radius: 12px !important;
            padding: 4px 10px !important;
        }
        div[data-testid="stFileUploaderFile"] * {
            color: #16291e !important;
        }

        /* Tab Perawatan: Paksa teks putih terang di seluruh selector Streamlit/BaseWeb */
        div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
            background: rgba(10, 24, 15, 0.56) !important;
            border: 1px solid rgba(255, 255, 255, 0.26) !important;
            border-radius: 14px !important;
            padding: 5px 8px !important;
            gap: 4px !important;
        }
        div[data-testid="stTabs"] button[role="tab"],
        div[data-testid="stTabs"] button[role="tab"] p,
        div[data-testid="stTabs"] button[role="tab"] span,
        div[data-testid="stTabs"] button[role="tab"] div,
        div[data-testid="stTabs"] button[data-baseweb="tab"] [data-testid="stMarkdownContainer"] p {
            color: rgba(255, 255, 255, 0.90) !important;
            font-weight: 600 !important;
        }
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"],
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p,
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] span,
        div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] div,
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] [data-testid="stMarkdownContainer"] p {
            color: #86efac !important;
            font-weight: 700 !important;
        }
        div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
            background-color: #86efac !important;
        }

        /* Tombol Utama */
        .stButton > button {
            border-radius: 999px !important;
            font-weight: 700 !important;
            padding: 0.65rem 1.35rem !important;
            transition: transform 0.16s ease, box-shadow 0.22s ease !important;
        }
        .stButton > button:hover:not(:disabled) {
            transform: translateY(-1px);
        }
        .stButton > button:active:not(:disabled) {
            transform: scale(0.97);
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #34d399 0%, #10b981 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.35) !important;
            color: #062816 !important;
            box-shadow: 0 10px 26px rgba(16, 185, 129, 0.32) !important;
        }
        .stButton > button[kind="primary"] p {
            color: #062816 !important;
            font-weight: 800 !important;
        }
        .stButton > button:disabled {
            opacity: 0.45 !important;
        }

        /* Kartu Internal di Panel Kanan */
        .lens-card-dark {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.30);
            border-radius: 18px;
            padding: 15px 17px;
            margin-bottom: 12px;
            color: #ffffff;
            animation: fadeUpSoft 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .lens-card-dark h2, .lens-card-dark h3, .lens-card-dark b, .lens-card-dark p {
            color: #ffffff !important;
        }

        .pill {
            display: inline-block; padding: 4px 12px; border-radius: 999px;
            font-size: 0.76rem; font-weight: 700; margin-bottom: 6px;
        }
        .pill-sehat { background: #22c55e; color: #052e16 !important; }
        .pill-penyakit { background: #ef4444; color: #ffffff !important; }
        .pill-ragu { background: #f59e0b; color: #1c1917 !important; }

        /* Grafik Persentase Sehat vs Penyakit */
        .chart-card {
            background: rgba(10, 24, 15, 0.50);
            border: 1px solid rgba(255, 255, 255, 0.28);
            border-radius: 18px;
            padding: 14px 16px;
            margin-bottom: 12px;
            animation: fadeUpSoft 0.55s cubic-bezier(0.22, 1, 0.36, 1) 0.05s both;
        }
        .chart-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #ffffff;
            margin-bottom: 8px;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 6px;
        }
        .stacked-track {
            height: 14px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            overflow: hidden;
            display: flex;
            margin-bottom: 12px;
            border: 1px solid rgba(255, 255, 255, 0.24);
        }
        .stacked-sehat {
            height: 100%;
            background: linear-gradient(90deg, #22c55e, #86efac);
            transform-origin: left center;
            animation: barGrow 0.7s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .stacked-sakit {
            height: 100%;
            background: linear-gradient(90deg, #f59e0b, #ef4444);
            transform-origin: left center;
            animation: barGrow 0.7s cubic-bezier(0.22, 1, 0.36, 1) 0.08s both;
        }
        .bar-row { margin-bottom: 9px; }
        .bar-row:last-child { margin-bottom: 0; }
        .bar-meta {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            font-weight: 600;
            color: rgba(255, 255, 255, 0.96);
            margin-bottom: 4px;
        }
        .bar-track {
            height: 9px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.16);
            overflow: hidden;
        }
        .bar-fill-green, .bar-fill-warn, .bar-fill-red {
            height: 100%;
            border-radius: 999px;
            transform-origin: left center;
            animation: barGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
        }
        .bar-fill-green { background: linear-gradient(90deg, #22c55e, #86efac); }
        .bar-fill-warn { background: linear-gradient(90deg, #fbbf24, #f97316); }
        .bar-fill-red { background: linear-gradient(90deg, #f97316, #ef4444); }

        .cause-box {
            background: rgba(254, 245, 224, 0.94);
            border: 1px solid rgba(255, 255, 255, 0.5);
            border-radius: 16px;
            padding: 13px 16px;
            margin-bottom: 10px;
            color: #2b1d07 !important;
            animation: fadeUpSoft 0.6s cubic-bezier(0.22, 1, 0.36, 1) 0.1s both;
        }
        .cause-box * { color: #2b1d07 !important; }

        .symptom-box {
            background: rgba(235, 247, 252, 0.94);
            border: 1px solid rgba(255, 255, 255, 0.5);
            border-radius: 16px;
            padding: 13px 16px;
            margin-bottom: 10px;
            color: #102b38 !important;
            animation: fadeUpSoft 0.6s cubic-bezier(0.22, 1, 0.36, 1) 0.14s both;
        }
        .symptom-box * { color: #102b38 !important; }

        /* Optimasi Mobile: ringan, tanpa fixed-bg lag & blur ringan */
        @media (max-width: 768px) {
            .stApp { background-attachment: scroll !important; }
            .lens-topbar {
                border-radius: 20px !important;
                backdrop-filter: blur(8px) !important;
                -webkit-backdrop-filter: blur(8px) !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
                backdrop-filter: blur(8px) !important;
                -webkit-backdrop-filter: blur(8px) !important;
                padding: 15px 14px !important;
                border-radius: 18px !important;
            }
            .block-container {
                padding-left: 0.75rem !important;
                padding-right: 0.75rem !important;
                padding-top: 0.85rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_topbar():
    st.markdown(
        """
        <div class="lens-topbar">
          <div>
            <div class="lens-brand-title">ChilliLens</div>
            <div class="lens-brand-sub">Sahabat Petani Cabai Indonesia</div>
          </div>
          <span class="lens-ready"><span class="lens-dot"></span>AI Siap Memindai Daun</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def run_lens_prediction(img_rgb, model):
    """Pipeline Lens Akurat:
    1. Smart Leaf Crop berbasis vegetasi HSV
    2. 4-View TTA (Full + Flip + LeafCrop + LeafCrop Flip) pada skala seragam 128->224
    3. Guard Out-of-Domain (bukan daun)
    4. Fusi Hybrid CNN + HSV Klorosis + Morfologi Latar Putih (khusus daun bersih tanpa bercak cokelat)
    5. Estimasi Tingkat Keparahan
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    feat = analyze_hsv_and_texture(img_rgb, gray)
    crop = smart_leaf_crop(img_rgb)

    views = []
    for im in (img_rgb, crop):
        eq = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
        r = cv2.resize(eq, (224, 224)).astype("float32") / 255.0
        views.append(r)
        views.append(np.fliplr(r))

    preds = model.predict(np.stack(views, axis=0), verbose=0).mean(axis=0).astype("float64")

    if not feat["is_non_leaf"]:
        yr = feat["yellow_ratio"]
        wr = feat["white_bg_ratio"]
        br = feat.get("brown_ratio", 0.0)
        if yr >= 0.24:
            boost = min((yr - 0.20) * 2.2, 0.55)
            preds[0] *= max(1.0 - boost * 1.4, 0.15)
            preds[2] += boost
            preds /= preds.sum()
        elif wr >= 0.35 and yr <= 0.05 and br < 0.025 and feat["green_solidity"] >= 0.82:
            preds = np.array([0.88, 0.09, 0.03], dtype="float64") * 0.85 + preds * 0.15
            preds /= preds.sum()

    top_idx = int(np.argmax(preds))
    confidence = round(float(preds[top_idx]) * 100, 2)
    cls_key = CLASSES[top_idx]

    if feat["is_non_leaf"]:
        status = "bukan_daun"
        nama = "Gambar Belum Terdeteksi sebagai Daun Cabai"
        penyebab = (
            f"Area vegetasi daun pada foto terlalu kecil ({round(feat['vegetation_ratio'] * 100, 1)}%), "
            "sehingga sistem menahan diagnosis agar tetap akurat."
        )
        gejala = "Objek utama tampak bukan daun cabai, terlalu jauh, atau pencahayaan terlalu gelap."
        info = {
            "penanganan": [
                "Dekatkan kamera ke 1–3 helai daun cabai di bawah cahaya alami yang terang.",
                "Pastikan daun memenuhi sebagian besar area tengah foto.",
            ],
            "organik": [],
            "kimiawi": [],
            "pencegahan": [],
            "estimasi_pulih": "-",
        }
        severity = {
            "level": "Perlu Foto Ulang",
            "kode": "ragu",
            "skor": 0,
            "urgensi": "Ambil ulang foto daun",
            "deskripsi": "Area daun cabai belum terdeteksi memadai.",
        }
    else:
        info = INFO_PENYAKIT[cls_key]
        status = info["status"]
        nama = info["nama"]
        penyebab = info["penyebab"]
        gejala = info["gejala"]
        severity = estimate_severity(cls_key, feat["yellow_ratio"], confidence, feat["edge_density"])

    return {
        "nama": nama,
        "status": status,
        "bukan_daun": feat["is_non_leaf"],
        "low_confidence": (not feat["is_non_leaf"]) and (confidence < 60.0),
        "confidence": confidence,
        "severity": severity,
        "penyebab": penyebab,
        "gejala": gejala,
        "info": info,
        "preds": preds,
    }


def main():
    inject_lens_theme()
    model = load_ai_model()
    render_topbar()

    st.markdown(
        """
        <div class="lens-hero">
          <h1>Kenali kesehatan daun cabai dengan satu jepretan</h1>
          <p>
            Arahkan kamera atau unggah foto daun cabai dari kebun Anda. ChilliLens mendeteksi
            daun sehat, keriting, atau menguning lengkap dengan penyebab dan panduan perawatannya.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([0.96, 1.04], gap="large")

    with col_left:
        sumber = st.radio(
            "Sumber foto daun",
            ["Pilih dari Galeri", "Gunakan Kamera"],
            horizontal=True,
            label_visibility="collapsed",
        )

        uploaded_file = None
        if sumber == "Pilih dari Galeri":
            uploaded_file = st.file_uploader("Pilih foto daun cabai (JPG atau PNG)", type=["jpg", "jpeg", "png"])
        else:
            uploaded_file = st.camera_input("Arahkan kamera ke 1–3 helai daun cabai")

        img_rgb = None
        if uploaded_file is not None:
            raw_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
            img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            if img_bgr is not None:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                st.image(img_rgb, use_container_width=True)

        if st.button("Periksa Daun Sekarang", type="primary", use_container_width=True, disabled=(img_rgb is None)):
            with st.spinner("Memindai daun cabai..."):
                st.session_state["last_scan"] = run_lens_prediction(img_rgb, model)

        st.caption("Tips foto akurat: dekatkan kamera ke 1–3 helai daun cabai di bawah cahaya terang alami.")

    with col_right:
        res = st.session_state.get("last_scan")
        if not res:
            st.markdown(
                """
                <h2 style="margin-bottom:6px;">Tiga langkah mudah di kebun</h2>
                <p style="color:rgba(255,255,255,0.88);margin-bottom:14px;">Sederhana, akurat, dan langsung memberi panduan perawatan.</p>
                <div class="lens-card-dark"><b>1. Ambil atau pilih foto daun cabai</b><br/>Gunakan kamera langsung atau unggah foto dari galeri HP/laptop.</div>
                <div class="lens-card-dark"><b>2. Tekan Periksa Daun Sekarang</b><br/>AI memfokuskan area daun dengan 4 sudut pandang agar hasil lebih akurat.</div>
                <div class="lens-card-dark"><b>3. Lihat penyebab & cara merawat</b><br/>Dapatkan informasi penyakit, tingkat keparahan, dan langkah penanganan praktis.</div>
                """,
                unsafe_allow_html=True,
            )
        else:
            pill_cls = "pill-sehat" if res["status"] == "sehat" else ("pill-ragu" if res["status"] == "bukan_daun" else "pill-penyakit")
            pill_lbl = "Tanaman Sehat" if res["status"] == "sehat" else ("Perlu Foto Ulang" if res["status"] == "bukan_daun" else "Perlu Perawatan")

            st.markdown(
                f"""
                <div class="lens-card-dark">
                  <span class="pill {pill_cls}">{pill_lbl}</span>
                  <h2 style="margin:4px 0 6px;font-size:1.6rem;">{res['nama']}</h2>
                  <p style="margin:0;font-weight:700;">
                    Tingkat Yakin: <span style="color:#86efac;font-size:1.22rem;">{res['confidence']:.1f}%</span>
                    &nbsp;•&nbsp; Keparahan: <b>{res['severity']['level']}</b>
                  </p>
                  <p style="margin:5px 0 0;font-size:0.86rem;color:rgba(255,255,255,0.88);">
                    {res['severity']['urgensi']} — {res['severity']['deskripsi']}
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if res["low_confidence"]:
                st.warning("Keyakinan model di bawah 60%. Coba potret ulang lebih dekat pada 1 helai daun di cahaya terang.")

            # Grafik Bar Persentase Sehat vs Terkena Penyakit
            sehat_pct = float(res["preds"][0]) * 100
            sakit_pct = (float(res["preds"][1]) + float(res["preds"][2])) * 100
            bar_items_html = []
            for i, cls_k in enumerate(CLASSES):
                pct = float(res["preds"][i]) * 100
                fill_cls = "bar-fill-green" if i == 0 else ("bar-fill-warn" if i == 1 else "bar-fill-red")
                bar_items_html.append(
                    f'<div class="bar-row">'
                    f'  <div class="bar-meta"><span>{INFO_PENYAKIT[cls_k]["nama"]}</span><b>{pct:.1f}%</b></div>'
                    f'  <div class="bar-track"><div class="{fill_cls}" style="width:{max(2.0, pct):.1f}%;"></div></div>'
                    f'</div>'
                )

            st.markdown(
                f"""
                <div class="chart-card">
                  <div class="chart-title">
                    <span>Persentase Kondisi Daun</span>
                    <span><span style="color:#86efac;">Sehat {sehat_pct:.1f}%</span> • <span style="color:#fca5a5;">Penyakit {sakit_pct:.1f}%</span></span>
                  </div>
                  <div class="stacked-track">
                    <div class="stacked-sehat" style="width:{sehat_pct:.1f}%;"></div>
                    <div class="stacked-sakit" style="width:{sakit_pct:.1f}%;"></div>
                  </div>
                  {''.join(bar_items_html)}
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="cause-box"><b>Penyebab Penyakit</b><br/>{res['penyebab']}</div>
                <div class="symptom-box"><b>Ciri yang Terlihat pada Daun</b><br/>{res['gejala']}</div>
                """,
                unsafe_allow_html=True,
            )

            t1, t2, t3, t4 = st.tabs(["Langkah Utama", "Cara Organik", "Pengendalian Kimia", "Pencegahan"])
            for tab, key in ((t1, "penanganan"), (t2, "organik"), (t3, "kimiawi"), (t4, "pencegahan")):
                with tab:
                    items = res["info"].get(key, [])
                    if not items:
                        st.write("Tidak ada rekomendasi khusus untuk kategori ini.")
                    else:
                        for idx, step in enumerate(items, 1):
                            st.markdown(f"**{idx}.** {step}")

            if res["info"].get("estimasi_pulih", "-") != "-":
                st.caption(f"Estimasi pemantauan/pemulihan: {res['info']['estimasi_pulih']}")


if __name__ == "__main__":
    main()
