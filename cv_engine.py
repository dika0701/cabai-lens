"""Mesin Computer Vision (OpenCV) & Explainable AI (Grad-CAM) untuk ChilliLens AI."""

import base64
import cv2
import numpy as np
import tensorflow as tf


def smart_leaf_crop(img_rgb):
    """Memotong area fokus daun berdasarkan mask vegetasi hijau+kuning HSV dengan padding 10%."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    veg = ((h >= 18) & (h <= 90) & (s >= 38) & (v >= 35)).astype(np.uint8) * 255
    veg = cv2.morphologyEx(veg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(veg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = img_rgb.shape[:2]
    if not cnts:
        return img_rgb
    x, y, cw, ch = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if cw * ch < 0.12 * H * W:
        return img_rgb
    pad_x, pad_y = int(cw * 0.1), int(ch * 0.1)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(W, x + cw + pad_x), min(H, y + ch + pad_y)
    return img_rgb[y1:y2, x1:x2]


def to_base64_png(img, is_rgb=True):
    """Mengubah array gambar NumPy/OpenCV menjadi string data URI base64 PNG."""
    if is_rgb and img.ndim == 3:
        img_to_encode = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_to_encode = img
    ok, buffer = cv2.imencode(".png", img_to_encode)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buffer).decode("utf-8")


def to_base64_jpeg_thumb(img_rgb, size=120, quality=72):
    """Membuat thumbnail JPEG base64 kecil untuk disimpan di SQLite."""
    thumb = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR)
    ok, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")


def proses_citra_digital(img_rgb, threshold_val=127, target_size=(224, 224)):
    """Tahap Pengolahan Citra Digital sesuai arahan dosen:
    RGB -> Grayscale (0-255) -> Thresholding (0..T Hitam | T+1..255 Putih) -> Cropping -> Normalisasi.
    """
    t = int(np.clip(threshold_val, 0, 255))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
    otsu_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    mask_for_crop = cv2.bitwise_not(thresh) if np.mean(thresh) > 127 else thresh
    contours, _ = cv2.findContours(mask_for_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = img_rgb.shape[:2]
    crop_box = [0, 0, w, h]
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(largest)
        if (cw * ch) > 0.15 * (w * h):
            cropped = img_rgb[y : y + ch, x : x + cw]
            crop_box = [int(x), int(y), int(cw), int(ch)]
        else:
            cropped = img_rgb
    else:
        cropped = img_rgb

    resized = cv2.resize(cropped, target_size)
    normalized = resized.astype("float32") / 255.0
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten().astype(int).tolist()

    return {
        "gray": gray,
        "thresh": thresh,
        "threshold_used": t,
        "otsu_threshold": int(round(otsu_val)),
        "cropped": cropped,
        "resized": resized,
        "normalized": normalized,
        "crop_box": crop_box,
        "histogram": hist,
        "mean_brightness": round(float(np.mean(gray)), 1),
        "contrast_std": round(float(np.std(gray)), 1),
    }


def apply_interactive_threshold(img_rgb, threshold_val=127):
    """Menghitung ulang citra thresholding biner secara cepat untuk slider interaktif."""
    t = int(np.clip(threshold_val, 0, 255))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY)
    otsu_val, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    hitam = int(np.sum(thresh == 0))
    putih = int(np.sum(thresh == 255))
    total = max(hitam + putih, 1)
    return {
        "threshold": t,
        "otsu_threshold": int(round(otsu_val)),
        "piksel_hitam": hitam,
        "piksel_putih": putih,
        "persen_hitam": round(hitam / total * 100, 1),
        "persen_putih": round(putih / total * 100, 1),
        "image": to_base64_png(cv2.resize(thresh, (320, 320)), is_rgb=False),
    }


def analyze_hsv_and_texture(img_rgb, gray):
    """Ekstraksi fitur warna HSV, kepadatan tepi (Canny), ketajaman (Laplacian), & peta klorosis."""
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    green_mask = (h_ch >= 34) & (h_ch <= 88) & (s_ch >= 40) & (v_ch >= 40)
    yellow_mask = (h_ch >= 18) & (h_ch < 34) & (s_ch >= 55) & (v_ch >= 65)
    brown_mask = (h_ch >= 5) & (h_ch < 18) & (s_ch >= 60) & (v_ch >= 30) & (v_ch < 190)

    g_px = int(np.sum(green_mask))
    y_px = int(np.sum(yellow_mask))
    b_px = int(np.sum(brown_mask))
    leaf_px = g_px + y_px
    total_px = img_rgb.shape[0] * img_rgb.shape[1]

    yellow_ratio = y_px / max(leaf_px, 1)
    brown_ratio = b_px / max(leaf_px + b_px, 1)
    vegetation_ratio = (g_px + y_px) / max(total_px, 1)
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

    gray_std = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(gray_std, 70, 160)
    edge_density = float(np.mean(edges > 0) * 100.0)
    laplacian_var = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())

    vis = cv2.resize(img_rgb, (320, 320), interpolation=cv2.INTER_AREA)
    vis_hsv = cv2.cvtColor(vis, cv2.COLOR_RGB2HSV)
    vh, vs, vv = vis_hsv[:, :, 0], vis_hsv[:, :, 1], vis_hsv[:, :, 2]
    v_green = (vh >= 34) & (vh <= 88) & (vs >= 40) & (vv >= 40)
    v_yellow = (vh >= 18) & (vh < 34) & (vs >= 55) & (vv >= 65)
    v_brown = (vh >= 5) & (vh < 18) & (vs >= 60) & (vv >= 30) & (vv < 190)

    overlay = vis.copy().astype(np.float32)
    bg_mask = ~(v_green | v_yellow | v_brown)
    overlay[bg_mask] = overlay[bg_mask] * 0.42
    overlay[v_green] = overlay[v_green] * 0.65 + np.array([34, 197, 94], dtype=np.float32) * 0.35
    overlay[v_yellow] = overlay[v_yellow] * 0.35 + np.array([255, 168, 0], dtype=np.float32) * 0.65
    overlay[v_brown] = overlay[v_brown] * 0.45 + np.array([225, 65, 55], dtype=np.float32) * 0.55
    chlorosis_map = np.clip(overlay, 0, 255).astype(np.uint8)

    is_non_leaf = (vegetation_ratio < 0.08) and ((g_px + y_px) < 1200)

    return {
        "yellow_ratio": yellow_ratio,
        "brown_ratio": brown_ratio,
        "vegetation_ratio": vegetation_ratio,
        "white_bg_ratio": white_bg_ratio,
        "green_solidity": green_solidity,
        "green_px": g_px,
        "yellow_px": y_px,
        "brown_px": b_px,
        "edge_density": round(edge_density, 2),
        "laplacian_var": round(laplacian_var, 1),
        "is_non_leaf": is_non_leaf,
        "chlorosis_map": chlorosis_map,
    }


def estimate_severity(cls_key, yellow_ratio, confidence, edge_density):
    """Estimasi tingkat keparahan gejala daun."""
    if cls_key == "Chilli___healthy":
        return {
            "level": "Sehat",
            "kode": "sehat",
            "skor": round(max(0.0, min(15.0, yellow_ratio * 100)), 1),
            "urgensi": "Rutin (pemantauan mingguan)",
            "deskripsi": "Kondisi daun optimal tanpa indikasi keparahan penyakit yang berarti.",
        }

    if cls_key == "Chilli __Yellowish":
        skor = round(min(100.0, max(12.0, yellow_ratio * 165.0)), 1)
    else:
        curl_score = (edge_density * 2.6) + (yellow_ratio * 80.0) + (confidence * 0.25)
        skor = round(min(100.0, max(18.0, curl_score)), 1)

    if skor < 38:
        level, kode, urgensi = "Ringan", "ringan", "Pantau & cegah dalam 3–5 hari"
        desc = "Gejala masih tahap awal. Penanganan cepat memiliki peluang tinggi menekan penyebaran."
    elif skor < 68:
        level, kode, urgensi = "Sedang", "sedang", "Tindakan dalam 1–2 hari"
        desc = "Gejala sudah terlihat jelas pada sebagian besar area daun. Segera kendalikan vektor/nutrisi."
    else:
        level, kode, urgensi = "Berat", "berat", "Tindakan segera hari ini"
        desc = "Tingkat kerusakan tinggi dan berisiko menular ke tanaman cabai di sekitarnya."

    return {
        "level": level,
        "kode": kode,
        "skor": skor,
        "urgensi": urgensi,
        "deskripsi": desc,
    }


class GradCAMGenerator:
    """Menghasilkan heatmap Grad-CAM asli dari MobileNetV2 di dalam model Keras ChilliLens."""

    def __init__(self, keras_model):
        self.model = keras_model
        self.rescaling = None
        self.base_model = None
        self.gap = None
        self.dense = None

        for layer in keras_model.layers:
            cls_name = type(layer).__name__
            if cls_name == "Rescaling":
                self.rescaling = layer
            elif hasattr(layer, "layers") and "mobilenet" in layer.name.lower():
                self.base_model = layer
            elif cls_name == "GlobalAveragePooling2D":
                self.gap = layer
            elif cls_name == "Dense":
                self.dense = layer

        self.ready = all(x is not None for x in (self.base_model, self.gap, self.dense))

    def generate_overlay(self, img_rgb_orig, img_for_model, class_idx, out_size=(320, 320)):
        vis_rgb = cv2.resize(img_rgb_orig, out_size, interpolation=cv2.INTER_AREA)
        if not self.ready:
            return vis_rgb, np.zeros(out_size, dtype=np.float32)

        try:
            x = tf.convert_to_tensor(np.expand_dims(img_for_model, axis=0), dtype=tf.float32)
            with tf.GradientTape() as tape:
                if self.rescaling is not None:
                    x = self.rescaling(x)
                conv_out = self.base_model(x, training=False)
                tape.watch(conv_out)
                pooled = self.gap(conv_out)
                preds = self.dense(pooled)
                target_score = preds[:, class_idx]

            grads = tape.gradient(target_score, conv_out)
            if grads is None:
                return vis_rgb, np.zeros(out_size, dtype=np.float32)

            weights = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
            cam = tf.nn.relu(cam).numpy()

            max_val = float(np.max(cam))
            if max_val > 1e-8:
                cam = cam / max_val
            else:
                cam = np.zeros_like(cam)

            cam_resized = cv2.resize(cam, out_size, interpolation=cv2.INTER_CUBIC)
            cam_resized = np.clip(cam_resized, 0.0, 1.0)
            heatmap_u8 = np.uint8(255 * cam_resized)
            heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_TURBO)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            alpha = (0.18 + 0.44 * cam_resized)[..., np.newaxis]
            overlay = vis_rgb.astype(np.float32) * (1.0 - alpha) + heatmap_rgb.astype(np.float32) * alpha
            return np.clip(overlay, 0, 255).astype(np.uint8), cam_resized
        except Exception as e:
            print("Grad-CAM warning:", e)
            return vis_rgb, np.zeros(out_size, dtype=np.float32)
