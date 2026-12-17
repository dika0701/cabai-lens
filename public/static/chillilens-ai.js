// ChilliLens AI — Mesin Pengolahan Citra Digital (RGB -> Grayscale -> Thresholding -> Cropping + HSV)
// dan Inferensi CNN MobileNetV2 (ONNX Runtime Web) yang berjalan 100% di browser untuk hosting Vercel.

window.ChilliLensAI = (() => {
  const CLASSES = [
    "Chilli___healthy",
    "Chilli__Leaf_Curl_Virus",
    "Chilli __Yellowish",
  ];

  const INFO_PENYAKIT = {
    "Chilli___healthy": {
      nama: "Daun Cabai Sehat (Healthy)",
      status: "sehat",
      penyebab:
        "Tanaman berada pada kondisi optimal karena kebutuhan nutrisi (NPK dan unsur hara mikro) terpenuhi, penyiraman serta pencahayaan matahari seimbang, dan bebas dari serangan hama vektor.",
      gejala:
        "Daun berwarna hijau segar merata, permukaan rata, tidak melengkung, keriting, atau menguning.",
      penanganan: [
        "Pertahankan penyiraman rutin pagi atau sore hari (hindari genangan air).",
        "Berikan pemupukan NPK berimbang secara berkala sesuai umur tanaman.",
        "Lakukan pengecekan rutin di bawah permukaan daun untuk mencegah serangan hama sejak dini.",
      ],
    },
    "Chilli__Leaf_Curl_Virus": {
      nama: "Penyakit Daun Keriting (Leaf Curl Virus)",
      status: "penyakit",
      penyebab:
        "Disebabkan oleh infeksi Chilli Leaf Curl Virus (ChiLCV / Begomovirus) yang ditularkan oleh serangga vektor seperti kutu kebul (Bemisia tabaci), thrips, dan tungau. Risiko penularan meningkat saat cuaca panas/kemarau dan area kebun banyak gulma.",
      gejala:
        "Daun melengkung atau keriting ke atas/bawah, tekstur menebal, tulang daun mengerut, dan tunas tumbuh kerdil.",
      penanganan: [
        "Pangkas dan musnahkan daun atau tanaman yang terinfeksi parah agar virus tidak menular ke tanaman sehat.",
        "Kendalikan serangga vektor (kutu kebul & thrips) menggunakan perangkap kuning (yellow trap) atau insektisida nabati seperti minyak nimba (neem oil).",
        "Bersihkan gulma di sekitar lahan cabai karena gulma sering menjadi inang hama vektor.",
        "Tingkatkan daya tahan tanaman dengan pemupukan berimbang dan unsur hara mikro.",
      ],
    },
    "Chilli __Yellowish": {
      nama: "Penyakit Daun Menguning (Yellowish / Virus Kuning)",
      status: "penyakit",
      penyebab:
        "Umumnya disebabkan oleh infeksi Virus Kuning / Gemini Virus (Pepper Yellow Leaf Curl Virus) yang disebarkan oleh kutu kebul (Bemisia tabaci), atau akibat kekurangan unsur hara penting (terutama Nitrogen & Magnesium) serta drainase tanah yang tergenang.",
      gejala:
        "Daun berubah warna menjadi kuning pucat atau belang kuning-hijau (klorosis), disertai pertumbuhan tanaman yang melambat.",
      penanganan: [
        "Jika disebabkan kekurangan hara, berikan pupuk kaya Nitrogen (N) dan Magnesium (Mg) sesuai dosis anjuran.",
        "Kendalikan vektor kutu kebul (Bemisia tabaci) untuk memutus penyebaran virus kuning (Begomovirus).",
        "Isolasi atau cabut tanaman yang sudah menguning parah agar tidak menjadi sumber penularan.",
        "Perbaiki drainase tanah agar akar tidak stres atau membusuk.",
      ],
    },
  };

  let sessionPromise = null;

  async function initModel(onStatus) {
    if (!sessionPromise) {
      if (onStatus) onStatus("Memuat model AI...");
      ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
      ort.env.wasm.numThreads = 1;
      sessionPromise = ort.InferenceSession.create("/model_daun_cabai.onnx", {
        executionProviders: ["wasm"],
      });
    }
    const sess = await sessionPromise;
    if (onStatus) onStatus("Siap memindai daun");
    return sess;
  }

  function rgbToOpenCvHsv(r, g, b) {
    const rn = r / 255, gn = g / 255, bn = b / 255;
    const max = Math.max(rn, gn, bn);
    const min = Math.min(rn, gn, bn);
    const d = max - min;
    let h = 0;
    if (d !== 0) {
      if (max === rn) h = 60 * (((gn - bn) / d) % 6);
      else if (max === gn) h = 60 * ((bn - rn) / d + 2);
      else h = 60 * ((rn - gn) / d + 4);
      if (h < 0) h += 360;
    }
    const s = max === 0 ? 0 : d / max;
    return [h / 2, s * 255, max * 255]; // Skala OpenCV: H 0-179, S 0-255, V 0-255
  }

  function loadImageFromBlob(blob) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        URL.revokeObjectURL(url);
        resolve(img);
      };
      img.onerror = (err) => {
        URL.revokeObjectURL(url);
        reject(new Error("Gambar gagal dibaca."));
      };
      img.src = url;
    });
  }

  function makeCanvas(w, h) {
    const c = document.createElement("canvas");
    c.width = w;
    c.height = h;
    return c;
  }

  async function scanBlob(blob) {
    const sess = await initModel();
    const img = await loadImageFromBlob(blob);
    const origW = img.naturalWidth || img.width;
    const origH = img.naturalHeight || img.height;

    // 1. Siapkan canvas kerja 320x320 untuk visualisasi 4 tahap & analisis HSV cepat
    const visSize = 320;
    const cRgb = makeCanvas(visSize, visSize);
    const ctxRgb = cRgb.getContext("2d", { willReadFrequently: true });
    ctxRgb.drawImage(img, 0, 0, visSize, visSize);
    const rgbData = ctxRgb.getImageData(0, 0, visSize, visSize);
    const src = rgbData.data;

    // 2. Grayscale (0-255) & 3. Thresholding (0-127 Hitam | 128-255 Putih) + HSV stats
    const cGray = makeCanvas(visSize, visSize);
    const ctxGray = cGray.getContext("2d");
    const grayImg = ctxGray.createImageData(visSize, visSize);

    const cThresh = makeCanvas(visSize, visSize);
    const ctxThresh = cThresh.getContext("2d");
    const threshImg = ctxThresh.createImageData(visSize, visSize);

    let minG = 255, maxG = 0, hitam = 0, putih = 0, sumThresh = 0;
    let greenPx = 0, yellowPx = 0, whiteBgPx = 0;
    const totalPx = visSize * visSize;

    for (let i = 0; i < src.length; i += 4) {
      const r = src[i], g = src[i + 1], b = src[i + 2];
      const gray = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
      if (gray < minG) minG = gray;
      if (gray > maxG) maxG = gray;

      const t = gray <= 127 ? 0 : 255;
      if (t === 0) hitam++;
      else putih++;
      sumThresh += t;

      grayImg.data[i] = grayImg.data[i + 1] = grayImg.data[i + 2] = gray;
      grayImg.data[i + 3] = 255;
      threshImg.data[i] = threshImg.data[i + 1] = threshImg.data[i + 2] = t;
      threshImg.data[i + 3] = 255;

      const [h, s, v] = rgbToOpenCvHsv(r, g, b);
      if (s < 28 && v > 205) whiteBgPx++;
      if (h >= 34 && h <= 88 && s >= 40 && v >= 40) greenPx++;
      else if (h >= 18 && h < 34 && s >= 55 && v >= 65) yellowPx++;
    }

    ctxGray.putImageData(grayImg, 0, 0);
    ctxThresh.putImageData(threshImg, 0, 0);

    // 4. Cropping area daun berdasarkan bounding box mask thresholding
    const invertForCrop = sumThresh / totalPx > 127;
    let minX = visSize, minY = visSize, maxX = 0, maxY = 0;
    for (let y = 0; y < visSize; y++) {
      for (let x = 0; x < visSize; x++) {
        const val = threshImg.data[(y * visSize + x) * 4];
        const isFg = invertForCrop ? val === 0 : val === 255;
        if (isFg) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }

    const cCrop = makeCanvas(224, 224);
    const ctxCrop = cCrop.getContext("2d");
    const cw = maxX - minX, ch = maxY - minY;
    if (cw > 0 && ch > 0 && cw * ch > 0.15 * totalPx) {
      ctxCrop.drawImage(cRgb, minX, minY, cw, ch, 0, 0, 224, 224);
    } else {
      ctxCrop.drawImage(cRgb, 0, 0, visSize, visSize, 0, 0, 224, 224);
    }

    // 5. Input tensor model AI: samakan resolusi 128x128 -> 224x224 + TTA (asli & flip horizontal)
    const cEq = makeCanvas(128, 128);
    cEq.getContext("2d").drawImage(img, 0, 0, 128, 128);
    const cMod = makeCanvas(224, 224);
    const ctxMod = cMod.getContext("2d", { willReadFrequently: true });
    ctxMod.drawImage(cEq, 0, 0, 128, 128, 0, 0, 224, 224);
    const modPx = ctxMod.getImageData(0, 0, 224, 224).data;

    const size3 = 224 * 224 * 3;
    const tensorData = new Float32Array(2 * size3);
    for (let y = 0; y < 224; y++) {
      for (let x = 0; x < 224; x++) {
        const srcIdx = (y * 224 + x) * 4;
        const dstIdx1 = (y * 224 + x) * 3;
        const dstIdx2 = size3 + (y * 224 + (223 - x)) * 3; // Horizontal flip TTA
        const r = modPx[srcIdx] / 255.0;
        const g = modPx[srcIdx + 1] / 255.0;
        const b = modPx[srcIdx + 2] / 255.0;
        tensorData[dstIdx1] = r;
        tensorData[dstIdx1 + 1] = g;
        tensorData[dstIdx1 + 2] = b;
        tensorData[dstIdx2] = r;
        tensorData[dstIdx2 + 1] = g;
        tensorData[dstIdx2 + 2] = b;
      }
    }

    const inputTensor = new ort.Tensor("float32", tensorData, [2, 224, 224, 3]);
    const results = await sess.run({ [sess.inputNames[0]]: inputTensor });
    const out = results[sess.outputNames[0]].data;

    // Rata-rata TTA (2 gambar)
    let probs = [
      (out[0] + out[3]) / 2,
      (out[1] + out[4]) / 2,
      (out[2] + out[5]) / 2,
    ];

    // 6. Fusi Hybrid CNN + OpenCV HSV & Deteksi Latar Putih Studio
    const yellowRatio = yellowPx / Math.max(greenPx + yellowPx, 1);
    const whiteBgRatio = whiteBgPx / totalPx;

    if (yellowRatio >= 0.24) {
      const boost = Math.min((yellowRatio - 0.2) * 2.2, 0.55);
      probs[0] *= Math.max(1.0 - boost * 1.4, 0.15);
      probs[2] += boost;
      const sum = probs[0] + probs[1] + probs[2];
      probs = probs.map((p) => p / sum);
    } else if (whiteBgRatio >= 0.35 && yellowRatio <= 0.05 && greenPx > 2500) {
      const prior = [0.88, 0.09, 0.03];
      probs = probs.map((p, i) => prior[i] * 0.85 + p * 0.15);
      const sum = probs[0] + probs[1] + probs[2];
      probs = probs.map((p) => p / sum);
    }

    let topIdx = 0;
    if (probs[1] > probs[topIdx]) topIdx = 1;
    if (probs[2] > probs[topIdx]) topIdx = 2;

    const clsKey = CLASSES[topIdx];
    const info = INFO_PENYAKIT[clsKey];
    const confidence = Math.round(probs[topIdx] * 10000) / 100;

    const semuaSkor = CLASSES.map((k, i) => ({
      kelas: INFO_PENYAKIT[k].nama,
      persen: Math.round(probs[i] * 10000) / 100,
    })).sort((a, b) => b.persen - a.persen);

    // Skalakan hitungan piksel ke ukuran gambar asli untuk statistik
    const scaleFactor = (origW * origH) / totalPx;

    return {
      kelas: clsKey,
      nama: info.nama,
      status: info.status,
      confidence,
      penyebab: info.penyebab,
      gejala: info.gejala,
      penanganan: info.penanganan,
      semua_skor: semuaSkor,
      statistik: {
        ukuran_asli: `${origW} x ${origH} px`,
        grayscale_range: `${minG} - ${maxG}`,
        piksel_hitam: Math.round(hitam * scaleFactor),
        piksel_putih: Math.round(putih * scaleFactor),
        rasio_kuning_hsv: Math.round(yellowRatio * 1000) / 10,
        normalisasi: "224 x 224 px (0.0 - 1.0)",
      },
      tahapan: {
        rgb: cRgb.toDataURL("image/png"),
        grayscale: cGray.toDataURL("image/png"),
        threshold: cThresh.toDataURL("image/png"),
        cropped: cCrop.toDataURL("image/png"),
      },
    };
  }

  return { initModel, scanBlob };
})();
