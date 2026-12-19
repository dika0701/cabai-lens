"""Basis pengetahuan agronomi penyakit & hama cabai (Bahasa Indonesia).

Mencakup 3 kelas utama yang dideteksi model AI ChilliLens serta 5 kelas tambahan
dari dataset Kaggle Chilli Plant Diseases untuk halaman Ensiklopedia petani.
"""

INFO_PENYAKIT = {
    "Chilli___healthy": {
        "kode": "Chilli___healthy",
        "nama": "Daun Cabai Sehat (Healthy)",
        "nama_singkat": "Sehat",
        "nama_latin": "Capsicum annuum (Kondisi Optimal)",
        "status": "sehat",
        "dideteksi_ai": True,
        "ringkasan": "Tanaman tumbuh sehat dengan warna hijau merata, permukaan daun rata, dan bebas gejala serangan virus atau kekurangan hara.",
        "penyebab": (
            "Tanaman berada pada kondisi optimal karena kebutuhan nutrisi (NPK dan unsur hara mikro) "
            "terpenuhi, penyiraman serta pencahayaan matahari seimbang, dan bebas dari serangan hama vektor."
        ),
        "vektor": "Tidak ada vektor penyakit terdeteksi.",
        "gejala": "Daun berwarna hijau segar merata, permukaan rata, tepi daun tidak melengkung, tidak keriting, dan tidak muncul bercak menguning.",
        "penanganan": [
            "Pertahankan penyiraman rutin pagi atau sore hari (hindari genangan air di sekitar akar).",
            "Berikan pemupukan NPK berimbang secara berkala sesuai fase pertumbuhan (vegetatif/generatif).",
            "Lakukan pengecekan rutin di balik daun setiap 3–5 hari untuk deteksi dini kutu kebul atau thrips.",
            "Jaga kebersihan gulma di sekitar bedengan agar kelembapan lahan tetap terkendali.",
        ],
        "organik": [
            "Semprot pencegahan dengan larutan eco-enzyme atau air rebusan daun nimba 1x per minggu.",
            "Tambahkan pupuk organik cair (POC) atau kompos matang untuk menjaga kesehatan tanah.",
        ],
        "kimiawi": [
            "Tidak diperlukan fungisida atau insektisida kimia pada tanaman sehat.",
            "Cukup gunakan pupuk daun mikro seperlunya saat masa pembungaan.",
        ],
        "pencegahan": [
            "Gunakan bibit cabai unggul yang tahan virus dan memiliki jarak tanam ideal (50–60 cm).",
            "Pasang mulsa plastik perak-hitam untuk membantu menekan populasi hama pengisap.",
        ],
        "estimasi_pulih": "Tidak perlu pemulihan — pertahankan perawatan rutin.",
    },
    "Chilli__Leaf_Curl_Virus": {
        "kode": "Chilli__Leaf_Curl_Virus",
        "nama": "Penyakit Daun Keriting (Leaf Curl Virus)",
        "nama_singkat": "Keriting",
        "nama_latin": "Chilli Leaf Curl Virus (ChiLCV / Begomovirus)",
        "status": "penyakit",
        "dideteksi_ai": True,
        "ringkasan": "Infeksi virus yang membuat helai daun mengerut, melengkung ke atas/bawah, dan menghambat pembentukan tunas maupun buah cabai.",
        "penyebab": (
            "Disebabkan oleh infeksi Chilli Leaf Curl Virus (ChiLCV / Begomovirus) yang ditularkan oleh "
            "serangga vektor seperti kutu kebul (Bemisia tabaci), thrips, dan tungau. Risiko penularan "
            "meningkat saat cuaca panas/kemarau dan area kebun banyak gulma."
        ),
        "vektor": "Kutu kebul (Bemisia tabaci), Thrips parvispinus, dan tungau kuning.",
        "gejala": "Daun melengkung atau keriting ke atas/bawah, tekstur menebal dan kaku, tulang daun mengerut, ruas batang memendek, serta tunas tumbuh kerdil.",
        "penanganan": [
            "Pangkas dan musnahkan daun atau tanaman yang terinfeksi parah (dibakar/dikubur jauh dari lahan) agar virus tidak menular ke tanaman sehat.",
            "Kendalikan serangga vektor (kutu kebul & thrips) menggunakan perangkap kuning (yellow sticky trap) sebanyak 20–30 buah per 1.000 m².",
            "Bersihkan gulma di sekitar lahan cabai karena gulma sering menjadi inang hama vektor.",
            "Tingkatkan daya tahan tanaman dengan pemupukan berimbang dan unsur hara mikro (Zn, B, Ca).",
        ],
        "organik": [
            "Semprot insektisida nabati berbasis minyak nimba (neem oil 3–5 ml/L air) pada sore hari, terutama ke balik daun.",
            "Gunakan ekstrak bawang putih atau sabun kalium ramah lingkungan untuk menekan populasi kutu kebul dan thrips.",
        ],
        "kimiawi": [
            "Karena virus tidak dapat disembuhkan langsung oleh obat, bahan aktif hanya dipakai untuk menekan serangga vektor.",
            "Gunakan insektisida berbahan aktif abamektin, imidakloprid, atau tiametoksam secara bergantian sesuai dosis label agar hama tidak kebal.",
        ],
        "pencegahan": [
            "Tutup area persemaian dengan jaring serangga (insect net) hingga bibit siap pindah tanam.",
            "Tanam tanaman pagar (seperti jagung atau bunga matahari) di sekeliling kebun sebagai penghalang migrasi kutu kebul.",
        ],
        "estimasi_pulih": "Daun yang sudah keriting parah tidak kembali normal; fokus pada perlindungan tunas baru dan pencegahan penularan (2–4 minggu pemantauan).",
    },
    "Chilli __Yellowish": {
        "kode": "Chilli __Yellowish",
        "nama": "Penyakit Daun Menguning (Yellowish / Virus Kuning)",
        "nama_singkat": "Menguning",
        "nama_latin": "Pepper Yellow Leaf Curl Virus / Klorosis Hara",
        "status": "penyakit",
        "dideteksi_ai": True,
        "ringkasan": "Perubahan warna daun menjadi kuning pucat atau belang kuning-hijau akibat infeksi virus kuning atau kekurangan unsur hara penting.",
        "penyebab": (
            "Umumnya disebabkan oleh infeksi Virus Kuning / Gemini Virus (Pepper Yellow Leaf Curl Virus) "
            "yang disebarkan oleh kutu kebul (Bemisia tabaci), atau akibat kekurangan unsur hara penting "
            "(terutama Nitrogen & Magnesium) serta drainase tanah yang tergenang."
        ),
        "vektor": "Kutu kebul (Bemisia tabaci) untuk kasus virus; atau stres akar/defisiensi N & Mg untuk kasus non-virus.",
        "gejala": "Daun berubah warna menjadi kuning pucat atau belang kuning-hijau (klorosis) dimulai dari tulang daun atau pucuk, disertai pertumbuhan tanaman melambat.",
        "penanganan": [
            "Periksa apakah tanaman kekurangan hara atau terserang virus: jika kuning merata dari daun tua, segera berikan pupuk kaya Nitrogen (N) dan Magnesium (Mg).",
            "Kendalikan vektor kutu kebul (Bemisia tabaci) menggunakan perangkap kuning untuk memutus penyebaran virus kuning (Begomovirus).",
            "Isolasi atau cabut tanaman yang sudah menguning parah sejak fase vegetatif awal agar tidak menjadi sumber penularan.",
            "Perbaiki drainase tanah dan gemburkan media tanam agar akar kembali sehat menyerap nutrisi.",
        ],
        "organik": [
            "Kocor pupuk organik cair kaya nitrogen + ekstrak daun kelor untuk membantu pemulihan klorofil daun.",
            "Semprot minyak nimba dan taburkan abu sekam di sekitar perakaran untuk membantu menyeimbangkan pH tanah.",
        ],
        "kimiawi": [
            "Untuk defisiensi hara: aplikasikan pupuk daun mengandung Magnesium Sulfat (MgSO4 / garam inggris 2–3 g/L) dan unsur mikro Fe/Zn.",
            "Untuk menekan kutu kebul pembawa virus kuning: rotasi insektisida berbahan aktif diafentiuron atau pimetrozin sesuai petunjuk kemasan.",
        ],
        "pencegahan": [
            "Cek pH tanah secara berkala (ideal cabai pH 6,0–6,8) karena tanah terlalu asam menghambat penyerapan nutrisi.",
            "Gunakan varietas toleran virus kuning dan hindari menanam cabai terus-menerus tanpa rotasi tanaman.",
        ],
        "estimasi_pulih": "Defisiensi hara biasanya mulai menghijau kembali dalam 7–14 hari; kasus virus difokuskan pada pemangkasan dan pencegahan penularan.",
    },
}

ENSIKLOPEDIA_TAMBAHAN = [
    {
        "kode": "Chilli__Anthracnos",
        "nama": "Antraknosa / Patek (Anthracnose)",
        "nama_latin": "Colletotrichum capsici / C. acutatum",
        "status": "jamur",
        "dideteksi_ai": False,
        "ringkasan": "Penyakit jamur paling merugikan saat musim hujan yang menyebabkan bercak melingkar cekung pada buah dan daun cabai.",
        "penyebab": "Infeksi jamur Colletotrichum spp. yang berkembang sangat cepat pada kelembapan tinggi (>80%) dan suhu hangat 25–30°C.",
        "vektor": "Percikan air hujan, angin, dan alat panen yang terkontaminasi spora.",
        "gejala": "Bercak cokelat kehitaman melingkar konsentris pada buah/daun, bagian tengah tampak cekung dan kadang berlendir jingga saat lembap.",
        "penanganan": [
            "Petik dan musnahkan segera buah/daun yang terinfeksi agar spora tidak menyempurnakan penyebaran.",
            "Perbaiki sirkulasi udara kebun dengan memangkas tunas air dan menjaga jarak tanam.",
            "Lakukan penyemprotan fungisida preventif setelah hujan lebat.",
        ],
        "organik": ["Aplikasi agens hayati Trichoderma sp. di tanah dan ekstrak lengkuas/serai sebagai antifungi nabati."],
        "kimiawi": ["Rotasi fungisida berbahan aktif azoksistrobin, mankozeb, atau propineb sesuai dosis label."],
        "pencegahan": ["Gunakan benih sehat hasil perlakuan air hangat (50°C selama 25 menit) sebelum semai."],
        "estimasi_pulih": "14–21 hari untuk menghentikan laju penularan pada buah baru.",
    },
    {
        "kode": "Chilli__Leaf_Spot",
        "nama": "Bercak Daun Serkospora (Leaf Spot)",
        "nama_latin": "Cercospora capsici",
        "status": "jamur",
        "dideteksi_ai": False,
        "ringkasan": "Penyakit jamur yang menimbulkan bercak bulat menyerupai 'mata katak' berwarna abu-abu di tengah dan tepi cokelat tua.",
        "penyebab": "Jamur Cercospora capsici yang aktif pada kondisi udara lembap dan daun yang basah dalam waktu lama.",
        "vektor": "Angin, percikan air siraman, dan sisa tanaman musim sebelumnya.",
        "gejala": "Muncul bercak bulat kecil berwarna cokelat dengan pusat putih keabuan (frog-eye spot). Daun parah akan menguning lalu rontok.",
        "penanganan": [
            "Buang daun bagian bawah yang penuh bercak dan jangan dibiarkan menumpuk di sekitar tanaman.",
            "Hindari menyiram daun secara langsung pada sore/malam hari; siram langsung ke area perakaran.",
        ],
        "organik": ["Semprot fungisida nabati ekstrak kunyit atau bawang putih secara rutin saat musim hujan."],
        "kimiawi": ["Gunakan fungisida berbahan aktif klorotalonil, tembaga hidroksida, atau difenokonazol."],
        "pencegahan": ["Terapkan rotasi tanaman dengan famili non-Solanaceae (misalnya jagung atau kacang-kacangan)."],
        "estimasi_pulih": "10–14 hari dengan pemangkasan daun sakit dan pengendalian kelembapan.",
    },
    {
        "kode": "Chilli __Whitefly",
        "nama": "Serangan Kutu Kebul (Whitefly)",
        "nama_latin": "Bemisia tabaci",
        "status": "hama",
        "dideteksi_ai": False,
        "ringkasan": "Hama pengisap cairan daun berukuran kecil berwarna putih yang menjadi vektor utama penyebaran Virus Kuning dan Leaf Curl Virus.",
        "penyebab": "Ledakan populasi serangga Bemisia tabaci saat cuaca panas kering dan minim musuh alami di lahan.",
        "vektor": "Menyebar sendiri dengan terbang antar tanaman serta menumpang bibit terinfeksi.",
        "gejala": "Serangga putih kecil berterbangan saat daun digoyang, permukaan bawah daun lengket oleh embun madu, dan muncul lapisan jamur jelaga hitam.",
        "penanganan": [
            "Pasang perangkap lekat kuning (yellow sticky trap) di seluruh sudut lahan.",
            "Semprot air bertekanan lembut ke balik daun di pagi hari untuk merontokkan nimfa.",
            "Segera kendalikan populasi sebelum menularkan virus ke seluruh kebun.",
        ],
        "organik": ["Gunakan cendawan entomopatogen Beauveria bassiana atau larutan minyak nimba sore hari."],
        "kimiawi": ["Aplikasikan insektisida berbahan aktif buprofezin atau piriproksifen yang efektif memutus siklus telur/nimfa."],
        "pencegahan": ["Bersihkan gulma berdaun lebar di pematang sawah dan pasang insect net di rumah bibit."],
        "estimasi_pulih": "7–10 hari untuk menurunkan populasi hama secara signifikan.",
    },
    {
        "kode": "Chilli__Damping_Off",
        "nama": "Rebah Semai (Damping Off)",
        "nama_latin": "Pythium spp. / Rhizoctonia solani",
        "status": "jamur",
        "dideteksi_ai": False,
        "ringkasan": "Penyakit mematikan pada fase bibit yang menyebabkan pangkal batang membusuk, mengecil, lalu bibit rebah mendadak.",
        "penyebab": "Jamur tanah (Pythium, Rhizoctonia, Phytophthora) akibat media semai terlalu basah, padat, dan kurang sinar matahari.",
        "vektor": "Air siraman berlebih dan media tanam yang belum disterilkan.",
        "gejala": "Pangkal batang bibit tampak basah kehitaman dan menyempit seperti tercekik, lalu daun layu mendadak meski tanah lembap.",
        "penanganan": [
            "Segera cabut dan buang bibit yang rebah beserta sedikit media di sekitarnya.",
            "Kurangi frekuensi penyiraman dan pindahkan tray semai ke tempat bersirkulasi udara baik.",
        ],
        "organik": ["Campurkan Trichoderma harzianum pada media semai sebagai pelindung biologis perakaran."],
        "kimiawi": ["Siram media semai sehat menggunakan fungisida berbahan aktif propamokarb hidroklorida atau metalaksil dosis rendah."],
        "pencegahan": ["Sterilkan tanah semai (dikukus/dijemur) dan gunakan campuran tanah, kompos matang, dan arang sekam (1:1:1)."],
        "estimasi_pulih": "Bibit yang sudah rebah tidak dapat diselamatkan; fokus pada penyelamatan bibit lain di tray semai.",
    },
    {
        "kode": "Chilli__Veinal_Mottle_Virus",
        "nama": "Virus Belang Urat Daun (ChiVMV)",
        "nama_latin": "Chilli Veinal Mottle Virus (Potyvirus)",
        "status": "penyakit",
        "dideteksi_ai": False,
        "ringkasan": "Infeksi virus yang menyebabkan pola belang hijau tua di sepanjang urat daun dengan area pucat di sekitarnya.",
        "penyebab": "Infeksi ChiVMV yang ditularkan secara non-persisten oleh kutu daun (Aphids / Myzus persicae).",
        "vektor": "Kutu daun (Aphids) dan kontak mekanis saat pemangkasan.",
        "gejala": "Tulang daun tampak hijau gelap menonjol (vein banding), helai daun sempit/melintir ringan, dan buah berukuran lebih kecil.",
        "penanganan": [
            "Cabut tanaman muda yang menunjukkan gejala berat agar tidak menjadi sumber penularan bagi kutu daun.",
            "Cuci tangan atau gunting pangkas dengan alkohol/sabun saat berpindah dari tanaman sakit ke sehat.",
        ],
        "organik": ["Kendalikan kutu daun dengan semprotan sabun kalium lembut atau minyak nimba secara teratur."],
        "kimiawi": ["Gunakan insektisida selektif untuk menekan populasi kutu daun (mis. asetamiprid) secara bijak."],
        "pencegahan": ["Gunakan mulsa perak untuk memantulkan cahaya matahari sehingga mengusir kutu daun."],
        "estimasi_pulih": "Tanaman terinfeksi virus tidak sembuh total; perlindungan tunas dan kontrol vektor menjadi prioritas.",
    },
]


def get_all_encyclopedia():
    """Mengembalikan seluruh 8 entri penyakit/hama cabai untuk halaman Ensiklopedia."""
    core = list(INFO_PENYAKIT.values())
    return core + ENSIKLOPEDIA_TAMBAHAN
