import base64
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import cv2
import streamlit as st
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

DASAR = Path(__file__).parent  # semua file satu folder dengan app.py

st.set_page_config(page_title="Klasifikasi Tenun Buton & Muna", page_icon="🧵", layout="wide")
JUDUL = "Sistem Klasifikasi Motif Tenun Buton dan Muna Menggunakan Fitur LBP dan GLCM Berbasis SVM"

# Konstanta harus sama dengan notebook pelatihan
IMG_SIZE = 256
SUDUT = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
LBP_MULTI = [(8, 1), (16, 2), (24, 3)]


@st.cache_resource
def muat_model():
    return joblib.load(DASAR / "model_tenun_final.pkl")


def muat_rgb(file):
    img = Image.open(file)
    img.draft("RGB", (IMG_SIZE * 2, IMG_SIZE * 2))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = ImageOps.fit(img, (IMG_SIZE, IMG_SIZE), method=Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def praproses(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return gray, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def lbp(gray, P, R):
    peta = local_binary_pattern(gray, P=P, R=R, method="uniform")
    h = np.histogram(peta.ravel(), bins=P + 2, range=(0, P + 2))[0].astype(float)
    return peta, h / (h.sum() + 1e-7)


def glcm(gray):
    q = (gray // 8).astype(np.uint8)  # 32 level
    g = graycomatrix(q, distances=[1, 2, 4], angles=SUDUT, levels=32, symmetric=True, normed=True)
    return g, np.concatenate([graycoprops(g, p).ravel() for p in PROPS])


def fitur_warna(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    f = []
    for c in range(3):
        f += [hsv[..., c].mean() / 255, hsv[..., c].std() / 255]
    h = np.histogram(hsv[..., 0], bins=12, range=(0, 180))[0].astype(float)
    s = np.histogram(hsv[..., 1], bins=8, range=(0, 256))[0].astype(float)
    return np.concatenate([f, h / (h.sum() + 1e-7), s / (s.sum() + 1e-7)])


def prediksi(rgb):
    paket = muat_model()
    g = praproses(rgb)[1]
    f = np.concatenate([lbp(g, P, R)[1] for P, R in LBP_MULTI] + [glcm(g)[1], fitur_warna(rgb)])
    x = np.nan_to_num(f[None, :])[:, paket["KOLOM_EXT"][paket["best_ext"]]]
    model = paket["model"]
    return paket["KELAS"][int(model.predict(x)[0])], float(model.decision_function(x)[0])


CSS = """<style>
[data-testid="stSidebar"] {background:linear-gradient(180deg,#2e1065,#6d28d9 55%,#a855f7);}
[data-testid="stSidebar"] h2 {color:#fff;}
[data-testid="stSidebar"] button {justify-content:flex-start; background:transparent; border:0; color:#f5f0ff; font-weight:700;}
[data-testid="stSidebar"] button > div {justify-content:flex-start;}
[data-testid="stSidebar"] button:hover {background:#ffffff26; color:#fff;}
[data-testid="stSidebar"] button[kind="primary"], [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {background:linear-gradient(90deg,#f0abfc,#c4b5fd); color:#2e1065;}
.hero {min-height:440px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center; padding:30px 8%; background-size:cover; background-position:center; margin-bottom:16px;}
.hero h1 {color:#fff; font-size:clamp(1.3rem,2.6vw,2.2rem); text-shadow:0 3px 8px #000a; text-transform:uppercase;}
.hero p {color:#fff; font-weight:700;}
.kartu {display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:15px; margin-top:16px;}
.kartu div {border-radius:16px; padding:22px; text-align:center; color:#fff; box-shadow:0 6px 16px #0002;}
.kartu b {display:block; font-size:2rem;}
.stApp {background:#ffffff; color:#2e1065;}
[data-testid="stHeader"] {background:transparent;}
.hero, .kartu div {border-radius:20px;}
.hero {box-shadow:0 12px 30px #6d28d955;}
[data-testid="stMain"] button[kind="primary"], [data-testid="stMain"] [data-testid="stBaseButton-primary"] {background:linear-gradient(90deg,#7c3aed,#d946ef); color:#fff; border:0; border-radius:30px; font-weight:700;}
.st-key-hero {min-height:460px; justify-content:center; padding:40px 6%; border-radius:20px; background-color:#4c1d95; background-size:cover; background-position:center; box-shadow:0 12px 30px #6d28d955;}
.judul {color:#fff; text-align:center; text-transform:uppercase; font-weight:800; line-height:1.35; font-size:clamp(1.3rem,2.4vw,2.1rem); text-shadow:0 3px 10px #000;}
.sub {color:#fff; text-align:center; font-weight:700; margin:12px 0; text-shadow:0 2px 6px #000;}
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button p {color:#ffffff !important;}
[data-testid="stSidebar"] button[kind="primary"] p, [data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {color:#2e1065 !important;}
[data-testid="stMain"] button[kind="primary"] p, [data-testid="stMain"] [data-testid="stBaseButton-primary"] p {color:#fff !important; font-weight:700;}
[data-testid="stSidebar"] h2 {color:#fff !important;}
[data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3, [data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] label {color:#2e1065;}
.kartu div, .kartu b {color:#fff !important;}
</style>"""


FOTO_WEB = "https://commons.wikimedia.org/wiki/Special:FilePath/Tenun_Buton.jpg?width=1600"


def latar_hero():
    gelap = "linear-gradient(#1a0b3bb3,#2e106599)"
    # pakai images.jpg; kalau tidak ada, foto lain di folder yang sama
    for foto in [DASAR / "images.jpg"] + sorted(DASAR.glob("*")):
        if foto.is_file() and foto.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            tipe = foto.suffix.lower().lstrip(".").replace("jpg", "jpeg")
            data = base64.b64encode(foto.read_bytes()).decode()
            return f"{gelap}, url(data:image/{tipe};base64,{data})"
    return f"{gelap}, url({FOTO_WEB})"


def pindah(menu):
    st.session_state.menu = menu


def halaman_beranda():
    st.markdown(f"<style>.st-key-hero {{background-image:{latar_hero()};}}</style>", unsafe_allow_html=True)
    with st.container(key="hero"):
        st.markdown(f'<div class="judul">{JUDUL}</div><div class="sub">BERBASIS WEB</div>', unsafe_allow_html=True)
        tengah = st.columns([1, 1, 1])[1]
        tengah.button("Mulai Klasifikasi ➜", on_click=pindah, args=("🔍 Klasifikasi",), type="primary",
                      use_container_width=True)
    isi = [("5.011", "Citra Dataset", "#4c1d95,#7c3aed"), ("2", "Kelas Motif", "#6d28d9,#a855f7"),
        ("78,88%", "Akurasi", "#c026d3,#f0abfc")]
    st.markdown('<div class="kartu">' + "".join(
        f'<div style="background:linear-gradient(90deg,{w})"><b>{n}</b>{t}</div>' for n, t, w in isi) + "</div>",
        unsafe_allow_html=True)


def halaman_klasifikasi():
    st.title("Klasifikasi Motif")
    cara = st.radio("Sumber gambar", ["Unggah file", "Kamera"], horizontal=True)
    if cara == "Unggah file":
        files = st.file_uploader("Pilih satu atau beberapa foto", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                 accept_multiple_files=True)
    else:
        foto = st.camera_input("Ambil foto kain")
        files = [foto] if foto else []
    st.caption("Sistem hanya mengenal Buton dan Muna. Foto selain tenun tetap akan diberi salah satu label.")

    hasil = []
    for file in files or []:
        try:
            rgb = muat_rgb(file)
        except Exception:
            st.error(f"Gagal membaca {file.name}")
            continue
        kelas, skor = prediksi(rgb)
        a, b = st.columns([1, 2])
        a.image(rgb, caption=file.name)
        b.success(f"Prediksi: **Tenun Khas {kelas}**")
        if abs(skor) < 0.3:
            b.warning("Hasil kurang meyakinkan, coba foto yang lebih jelas.")
        hasil.append({"File": file.name, "Prediksi": kelas})
    if hasil:
        st.download_button("Unduh hasil (CSV)", pd.DataFrame(hasil).to_csv(index=False), "hasil_klasifikasi.csv")


def halaman_fitur():
    st.title("Visualisasi Pra-proses dan Fitur")
    file = st.file_uploader("Unggah satu foto", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if not file:
        return
    rgb = muat_rgb(file)
    gray, kontras = praproses(rgb)
    peta, hist = lbp(kontras, 8, 1)
    kolom = st.columns(4)
    gambar = [rgb, gray, kontras, (peta / peta.max() * 255).astype(np.uint8)]
    for k, im, nama in zip(kolom, gambar, ["Asli", "Grayscale", "CLAHE", "Peta LBP (P=8, R=1)"]):
        k.image(im, caption=nama)
    st.subheader("Histogram LBP")
    st.bar_chart(pd.DataFrame({"Frekuensi": hist}))
    st.subheader("Fitur GLCM (rata-rata 4 sudut)")
    g = glcm(kontras)[0]
    tabel = {f"Jarak {d}": [graycoprops(g, p)[i].mean() for p in PROPS] for i, d in enumerate([1, 2, 4])}
    st.dataframe(pd.DataFrame(tabel, index=PROPS))


def halaman_tentang():
    st.title("Tentang Sistem")
    st.write(f"**Judul:** {JUDUL}")
    st.markdown("""
- **LBP** multi-skala (P/R = 8/1, 16/2, 24/3) untuk pola tekstur lokal.
- **GLCM** jarak 1, 2, 4 dan empat sudut untuk hubungan antar piksel.
- **Warna HSV** sebagai fitur tambahan pada model final.
- **SVM** kernel RBF sebagai pengklasifikasi.
""")


MENU = {"🏠 Beranda": halaman_beranda, "🔍 Klasifikasi": halaman_klasifikasi,
        "🧪 Visualisasi Fitur": halaman_fitur, "ℹ️ Tentang": halaman_tentang}
st.markdown(CSS, unsafe_allow_html=True)
st.session_state.setdefault("menu", "🏠 Beranda")
st.sidebar.header("🧵 Tenun Buton & Muna")
for nama in MENU:
    st.sidebar.button(nama, key=nama, on_click=pindah, args=(nama,), use_container_width=True,
                      type="primary" if st.session_state.menu == nama else "secondary")
MENU[st.session_state.menu]()
