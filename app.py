import base64
import io
from functools import lru_cache
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, render_template, request, send_from_directory
from PIL import Image, ImageOps
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

DASAR = Path(__file__).parent
app = Flask(__name__, template_folder=str(DASAR), static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

# Konstanta harus sama dengan notebook pelatihan
IMG_SIZE = 256
SUDUT = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
LBP_MULTI = [(8, 1), (16, 2), (24, 3)]


@lru_cache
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


def ke_url(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/<any('style.css', 'images.jpg'):nama>")
def aset(nama):
    return send_from_directory(DASAR, nama)


@app.route("/")
def beranda():
    return render_template("index.html", hal="beranda")


@app.route("/klasifikasi", methods=["GET", "POST"])
def klasifikasi():
    hasil = []
    for file in request.files.getlist("foto"):
        try:
            rgb = muat_rgb(file)
        except Exception:
            hasil.append({"nama": file.filename, "gagal": True})
            continue
        kelas, skor = prediksi(rgb)
        hasil.append({"nama": file.filename, "gambar": ke_url(rgb), "kelas": kelas, "ragu": abs(skor) < 0.3})
    return render_template("index.html", hal="klasifikasi", hasil=hasil)


@app.route("/fitur", methods=["GET", "POST"])
def fitur():
    gambar, error = [], None
    file = request.files.get("foto")
    if file:
        try:
            rgb = muat_rgb(file)
            gray, kontras = praproses(rgb)
            peta = lbp(kontras, 8, 1)[0]
            peta = (peta / max(peta.max(), 1) * 255).astype(np.uint8)
            gambar = [(n, ke_url(g)) for n, g in
                      [("Asli", rgb), ("Grayscale", gray), ("CLAHE", kontras), ("LBP", peta)]]
        except Exception:
            error = "Gambar gagal dibaca."
    return render_template("index.html", hal="fitur", gambar=gambar, error=error)


@app.route("/tentang")
def tentang():
    return render_template("index.html", hal="tentang")


if __name__ == "__main__":
    app.run()
