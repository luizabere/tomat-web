"""Server Flask untuk Klasifikasi Penyakit Daun Tomat (MobileNetV2).
Jalankan:  python app.py   ->  buka http://127.0.0.1:5000
"""
import base64, io, json, os

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
import keras

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model", "mobilenetv2_tomat_finetuned.keras")
CLASS_PATH = os.path.join(BASE, "model", "class_names.json")
IMG_SIZE = 224
# Model TIDAK memiliki layer Rescaling, jadi normalisasi dilakukan di sini.
# Harus SAMA dengan saat training. Pilihan: "mobilenet" ([-1,1], preprocess_input), "01" ([0,1]), "none" ([0,255]).
PREPROCESS = os.environ.get("PREPROCESS", "mobilenet")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

model = keras.models.load_model(MODEL_PATH, compile=False)
with open(CLASS_PATH, encoding="utf-8") as f:
    CLASSES = json.load(f)

# --- siapkan Grad-CAM (opsional; kalau gagal, prediksi tetap jalan) ---
GRADCAM_OK = False
try:
    base = next(l for l in model.layers
            if isinstance(l, keras.Model) and any(x.name == "out_relu" for x in l.layers))
    idx = model.layers.index(base)
    head = model.layers[idx + 1:]  # GAP -> Dropout -> Dense
    conv_out = base.get_layer("out_relu").output
    cam_model = keras.Model(base.inputs, [conv_out, base.output])
    GRADCAM_OK = True
except Exception as e:  # pragma: no cover
    print("Grad-CAM dinonaktifkan:", e)


def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32)
    if PREPROCESS == "mobilenet":
        x = x / 127.5 - 1.0
    elif PREPROCESS == "01":
        x = x / 255.0
    return x[None, ...]


def gradcam_overlay(x: np.ndarray, class_idx: int, original: Image.Image):
    with tf.GradientTape() as tape:
        feat, y = cam_model(x, training=False)
        tape.watch(feat)
        for l in head:
            y = l(y, training=False) if isinstance(l, keras.layers.Dropout) else l(y)
        score = y[:, class_idx]
    grads = tape.gradient(score, feat)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * feat, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    cam = np.asarray(Image.fromarray((cam * 255).astype("uint8")).resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)) / 255.0
    # colormap ala "jet"
    r = np.clip(1.5 - np.abs(4 * cam - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * cam - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * cam - 1), 0, 1)
    heat = np.stack([r, g, b], -1) * 255
    base_img = np.asarray(original.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32)
    out = np.clip(0.55 * base_img + 0.45 * heat, 0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify(error="Tidak ada file 'image'."), 400
    try:
        img = Image.open(f.stream)
        img.load()
    except (UnidentifiedImageError, OSError):
        return jsonify(error="File bukan citra yang valid."), 400

    x = preprocess(img)
    probs = model(x, training=False).numpy()[0]
    top = int(np.argmax(probs))

    cam = None
    if GRADCAM_OK:
        try:
            cam = gradcam_overlay(x, top, img)
        except Exception as e:
            print("Grad-CAM gagal:", e)
    return jsonify(classes=CLASSES, probs=[float(p) for p in probs], gradcam=cam)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
