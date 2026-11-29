
"""
Aplikasi Web Klasifikasi Sampah (TrashNet)
Menggunakan model MobileNetV2 dan CNN.
"""

import io
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError


# ==================================================
# KONFIGURASI
# ==================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

LABEL_ID = {
    "cardboard": "Kardus",
    "glass": "Kaca",
    "metal": "Logam",
    "paper": "Kertas",
    "plastic": "Plastik",
    "trash": "Sampah lainnya"
}

IMG_SIZE = (128, 128)

MODELS = {
    "mobilenet": {
        "file": "mobilenetv2_garbage_fixed.keras",
        "name": "MobileNetV2",
        "accuracy": 81.58
    },
    "cnn": {
        "file": "model_cnn.keras",
        "name": "CNN awal",
        "accuracy": 66.05
    }
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

_loaded = {}


# ==================================================
# KOMPATIBILITAS KERAS
# ==================================================

class CompatibleGlorotUniform(tf.keras.initializers.GlorotUniform):
    """
    Menangani konfigurasi GlorotUniform dari model
    yang memiliki parameter input_axes dan output_axes.
    """

    def __init__(
        self,
        seed=None,
        input_axes=None,
        output_axes=None
    ):
        super().__init__(seed=seed)


# ==================================================
# MEMUAT MODEL
# ==================================================

def get_model(key):

    if key not in MODELS:
        raise ValueError("Model tidak dikenal.")

    if key not in _loaded:

        path = os.path.join(
            MODEL_DIR,
            MODELS[key]["file"]
        )

        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"File model tidak ditemukan: {path}"
            )

        custom_objects = {
            "GlorotUniform": CompatibleGlorotUniform,
            "keras.initializers>GlorotUniform": CompatibleGlorotUniform,
            "keras.initializers.GlorotUniform": CompatibleGlorotUniform
        }

        app.logger.info(
            "Memuat model: %s", path
        )

        model = tf.keras.models.load_model(
            path,
            compile=False,
            custom_objects=custom_objects,
            safe_mode=True
        )

        _loaded[key] = model

        app.logger.info(
            "Model %s berhasil dimuat.",
            MODELS[key]["name"]
        )

    return _loaded[key]


# ==================================================
# PREPROCESSING GAMBAR
# ==================================================

def preprocess(file_bytes):

    image = Image.open(io.BytesIO(file_bytes))

    image = ImageOps.exif_transpose(image)

    image = image.convert("RGB")

    image = image.resize(
        IMG_SIZE,
        Image.Resampling.BICUBIC
    )

    array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    return np.expand_dims(array, axis=0)


# ==================================================
# DAFTAR MODEL YANG TERSEDIA
# ==================================================

def available_models():

    return [
        key
        for key, value in MODELS.items()
        if os.path.isfile(
            os.path.join(MODEL_DIR, value["file"])
        )
    ]


# ==================================================
# HALAMAN UTAMA
# ==================================================

@app.route("/")
def index():

    return render_template("index.html")


# ==================================================
# INFORMASI MODEL
# ==================================================

@app.route("/api/info")
def info():

    ready = available_models()

    return jsonify({
        "models": [
            {
                "key": key,
                "name": MODELS[key]["name"],
                "accuracy": MODELS[key]["accuracy"]
            }
            for key in ready
        ],

        "default": (
            "mobilenet"
            if "mobilenet" in ready
            else (ready[0] if ready else None)
        )
    })


# ==================================================
# PREDIKSI GAMBAR
# ==================================================

@app.route("/api/predict", methods=["POST"])
def predict():

    key = request.form.get(
        "model",
        "mobilenet"
    )

    if key not in MODELS:
        return jsonify({
            "error": "Model tidak dikenal."
        }), 400

    if key not in available_models():
        return jsonify({
            "error": "File model tidak ditemukan di folder models."
        }), 404

    upload = request.files.get("image")

    if upload is None or upload.filename == "":
        return jsonify({
            "error": "Silakan pilih gambar terlebih dahulu."
        }), 400

    try:

        batch = preprocess(upload.read())

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "error": "File gambar tidak valid. Gunakan JPG, PNG, atau WebP."
        }), 400

    try:

        model = get_model(key)

        probs = model.predict(
            batch,
            verbose=0
        )[0]

        if len(probs) != len(CLASSES):
            raise ValueError(
                f"Output model memiliki {len(probs)} kelas, "
                f"seharusnya {len(CLASSES)} kelas."
            )

        best = int(np.argmax(probs))

        return jsonify({
            "model": MODELS[key]["name"],

            "label": CLASSES[best],

            "label_id": LABEL_ID[CLASSES[best]],

            "confidence": round(
                float(probs[best]) * 100,
                2
            ),

            "probabilities": [
                {
                    "label": category,
                    "label_id": LABEL_ID[category],
                    "value": round(
                        float(probability) * 100,
                        2
                    )
                }
                for category, probability
                in zip(CLASSES, probs)
            ]
        })

    except Exception as e:

        app.logger.exception(
            "Terjadi kesalahan saat memuat atau menjalankan model."
        )

        return jsonify({
            "error": f"Gagal melakukan prediksi: {str(e)}"
        }), 500


# ==================================================
# ERROR HANDLER
# ==================================================

@app.errorhandler(413)
def too_large(error):

    return jsonify({
        "error": "Ukuran gambar terlalu besar. Maksimal 8 MB."
    }), 413


# ==================================================
# MENJALANKAN APLIKASI
# ==================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
