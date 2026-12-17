
"""Aplikasi web Flask untuk identifikasi Tanaman Obat Keluarga."""
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from predictor import TogaPredictor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
predictor = TogaPredictor()


@app.get("/")
def index():
    return render_template(
        "index.html",
        classes=[c for c in predictor.classes if c != "Bukan_TOGA"],
        info=predictor.info
    )


@app.post("/api/predict")
def api_predict():
    file = request.files.get("image")

    if file is None or file.filename == "":
        return jsonify(error="Tidak ada foto yang dikirim."), 400

    try:
        img = Image.open(file.stream)
        img.load()
    except (UnidentifiedImageError, OSError):
        return jsonify(
            error="File bukan gambar yang valid. Gunakan JPG, PNG, atau WEBP."
        ), 400

    return jsonify(predictor.predict(img))


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Ukuran foto terlalu besar (maksimal 10 MB)."), 413


if __name__ == "__main__":
    # 0.0.0.0 memungkinkan akses dari perangkat lain di Wi-Fi yang sama.
    app.run(host="0.0.0.0", port=5000, debug=False)

