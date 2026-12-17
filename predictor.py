"""Pembungkus model: prediksi + keputusan menerima/menolak."""
import json
import threading

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow import keras

from config import (CLASS_NAMES_PATH, IMG_SIZE, INFO_PATH, MODEL_PATH, OOD_CONFIG_PATH, PROTOTYPES_PATH)
from ood import decide, l2norm


class TogaPredictor:
    def __init__(self):
        for p in (MODEL_PATH, CLASS_NAMES_PATH, PROTOTYPES_PATH, OOD_CONFIG_PATH):
            if not p.exists():
                raise FileNotFoundError(f"{p.name} belum ada. Jalankan dulu: python train.py lalu python calibrate_ood.py")
        self.classes = json.loads(CLASS_NAMES_PATH.read_text())
        self.info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
        cfg = json.loads(OOD_CONFIG_PATH.read_text())
        self.conf_thr, self.sim_thr = cfg["conf_threshold"], cfg["sim_threshold"]
        self.protos = np.load(PROTOTYPES_PATH)
        model = keras.models.load_model(MODEL_PATH)
        self.extractor = keras.Model(model.input, [model.get_layer("embedding").output, model.output])
        self._lock = threading.Lock()
        self.predict(Image.new("RGB", (64, 64), "white"))     # pemanasan

    def _prepare(self, img):
        img = ImageOps.exif_transpose(img).convert("RGB")
        arr = np.asarray(img, dtype="float32")
        # resize yang sama dengan saat training (tf.image.resize)
        return tf.image.resize(arr, IMG_SIZE).numpy()[None]

    def predict(self, img):
        x = self._prepare(img)
        with self._lock:
            emb, probs = self.extractor(x, training=False)
        emb, probs = l2norm(emb.numpy())[0], probs.numpy()[0]
        idx = int(probs.argmax())
        conf = float(probs[idx])
        sim = float(emb @ self.protos[idx])
        accepted, is_rej_cls, low_conf, low_sim = decide([idx], [conf], [sim], self.classes,
                                                         self.conf_thr, self.sim_thr)
        reasons = []
        if is_rej_cls[0]: reasons.append("Model mengenali objek ini sebagai kelas 'Bukan TOGA'.")
        if low_conf[0]: reasons.append("Tingkat keyakinan model terlalu rendah.")
        if low_sim[0]: reasons.append("Ciri visual objek tidak mirip dengan 5 jenis TOGA yang dikenali.")
        top = sorted(range(len(self.classes)), key=lambda i: -probs[i])[:3]
        result = {
            "accepted": bool(accepted[0]),
            "predicted": self.classes[idx],
            "confidence": conf,
            "similarity": sim,
            "thresholds": {"confidence": self.conf_thr, "similarity": self.sim_thr},
            "reasons": reasons,
            "top3": [{"name": self.classes[i], "prob": float(probs[i])} for i in top],
        }
        if result["accepted"]:
            result["info"] = self.info.get(self.classes[idx], {})
        return result
