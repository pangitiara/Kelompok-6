"""Aturan penolakan objek di luar kelas (dipakai oleh calibrate_ood.py dan predictor.py).

Sebuah gambar DITOLAK bila salah satu terpenuhi:
  1. probabilitas tertinggi (confidence softmax) < conf_threshold
  2. kemiripan kosinus embedding ke prototipe kelas terprediksi < sim_threshold
  3. kelas terprediksi adalah kelas 'Bukan_TOGA' (jika kelas ini dibuat)
"""
import numpy as np

from config import REJECT_CLASS


def l2norm(x):
    x = np.asarray(x, dtype="float32")
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def decide(pred_idx, conf, sim, classes, conf_thr, sim_thr):
    """Vektorisasi: semua argumen berupa array 1 dimensi. Mengembalikan (diterima, alasan-per-aturan)."""
    pred_idx = np.atleast_1d(pred_idx)
    is_reject_cls = np.array([classes[i] == REJECT_CLASS for i in pred_idx])
    low_conf = np.atleast_1d(conf) < conf_thr
    low_sim = np.atleast_1d(sim) < sim_thr
    accepted = ~(is_reject_cls | low_conf | low_sim)
    return accepted, is_reject_cls, low_conf, low_sim
