"""Kalibrasi penolakan objek di luar kelas.

Langkah:
 1. Hitung embedding (keluaran GlobalAveragePooling) seluruh data train -> prototipe tiap kelas (rata-rata).
 2. Dari data validasi yang diklasifikasi benar, tentukan ambang confidence & kemiripan.
 3. Uji pada data uji (berapa % gambar asli diterima) dan, bila ada folder dataset_ood/,
    berapa % objek asing berhasil ditolak.

Jalankan:  python calibrate_ood.py
"""
import json

import numpy as np
from tensorflow import keras

from config import (BASE_DIR, MIN_CONF_THRESHOLD, MODEL_PATH, OOD_CONFIG_PATH, OOD_DIR,
                    OOD_PERCENTILE, PROTOTYPES_PATH, REPORT_DIR, VALID_EXT)
from data_utils import build_dataset, load_split
from ood import decide, l2norm


def extract(extractor, items):
    embs, probs, labels = [], [], []
    for x, y in build_dataset(items):
        e, p = extractor.predict(x, verbose=0)
        embs.append(e); probs.append(p); labels.append(y.numpy())
    return l2norm(np.concatenate(embs)), np.concatenate(probs), np.concatenate(labels)


def main():
    split = load_split()
    classes = split["classes"]
    model = keras.models.load_model(MODEL_PATH)
    extractor = keras.Model(model.input, [model.get_layer("embedding").output, model.output])

    # 1) Prototipe kelas dari data train
    emb_tr, _, y_tr = extract(extractor, split["train"])
    protos = l2norm(np.stack([emb_tr[y_tr == i].mean(axis=0) for i in range(len(classes))]))
    np.save(PROTOTYPES_PATH, protos)

    def score(items):
        emb, probs, y = extract(extractor, items)
        pred = probs.argmax(axis=1)
        conf = probs.max(axis=1)
        sim = np.sum(emb * protos[pred], axis=1)
        return pred, conf, sim, y

    # 2) Ambang dari data validasi (hanya yang diprediksi benar)
    pred, conf, sim, y = score(split["val"])
    ok = pred == y
    conf_thr = float(max(MIN_CONF_THRESHOLD, np.percentile(conf[ok], OOD_PERCENTILE)))
    sim_thr = float(np.percentile(sim[ok], OOD_PERCENTILE))
    OOD_CONFIG_PATH.write_text(json.dumps(
        {"conf_threshold": conf_thr, "sim_threshold": sim_thr, "percentile": OOD_PERCENTILE}, indent=2))
    print(f"Ambang confidence = {conf_thr:.3f} | ambang kemiripan = {sim_thr:.3f}")

    # 3) Evaluasi
    lines = [f"conf_threshold={conf_thr:.4f}  sim_threshold={sim_thr:.4f}"]
    pred, conf, sim, y = score(split["test"])
    acc, *_ = decide(pred, conf, sim, classes, conf_thr, sim_thr)
    lines.append(f"Data uji TOGA : {acc.mean()*100:.1f}% diterima ({acc.sum()}/{len(acc)})")

    ood_files = sorted(p for p in OOD_DIR.rglob("*") if p.suffix.lower() in VALID_EXT) if OOD_DIR.exists() else []
   
    if ood_files:
        items = [[str(p.relative_to(BASE_DIR)), -1] for p in ood_files]
        pred, conf, sim, _ = score(items)

        acc, is_rej_cls, low_conf, low_sim = decide(
            pred, conf, sim, classes, conf_thr, sim_thr
        )

        rejected = ~acc

        lines.append(
            f"Data OOD      : {rejected.mean()*100:.1f}% ditolak "
            f"({rejected.sum()}/{len(rejected)})"
        )

        lines.append("\nDETAIL HASIL SETIAP GAMBAR OOD:")

        for i, path in enumerate(ood_files):
            status = "DITOLAK" if rejected[i] else "DITERIMA"
            alasan = []

            if is_rej_cls[i]:
                alasan.append("kelas penolakan")
            if low_conf[i]:
                alasan.append("confidence rendah")
            if low_sim[i]:
                alasan.append("similarity rendah")

            alasan_text = ", ".join(alasan) if alasan else "-"

            lines.append(
                f"{path.name} | "
                f"Prediksi: {classes[pred[i]]} | "
                f"Confidence: {conf[i]:.4f} | "
                f"Similarity: {sim[i]:.4f} | "
                f"Status: {status} | "
                f"Alasan: {alasan_text}"
            )
    else:
        lines.append(
            "Data OOD: folder dataset_ood/ tidak ditemukan."
        )

    print("\n".join(lines))
    (REPORT_DIR / "hasil_penolakan.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    
if __name__ == "__main__":
    main()