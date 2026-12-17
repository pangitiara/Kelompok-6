
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

from config import (
    MODEL_PATH,
    PROTOTYPES_PATH,
    OOD_CONFIG_PATH,
    REPORT_DIR,
)
from data_utils import build_dataset, load_split
from ood import l2norm


def main():
    # Memuat pembagian data dan model yang sudah ada
    split = load_split()
    classes = split["classes"]

    model = keras.models.load_model(MODEL_PATH)
    extractor = keras.Model(
        model.input,
        [model.get_layer("embedding").output, model.output]
    )

    # Memuat prototipe dan ambang similarity yang digunakan aplikasi
    protos = np.load(PROTOTYPES_PATH)
    cfg = json.loads(OOD_CONFIG_PATH.read_text(encoding="utf-8"))
    sim_threshold = float(cfg["sim_threshold"])

    # Mengambil fitur dari seluruh data validasi
    embeddings = []
    probabilities = []
    labels = []

    for x, y in build_dataset(split["val"]):
        emb, probs = extractor.predict(x, verbose=0)
        embeddings.append(emb)
        probabilities.append(probs)
        labels.extend(y.numpy().tolist())

    embeddings = l2norm(np.concatenate(embeddings))
    probabilities = np.concatenate(probabilities)
    labels = np.asarray(labels)

    # Menghitung kelas prediksi dan cosine similarity
    predictions = probabilities.argmax(axis=1)
    similarities = np.sum(
        embeddings * protos[predictions],
        axis=1
    )

    correct = predictions == labels

    # Membuat folder laporan
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Membuat histogram
    plt.figure(figsize=(10, 6))

    plt.hist(
        similarities[correct],
        bins=25,
        alpha=0.7,
        label="Prediksi benar"
    )

    if np.any(~correct):
        plt.hist(
            similarities[~correct],
            bins=25,
            alpha=0.7,
            label="Prediksi salah"
        )

    plt.axvline(
        sim_threshold,
        linestyle="--",
        linewidth=2,
        label=f"Ambang similarity = {sim_threshold:.4f}"
    )

    plt.title("Distribusi Cosine Similarity Data Validasi")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Jumlah Citra")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()

    output = REPORT_DIR / "histogram_cosine_similarity.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("=== HASIL HISTOGRAM COSINE SIMILARITY ===")
    print(f"Jumlah data validasi : {len(labels)}")
    print(f"Prediksi benar       : {correct.sum()}")
    print(f"Prediksi salah       : {(~correct).sum()}")
    print(f"Ambang similarity    : {sim_threshold:.4f}")
    print(f"Rata-rata similarity : {similarities.mean():.4f}")
    print(f"Grafik tersimpan di  : {output}")


if __name__ == "__main__":
    main()