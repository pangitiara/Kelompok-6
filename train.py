"""Training MobileNetV2 (transfer learning + fine-tuning) untuk 5 jenis TOGA.

Jalankan:  python train.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from config import (CLASS_NAMES_PATH, EPOCHS_FINE, EPOCHS_HEAD, FINE_TUNE_AT, IMG_SIZE,
                    LR_FINE, LR_HEAD, MODEL_DIR, MODEL_PATH, REPORT_DIR, SEED)
from data_utils import build_dataset, make_split


def build_model(num_classes, pretrained=True):
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.2),
        layers.RandomBrightness(0.2),
    ], name="augmentation")

    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,), include_top=False,
        weights="imagenet" if pretrained else None)
    base.trainable = False

    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image")      # piksel 0..255
    x = augmentation(inputs)                                       # hanya aktif saat training
    x = layers.Rescaling(1 / 127.5, offset=-1, name="preprocess")(x)  # sama dengan preprocess_input MobileNetV2
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="embedding")(x)         # vektor fitur 1280-dim (dipakai untuk penolakan)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name="toga_mobilenetv2"), base


def callbacks():
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
    ]


def plot_history(h1, h2):
    acc = h1.history["accuracy"] + h2.history["accuracy"]
    val_acc = h1.history["val_accuracy"] + h2.history["val_accuracy"]
    loss = h1.history["loss"] + h2.history["loss"]
    val_loss = h1.history["val_loss"] + h2.history["val_loss"]
    split_at = len(h1.history["accuracy"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, tr, va, title in ((ax[0], acc, val_acc, "Akurasi"), (ax[1], loss, val_loss, "Loss")):
        a.plot(tr, label="train")
        a.plot(va, label="validasi")
        a.axvline(split_at - 0.5, color="gray", ls="--", label="mulai fine-tuning")
        a.set_title(title); a.set_xlabel("epoch"); a.legend()
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "kurva_training.png", dpi=150)
    plt.close(fig)


def evaluate(model, test_ds, classes):
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true += y.numpy().tolist()
        y_pred += np.argmax(model.predict(x, verbose=0), axis=1).tolist()
    report = classification_report(y_true, y_pred, target_names=classes, digits=4)
    print("\n=== HASIL PADA DATA UJI ===\n" + report)
    (REPORT_DIR / "classification_report.txt").write_text(report)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 6))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Greens", xticks_rotation=30, colorbar=False)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    keras.utils.set_random_seed(SEED)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    split = make_split()
    classes = split["classes"]
    train_ds = build_dataset(split["train"], training=True)
    val_ds = build_dataset(split["val"])
    test_ds = build_dataset(split["test"])

    model, base = build_model(len(classes))
    model.compile(optimizer=keras.optimizers.Adam(LR_HEAD),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    print("\n### Tahap 1: melatih lapisan klasifikasi (base dibekukan)")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks())

    print("\n### Tahap 2: fine-tuning lapisan atas MobileNetV2")
    base.trainable = True
    for layer in base.layers[:FINE_TUNE_AT]:
        layer.trainable = False
    for layer in base.layers:                       # BatchNorm tetap beku agar stabil
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=keras.optimizers.Adam(LR_FINE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=callbacks())

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_PATH)
    CLASS_NAMES_PATH.write_text(json.dumps(classes, ensure_ascii=False))
    plot_history(h1, h2)
    evaluate(model, test_ds, classes)
    print(f"\nModel tersimpan di {MODEL_PATH}\nLanjutkan dengan:  python calibrate_ood.py")


if __name__ == "__main__":
    main()
