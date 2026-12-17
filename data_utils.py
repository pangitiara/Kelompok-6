"""Pembagian data (train/val/test) dan pembuatan tf.data pipeline."""
import json
import random

import tensorflow as tf

from config import (BASE_DIR, BATCH_SIZE, DATASET_DIR, IMG_SIZE, MODEL_DIR, SEED,
                    SPLIT_PATH, TEST_RATIO, VAL_RATIO, VALID_EXT)

AUTOTUNE = tf.data.AUTOTUNE


def list_classes():
    if not DATASET_DIR.exists():
        raise SystemExit(f"Folder dataset tidak ditemukan: {DATASET_DIR}\n"
                         "Letakkan folder 'dataset_toga' (berisi 5 subfolder jenis tanaman) di sebelah train.py.")
    classes = sorted(d.name for d in DATASET_DIR.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit("Dataset harus berisi minimal 2 subfolder kelas.")
    return classes


def make_split():
    """Bagi data per kelas secara acak-tetap (seed) lalu simpan ke split.json."""
    classes = list_classes()
    rng = random.Random(SEED)
    split = {"classes": classes, "train": [], "val": [], "test": []}
    for idx, cls in enumerate(classes):
        files = sorted(p for p in (DATASET_DIR / cls).iterdir() if p.suffix.lower() in VALID_EXT)
        rng.shuffle(files)
        n_test, n_val = int(len(files) * TEST_RATIO), int(len(files) * VAL_RATIO)
        parts = {"test": files[:n_test],
                 "val": files[n_test:n_test + n_val],
                 "train": files[n_test + n_val:]}
        for name, fl in parts.items():
            split[name] += [[str(f.relative_to(BASE_DIR)), idx] for f in fl]
        print(f"{cls:<14} total={len(files):<4} train={len(parts['train']):<4} "
              f"val={len(parts['val']):<4} test={len(parts['test'])}")
    MODEL_DIR.mkdir(exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split))
    return split


def load_split():
    return json.loads(SPLIT_PATH.read_text())


def _load(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE)          # float32, rentang 0..255 (normalisasi ada di dalam model)
    return img, label


def build_dataset(items, training=False):
    """items: list [path_relatif, label]. Gambar rusak otomatis dilewati."""
    paths = [str(BASE_DIR / p) for p, _ in items]
    labels = [int(l) for _, l in items]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=AUTOTUNE).ignore_errors()
    return ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
