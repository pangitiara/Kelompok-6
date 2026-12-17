"""Konfigurasi terpusat proyek Sistem Identifikasi TOGA (MobileNetV2)."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# --- Lokasi data & keluaran ---
DATASET_DIR = BASE_DIR / "dataset_toga"      # berisi 1 subfolder per jenis tanaman
OOD_DIR = BASE_DIR / "dataset_ood"           # OPSIONAL: foto objek di luar 5 kelas (untuk uji penolakan)
MODEL_DIR = BASE_DIR / "model"
REPORT_DIR = MODEL_DIR / "reports"
MODEL_PATH = MODEL_DIR / "toga_mobilenetv2.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
SPLIT_PATH = MODEL_DIR / "split.json"
PROTOTYPES_PATH = MODEL_DIR / "prototypes.npy"
OOD_CONFIG_PATH = MODEL_DIR / "ood_config.json"
INFO_PATH = BASE_DIR / "data" / "toga_info.json"

# --- Data & training ---
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15
EPOCHS_HEAD = 12          # tahap 1: hanya melatih lapisan klasifikasi (base dibekukan)
EPOCHS_FINE = 15          # tahap 2: fine-tuning sebagian lapisan atas MobileNetV2
FINE_TUNE_AT = 100        # lapisan base ke-100 ke atas dilatih ulang (MobileNetV2 punya 154 lapisan)
LR_HEAD = 1e-3
LR_FINE = 1e-5

# --- Penolakan objek di luar kelas ---
OOD_PERCENTILE = 3        # ambang diambil dari persentil ke-3 data validasi yang benar (≈97% data asli lolos)
MIN_CONF_THRESHOLD = 0.60
# Jika Anda membuat folder dataset_toga/Bukan_TOGA (kelas ke-6 berisi objek lain),
# prediksi ke kelas ini otomatis ditolak.
REJECT_CLASS = "Bukan_TOGA"

VALID_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
