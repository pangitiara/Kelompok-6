from tensorflow import keras

from config import MODEL_PATH, REPORT_DIR
from data_utils import build_dataset, load_split
from train import evaluate

REPORT_DIR.mkdir(parents=True, exist_ok=True)
split = load_split()
model = keras.models.load_model(MODEL_PATH)
evaluate(model, build_dataset(split["test"]), split["classes"])