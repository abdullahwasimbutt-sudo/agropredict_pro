"""Paths, constants and column names used by every other file."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "Crop_recommendation.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "crop_net.pt"        # weights + settings, loaded by the web app
RESULTS_DIR = ROOT / "results"                 # small CSV/JSON files the web app reads

# MLflow keeps runs in one SQLite file and artifacts in a folder, both in the project root.
MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACTS = ROOT / "mlartifacts"
EXPERIMENT = "agropredict-crop-net"
REGISTERED_MODEL = "agropredict-crop-net"

SEED = 42
TEST_SIZE = 0.20       # 440 of 2,200 rows
CV_FOLDS = 5
SCORE_MISSING = (0, 1, 2, 3)      # tuning score = average macro F1 with this many values hidden
TEST_MISSING = (0, 1, 2, 3, 4, 5)

RENAME = {"N": "nitrogen", "P": "phosphorus", "K": "potassium", "label": "crop"}
FEATURES = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]
TARGET = "crop"
LABELS = {
    "nitrogen": ("Nitrogen", "kg/ha"), "phosphorus": ("Phosphorus", "kg/ha"),
    "potassium": ("Potassium", "kg/ha"), "temperature": ("Temperature", "°C"),
    "humidity": ("Humidity", "%"), "ph": ("Soil pH", ""), "rainfall": ("Rainfall", "mm"),
}
