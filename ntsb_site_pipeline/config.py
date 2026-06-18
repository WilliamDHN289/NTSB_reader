from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INFO_MODELS_DIR = BASE_DIR / "info_models"
REFINE_MODELS_DIR = BASE_DIR / "refine_models"
OUTPUT_DIR = BASE_DIR / "output"
ENCODING_MAP_PATH = BASE_DIR / "ntsb_encoding_map.json"
REFERENCE_CSV_PATH = BASE_DIR / "ntsb_ml_filled.csv"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

STATE_TO_SLUG = {
    "alaska": "alaska",
    "ak": "alaska",
    "california": "california",
    "ca": "california",
    "florida": "florida",
    "fl": "florida",
    "kansas": "kansas",
    "ks": "kansas",
    "oregon": "oregon",
    "or": "oregon",
}
