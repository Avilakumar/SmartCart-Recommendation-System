from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

RAW_FILE = RAW_DIR / "Online Retail.xlsx"
CLEAN_FILE = PROCESSED_DIR / "clean_transactions.csv"
CATALOG_FILE = PROCESSED_DIR / "product_catalog.csv"
MODEL_FILE = MODEL_DIR / "smartcart_model.joblib"

TOP_N = 10
HYBRID_WEIGHTS = {
    "popularity": 0.15,
    "content": 0.40,
    "collaborative": 0.45,
}
RANDOM_STATE = 42

for folder in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)
