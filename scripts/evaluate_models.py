import pandas as pd
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import CLEAN_FILE, CATALOG_FILE, REPORT_DIR
from src.evaluation import evaluate_recommender

def main():
    if not CLEAN_FILE.exists() or not CATALOG_FILE.exists():
        raise FileNotFoundError("Run `python scripts/prepare_data.py` first.")
    transactions = pd.read_csv(CLEAN_FILE, parse_dates=["InvoiceDate"])
    catalog = pd.read_csv(CATALOG_FILE)
    results = evaluate_recommender(transactions, catalog)
    out = REPORT_DIR / "model_evaluation.csv"
    results.to_csv(out, index=False)
    print(results.to_string(index=False))
    print(f"Saved: {out}")

if __name__ == "__main__":
    main()
