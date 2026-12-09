import json
import joblib
from src.config import CLEAN_FILE, CATALOG_FILE, MODEL_FILE, REPORT_DIR
from src.data_loader import load_raw_data
from src.preprocessing import clean_transactions, build_product_catalog
from src.recommender import SmartCartRecommender

def run_pipeline():
    raw = load_raw_data()
    clean, summary = clean_transactions(raw)
    catalog = build_product_catalog(clean)
    clean.to_csv(CLEAN_FILE, index=False)
    catalog.to_csv(CATALOG_FILE, index=False)
    model = SmartCartRecommender(clean, catalog)
    joblib.dump(model, MODEL_FILE)
    with open(REPORT_DIR / "data_quality_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Pipeline completed.")
    print(json.dumps(summary, indent=2))
    print(f"Saved cleaned data: {CLEAN_FILE}")
    print(f"Saved catalog: {CATALOG_FILE}")
    print(f"Saved model: {MODEL_FILE}")

if __name__ == "__main__":
    run_pipeline()
