import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import CLEAN_FILE, CATALOG_FILE, REPORT_DIR
from src.data_loader import load_raw_data
from src.preprocessing import clean_transactions, build_product_catalog

def main():
    raw = load_raw_data()
    clean, summary = clean_transactions(raw)
    catalog = build_product_catalog(clean)
    clean.to_csv(CLEAN_FILE, index=False)
    catalog.to_csv(CATALOG_FILE, index=False)
    (REPORT_DIR / "data_quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Data preparation complete.")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
