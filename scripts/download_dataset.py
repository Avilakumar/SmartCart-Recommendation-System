from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import io
import zipfile
import requests
from src.config import RAW_DIR, RAW_FILE

URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        print(f"Dataset already exists: {RAW_FILE}")
        return
    print("Downloading UCI Online Retail dataset...")
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        candidates = [n for n in archive.namelist() if n.lower().endswith((".xlsx", ".xls"))]
        if not candidates:
            raise RuntimeError(f"No Excel file found in archive. Files: {archive.namelist()}")
        selected = candidates[0]
        RAW_FILE.write_bytes(archive.read(selected))
    print(f"Saved dataset to {RAW_FILE}")

if __name__ == "__main__":
    main()
