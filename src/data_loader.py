from pathlib import Path
import pandas as pd
from src.config import RAW_FILE

def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    file_path = Path(path) if path else RAW_FILE
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}. Run `python scripts/download_dataset.py` "
            "or place Online Retail.xlsx in data/raw/."
        )
    suffix = file_path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path, engine="openpyxl")
    if suffix == ".csv":
        return pd.read_csv(file_path)
    raise ValueError(f"Unsupported dataset format: {suffix}")
