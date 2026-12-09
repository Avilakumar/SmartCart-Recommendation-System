import pandas as pd
import numpy as np

REQUIRED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country"
]

def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    initial_rows = len(df)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["CustomerID"] = pd.to_numeric(df["CustomerID"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Country"] = df["Country"].astype("string").str.strip()

    cancelled = df["InvoiceNo"].str.upper().str.startswith("C", na=False)
    negative_qty = df["Quantity"].fillna(0) <= 0
    missing_customer = df["CustomerID"].isna()
    invalid_price = df["UnitPrice"].isna() | (df["UnitPrice"] <= 0)
    invalid_date = df["InvoiceDate"].isna()
    missing_product = df["StockCode"].isna() | df["StockCode"].eq("") | df["StockCode"].str.lower().eq("nan")

    summary = {
        "raw_rows": int(initial_rows),
        "cancelled_invoice_rows": int(cancelled.sum()),
        "non_positive_quantity_rows": int(negative_qty.sum()),
        "missing_customer_rows": int(missing_customer.sum()),
        "invalid_price_rows": int(invalid_price.sum()),
        "invalid_date_rows": int(invalid_date.sum()),
    }

    valid = ~(cancelled | negative_qty | missing_customer | invalid_price | invalid_date | missing_product)
    clean = df.loc[valid].copy()
    clean["CustomerID"] = clean["CustomerID"].astype("int64").astype(str)
    clean["Quantity"] = clean["Quantity"].astype(float)
    clean["UnitPrice"] = clean["UnitPrice"].astype(float)
    clean["Revenue"] = clean["Quantity"] * clean["UnitPrice"]
    clean["Description"] = clean["Description"].fillna("").replace("nan", "")
    clean["StockCode"] = clean["StockCode"].astype(str)
    clean["InvoiceNo"] = clean["InvoiceNo"].astype(str)
    clean = clean.drop_duplicates()
    clean = clean.sort_values("InvoiceDate").reset_index(drop=True)

    summary["clean_rows"] = int(len(clean))
    summary["removed_rows_total"] = int(initial_rows - len(clean))
    summary["unique_customers"] = int(clean["CustomerID"].nunique())
    summary["unique_products"] = int(clean["StockCode"].nunique())
    return clean, summary

def build_product_catalog(clean: pd.DataFrame) -> pd.DataFrame:
    catalog = (
        clean.groupby("StockCode", as_index=False)
        .agg(
            Description=("Description", lambda x: x.mode().iloc[0] if not x.mode().empty else ""),
            total_quantity=("Quantity", "sum"),
            invoice_count=("InvoiceNo", "nunique"),
            customer_count=("CustomerID", "nunique"),
            average_price=("UnitPrice", "mean"),
            total_revenue=("Revenue", "sum"),
        )
    )
    catalog["Description"] = catalog["Description"].fillna("").astype(str)
    return catalog
