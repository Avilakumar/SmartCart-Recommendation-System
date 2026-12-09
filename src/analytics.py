import pandas as pd

def get_customer_stats(transactions: pd.DataFrame, customer_id: str) -> dict:
    data = transactions[transactions["CustomerID"].astype(str) == str(customer_id)]
    if data.empty:
        return {"orders": 0, "products": 0, "quantity": 0, "revenue": 0.0, "last_purchase": None}
    return {
        "orders": int(data["InvoiceNo"].nunique()),
        "products": int(data["StockCode"].nunique()),
        "quantity": float(data["Quantity"].sum()),
        "revenue": float(data["Revenue"].sum()),
        "last_purchase": data["InvoiceDate"].max(),
    }

def monthly_sales(transactions: pd.DataFrame) -> pd.DataFrame:
    out = transactions.set_index("InvoiceDate").resample("MS")["Revenue"].sum().reset_index()
    return out.rename(columns={"InvoiceDate": "Month", "Revenue": "Revenue"})

def top_products(transactions: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (transactions.groupby("Description", as_index=False)
            .agg(quantity=("Quantity", "sum"), orders=("InvoiceNo", "nunique"), revenue=("Revenue", "sum"))
            .sort_values(["quantity", "orders"], ascending=False).head(n))

def top_customers(transactions: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return (transactions.groupby("CustomerID", as_index=False)
            .agg(orders=("InvoiceNo", "nunique"), revenue=("Revenue", "sum"), quantity=("Quantity", "sum"))
            .sort_values("revenue", ascending=False).head(n))
