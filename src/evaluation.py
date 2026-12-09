import numpy as np
import pandas as pd
from collections import defaultdict
from src.recommender import SmartCartRecommender

def precision_at_k(recommended, relevant, k=10):
    rec = list(recommended)[:k]
    return sum(x in relevant for x in rec) / k

def recall_at_k(recommended, relevant, k=10):
    if not relevant:
        return 0.0
    rec = list(recommended)[:k]
    return sum(x in relevant for x in rec) / len(relevant)

def average_precision_at_k(recommended, relevant, k=10):
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, item in enumerate(list(recommended)[:k], start=1):
        if item in relevant:
            hits += 1
            total += hits / i
    return total / min(len(relevant), k)

def ndcg_at_k(recommended, relevant, k=10):
    rec = list(recommended)[:k]
    dcg = sum((1 / np.log2(i + 2)) for i, item in enumerate(rec) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg else 0.0

def temporal_holdout(transactions):
    data = transactions.sort_values("InvoiceDate").copy()
    train_parts, test_parts = [], []
    for _, group in data.groupby("CustomerID"):
        invoices = sorted(group["InvoiceDate"].dropna().unique())
        if len(invoices) < 2:
            train_parts.append(group)
            continue
        cutoff = invoices[-1]
        train_parts.append(group[group["InvoiceDate"] < cutoff])
        test_parts.append(group[group["InvoiceDate"] == cutoff])
    train = pd.concat(train_parts, ignore_index=True) if train_parts else data.iloc[0:0]
    test = pd.concat(test_parts, ignore_index=True) if test_parts else data.iloc[0:0]
    return train, test

def evaluate_recommender(transactions, catalog, k=10, max_customers=300):
    train, test = temporal_holdout(transactions)
    if train.empty or test.empty:
        raise ValueError("Not enough repeated customer purchase dates for temporal evaluation.")
    # Build the catalogue from training transactions only to avoid exposing
    # held-out products/descriptions to the model during evaluation.
    from src.preprocessing import build_product_catalog
    train_catalog = build_product_catalog(train)
    model = SmartCartRecommender(train, train_catalog)
    relevant = test.groupby("CustomerID")["StockCode"].apply(lambda s: set(map(str, s))).to_dict()
    eligible = [c for c, items in relevant.items()
                if str(c) in model.customer_to_idx and len(items) > 0]
    eligible = eligible[:max_customers]
    rows = []
    for method in ("popularity", "content", "collaborative", "hybrid"):
        metric_values = defaultdict(list)
        for customer in eligible:
            recs = model.model_recommendations(customer, model=method, n=k)
            recommended = recs["StockCode"].astype(str).tolist()
            truth = relevant[customer]
            metric_values["Precision@10"].append(precision_at_k(recommended, truth, k))
            metric_values["Recall@10"].append(recall_at_k(recommended, truth, k))
            metric_values["MAP@10"].append(average_precision_at_k(recommended, truth, k))
            metric_values["NDCG@10"].append(ndcg_at_k(recommended, truth, k))
        row = {"Model": method, "EvaluatedCustomers": len(eligible)}
        row.update({metric: float(np.mean(vals)) if vals else 0.0 for metric, vals in metric_values.items()})
        rows.append(row)
    return pd.DataFrame(rows)
