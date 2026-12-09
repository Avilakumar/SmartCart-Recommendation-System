from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.config import HYBRID_WEIGHTS

class SmartCartRecommender:
    def __init__(self, transactions: pd.DataFrame, catalog: pd.DataFrame):
        self.transactions = transactions.copy()
        self.catalog = catalog.copy().reset_index(drop=True)
        self.product_ids = self.catalog["StockCode"].astype(str).tolist()
        self.product_to_idx = {p: i for i, p in enumerate(self.product_ids)}
        self.customer_ids = sorted(self.transactions["CustomerID"].astype(str).unique())
        self.customer_to_idx = {c: i for i, c in enumerate(self.customer_ids)}
        self._build_popularity()
        self._build_content_model()
        self._build_collaborative_model()

    def _build_popularity(self):
        counts = self.transactions.groupby("StockCode").agg(
            invoice_count=("InvoiceNo", "nunique"),
            quantity=("Quantity", "sum"),
            customer_count=("CustomerID", "nunique")
        )
        counts["popularity_score"] = (
            np.log1p(counts["invoice_count"]) * 0.7 +
            np.log1p(counts["quantity"].clip(lower=0)) * 0.2 +
            np.log1p(counts["customer_count"]) * 0.1
        )
        max_score = counts["popularity_score"].max()
        counts["popularity_score"] = counts["popularity_score"] / max_score if max_score else 0
        self.popularity = counts["popularity_score"].to_dict()

    def _build_content_model(self):
        descriptions = self.catalog["Description"].fillna("").astype(str).tolist()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
        try:
            self.tfidf = self.vectorizer.fit_transform(descriptions)
            self.content_similarity = cosine_similarity(self.tfidf, dense_output=True)
        except ValueError:
            # Handles unusual datasets where every product description is blank.
            self.tfidf = None
            self.content_similarity = np.eye(len(descriptions), dtype=float)

    def _build_collaborative_model(self):
        grouped = self.transactions.groupby(["CustomerID", "StockCode"])["Quantity"].sum().reset_index()
        rows, cols, values = [], [], []
        for r in grouped.itertuples(index=False):
            c = self.customer_to_idx.get(str(r.CustomerID))
            p = self.product_to_idx.get(str(r.StockCode))
            if c is not None and p is not None:
                rows.append(c); cols.append(p); values.append(float(np.log1p(max(r.Quantity, 0))))
        self.user_item = csr_matrix((values, (rows, cols)),
                                    shape=(len(self.customer_ids), len(self.product_ids)))
        item_user = self.user_item.T.tocsr()
        self.item_similarity = cosine_similarity(item_user, dense_output=True)

    def _catalog_row(self, product_id):
        row = self.catalog[self.catalog["StockCode"].astype(str) == str(product_id)]
        if row.empty:
            return None
        return row.iloc[0]

    def _format_results(self, scores, exclude=None, n=10, reason="Recommended"):
        exclude = set(map(str, exclude or []))
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        rows = []
        for pid, score in ranked:
            if str(pid) in exclude:
                continue
            product = self._catalog_row(pid)
            if product is None:
                continue
            rows.append({
                "StockCode": str(pid),
                "Description": str(product["Description"]),
                "Score": float(score),
                "Reason": reason,
                "AveragePrice": float(product.get("average_price", 0) or 0),
            })
            if len(rows) >= n:
                break
        return pd.DataFrame(rows, columns=["StockCode", "Description", "Score", "Reason", "AveragePrice"])

    def popular_products(self, n=10):
        return self._format_results(self.popularity, n=n, reason="Popular across customers")

    def similar_products(self, product_id, n=10):
        idx = self.product_to_idx.get(str(product_id))
        if idx is None:
            return pd.DataFrame(columns=["StockCode", "Description", "Score", "Reason", "AveragePrice"])
        scores = {p: float(self.content_similarity[idx, j]) for j, p in enumerate(self.product_ids)}
        return self._format_results(scores, exclude=[product_id], n=n, reason="Similar product description")

    def similar_customers(self, customer_id, n=10):
        idx = self.customer_to_idx.get(str(customer_id))
        if idx is None:
            return pd.DataFrame(columns=["CustomerID", "Similarity"])
        sims = cosine_similarity(self.user_item[idx], self.user_item).ravel()
        order = np.argsort(sims)[::-1]
        rows = []
        for j in order:
            cid = self.customer_ids[j]
            if cid == str(customer_id) or sims[j] <= 0:
                continue
            rows.append({"CustomerID": cid, "Similarity": float(sims[j])})
            if len(rows) >= n:
                break
        return pd.DataFrame(rows)

    def _content_scores_for_customer(self, customer_id):
        history = self.transactions[self.transactions["CustomerID"].astype(str) == str(customer_id)]
        profile = np.zeros(len(self.product_ids), dtype=float)
        for pid, qty in history.groupby("StockCode")["Quantity"].sum().items():
            idx = self.product_to_idx.get(str(pid))
            if idx is not None:
                profile[idx] += np.log1p(max(float(qty), 0))
        scores = profile @ self.content_similarity
        max_val = float(scores.max()) if scores.size else 0.0
        if max_val <= 0:
            return {}
        scores = scores / max_val
        return {pid: float(scores[j]) for j, pid in enumerate(self.product_ids)}

    def _collaborative_scores_for_customer(self, customer_id):
        idx = self.customer_to_idx.get(str(customer_id))
        if idx is None:
            return {}
        user_vector = self.user_item[idx]
        scores = np.asarray(user_vector @ self.item_similarity).ravel()
        max_val = scores.max() if scores.size else 0
        if max_val:
            scores = scores / max_val
        return {p: float(scores[j]) for j, p in enumerate(self.product_ids)}

    def recommend_for_customer(self, customer_id, n=10, weights=None):
        customer_id = str(customer_id)
        history = self.transactions[self.transactions["CustomerID"].astype(str) == customer_id]
        if history.empty:
            return self.popular_products(n)
        purchased = set(history["StockCode"].astype(str))
        content = self._content_scores_for_customer(customer_id)
        collab = self._collaborative_scores_for_customer(customer_id)
        weights = weights or HYBRID_WEIGHTS
        combined = {}
        for pid in self.product_ids:
            combined[pid] = (
                weights["popularity"] * float(self.popularity.get(pid, 0)) +
                weights["content"] * float(content.get(pid, 0)) +
                weights["collaborative"] * float(collab.get(pid, 0))
            )
        return self._format_results(combined, exclude=purchased, n=n, reason="Hybrid: popularity + content + collaborative")

    def model_recommendations(self, customer_id, model="hybrid", n=10):
        customer_id = str(customer_id)
        history = self.transactions[self.transactions["CustomerID"].astype(str) == customer_id]
        if history.empty:
            return self.popular_products(n)
        purchased = set(history["StockCode"].astype(str))
        if model == "popularity":
            scores = self.popularity
            reason = "Popularity baseline"
        elif model == "content":
            scores = self._content_scores_for_customer(customer_id)
            reason = "Content-based"
        elif model == "collaborative":
            scores = self._collaborative_scores_for_customer(customer_id)
            reason = "Collaborative filtering"
        else:
            return self.recommend_for_customer(customer_id, n=n)
        return self._format_results(scores, exclude=purchased, n=n, reason=reason)
