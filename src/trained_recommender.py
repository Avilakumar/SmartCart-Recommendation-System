
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TrainedSmartCartRecommender:

    def __init__(self, model_bundle):

        self.train_data = model_bundle["train_data"]
        self.customer_similarity = model_bundle["customer_similarity"]
        self.catalog = model_bundle["products"].copy()

        self.top_k = model_bundle.get("top_k", 100)
        self.top_n = model_bundle.get("top_n", 10)

        self.train_data.index = self.train_data.index.astype(str)
        self.customer_similarity.index = (
            self.customer_similarity.index.astype(str)
        )
        self.customer_similarity.columns = (
            self.customer_similarity.columns.astype(str)
        )

        self.train_data.columns = self.train_data.columns.astype(str)

        self.catalog["StockCode"] = self.catalog["StockCode"].astype(str)

        self.product_map = (
            self.catalog.drop_duplicates("StockCode")
            .set_index("StockCode")
        )
        # Build TF-IDF product description model

        descriptions = (
        self.catalog["Description"]
        .fillna("")
        .astype(str)
        )
        self.vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1
        )
        self.product_tfidf = self.vectorizer.fit_transform(descriptions)

        self.product_similarity = cosine_similarity(
            self.product_tfidf,
            dense_output=True
        )

        print("TF-IDF product similarity model initialized!")

    def recommend_for_customer(self, customer_id, n=10):

        customer_id = str(customer_id)

        if customer_id not in self.train_data.index:
            return self.popular_products(n)

        similarities = self.customer_similarity[customer_id]

        similarities = similarities.drop(customer_id, errors="ignore")

        top_customers = similarities.nlargest(self.top_k)

        neighbour_matrix = self.train_data.loc[top_customers.index]

        scores = neighbour_matrix.T.dot(top_customers)

        purchased = self.train_data.loc[customer_id]

        scores = scores[purchased == 0]

        recommendations = scores.sort_values(
            ascending=False
        ).head(n)

        return self._format_results(
            recommendations,
            reason="User-based collaborative filtering"
        )

    def popular_products(self, n=10):

        popularity = self.train_data.clip(lower=0).sum(axis=0)

        popularity = popularity.sort_values(
            ascending=False
        ).head(n)

        return self._format_results(
            popularity,
            reason="Popular products fallback"
        )

    

    def similar_products(self, product_id, n=10):

        product_id = str(product_id)

        matches = self.catalog.index[
            self.catalog["StockCode"].astype(str) == product_id
        ]

        if len(matches) == 0:
            return pd.DataFrame(
                columns=[
                    "StockCode", "Description",
                    "Score", "Reason", "AveragePrice"
                ]
            )

        product_idx = matches[0]

        # Calculate similarity scores FIRST
        scores = pd.Series(
            self.product_similarity[product_idx],
            index=self.catalog["StockCode"].astype(str)
        )

        # Exclude selected product
        scores = scores[scores.index != product_id]

        # Remove zero-similarity products
        scores = scores[scores > 0]

        # Sort and select top recommendations
        scores = scores.sort_values(ascending=False).head(n)

        return self._format_results(
            scores,
            reason="TF-IDF content-based similarity"
        )

    def _format_results(self, scores, reason):

        rows = []

        for product_id, score in scores.items():

            product_id = str(product_id)

            if product_id not in self.product_map.index:
                continue

            product = self.product_map.loc[product_id]

            average_price = product.get("average_price", 0)

            rows.append({
                "StockCode": product_id,
                "Description": str(product["Description"]),
                "Score": float(score),
                "Reason": reason,
                "AveragePrice": float(average_price)
                    if pd.notna(average_price) else 0
            })

        return pd.DataFrame(
            rows,
            columns=[
                "StockCode", "Description",
                "Score", "Reason", "AveragePrice"
            ]
        )
