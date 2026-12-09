from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CLEAN_FILE, CATALOG_FILE, MODEL_FILE, REPORT_DIR
from src.analytics import get_customer_stats, monthly_sales, top_products, top_customers

st.set_page_config(page_title="SmartCart | Recommendation System", page_icon="🛒", layout="wide")

from src.trained_recommender import TrainedSmartCartRecommender

@st.cache_resource
def load_artifacts():
    if not MODEL_FILE.exists():
        return None, None, None

    model_bundle = joblib.load(MODEL_FILE)

    model = TrainedSmartCartRecommender(model_bundle)

    transactions = pd.read_csv(
        CLEAN_FILE,
        parse_dates=["InvoiceDate"]
    )

    catalog = pd.read_csv(CATALOG_FILE)

    return model, transactions, catalog

model, transactions, catalog = load_artifacts()

st.title("🛒 SmartCart")
st.caption("Hybrid Machine Learning-Based Personalized E-commerce Purchase Recommendation System")

if model is None:
    st.warning("Project data and model are not built yet.")
    st.code("python scripts/download_dataset.py\npython scripts/prepare_data.py\npython -m src.pipeline\nstreamlit run app/streamlit_app.py")
    st.stop()

page = st.sidebar.radio("Navigation", [
    "Customer selection",
    "Personalized recommendations",
    "Similar products",
    "Analytics dashboard",
    "New customer mode",
    "Model evaluation"
])

customers = sorted(transactions["CustomerID"].astype(str).unique())

if page == "Customer selection":
    st.header("Customer selection")
    customer = st.selectbox("Choose a customer", customers)
    data = transactions[transactions["CustomerID"].astype(str) == customer]
    stats = get_customer_stats(transactions, customer)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Orders", stats["orders"])
    c2.metric("Unique products", stats["products"])
    c3.metric("Items purchased", f'{stats["quantity"]:,.0f}')
    c4.metric("Total spend", f'£{stats["revenue"]:,.2f}')
    st.subheader("Purchase history")
    history = data.groupby(["StockCode", "Description"], as_index=False).agg(
        Quantity=("Quantity", "sum"), Orders=("InvoiceNo", "nunique"),
        LastPurchase=("InvoiceDate", "max")
    ).sort_values("LastPurchase", ascending=False)
    st.dataframe(history, use_container_width=True, hide_index=True)
    st.subheader("Recent transactions")
    st.dataframe(data.sort_values("InvoiceDate", ascending=False)[
        ["InvoiceNo", "InvoiceDate", "StockCode", "Description", "Quantity", "UnitPrice", "Revenue"]
    ].head(100), use_container_width=True, hide_index=True)

elif page == "Personalized recommendations":
    st.header("Personalized product recommendations")
    customer = st.selectbox("Select customer", customers, key="rec_customer")
    n = st.slider("Number of recommendations", 5, 20, 10)
    recs = model.recommend_for_customer(customer, n=n)
    st.caption("Products already purchased by this customer are excluded.")
    st.dataframe(recs, use_container_width=True, hide_index=True)
    if not recs.empty:
        st.download_button("Download recommendations CSV", recs.to_csv(index=False), "smartcart_recommendations.csv", "text/csv")

elif page == "Similar products":
    st.header("Find similar products")
    product_map = catalog.copy()
    product_map["label"] = product_map["StockCode"].astype(str) + " — " + product_map["Description"].astype(str).str.slice(0, 90)
    selected_label = st.selectbox("Choose a product", product_map["label"].tolist())
    selected_id = product_map.loc[product_map["label"] == selected_label, "StockCode"].iloc[0]
    n = st.slider("Number of similar products", 5, 20, 10, key="similar_n")
    similar = model.similar_products(selected_id, n=n)
    st.dataframe(similar, use_container_width=True, hide_index=True)

elif page == "Analytics dashboard":
    st.header("E-commerce analytics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Transactions", f'{transactions["InvoiceNo"].nunique():,}')
    c2.metric("Customers", f'{transactions["CustomerID"].nunique():,}')
    c3.metric("Products", f'{transactions["StockCode"].nunique():,}')
    monthly = monthly_sales(transactions)
    st.subheader("Monthly revenue")
    st.plotly_chart(px.line(monthly, x="Month", y="Revenue", markers=True), use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.subheader("Popular products")
        popular = top_products(transactions, 10)
        st.plotly_chart(px.bar(popular.sort_values("quantity"), x="quantity", y="Description", orientation="h"), use_container_width=True)
    with right:
        st.subheader("Top customers by revenue")
        active = top_customers(transactions, 10)
        st.dataframe(active, use_container_width=True, hide_index=True)
    country = transactions.groupby("Country", as_index=False)["Revenue"].sum().sort_values("Revenue", ascending=False).head(15)
    st.subheader("Revenue by country (top 15)")
    st.plotly_chart(px.bar(country, x="Country", y="Revenue"), use_container_width=True)

elif page == "New customer mode":
    st.header("New customer / cold-start recommendations")
    st.write("A visitor with no known purchase history receives popular products as a safe fallback.")
    st.info("This page uses historical popularity. It does not infer a real visitor's identity or track visitors.")
    st.dataframe(model.popular_products(10), use_container_width=True, hide_index=True)
    st.subheader("Optional anonymous demo session")
    if "demo_session" not in st.session_state:
        import uuid
        st.session_state.demo_session = "demo-" + uuid.uuid4().hex[:8]
        st.session_state.demo_cart = []
    st.caption(f"Temporary session ID: {st.session_state.demo_session}")
    choices = catalog["StockCode"].astype(str).tolist()
    picked = st.selectbox("Simulate viewing a product", choices, format_func=lambda p: f"{p} — {catalog.loc[catalog['StockCode'].astype(str)==p, 'Description'].iloc[0][:70]}")
    if st.button("Add simulated product to demo session"):
        st.session_state.demo_cart.append(picked)
        st.success("Added to this temporary demo session.")
    st.write("Simulated session products:", st.session_state.demo_cart)
    if st.session_state.demo_cart:
        seed = st.session_state.demo_cart[-1]
        st.write("Products similar to the last selected item:")
        st.dataframe(model.similar_products(seed, 10), use_container_width=True, hide_index=True)


elif page == "Model evaluation":
    import json

    st.header("Recommendation model evaluation")

    metrics_file = (
        ROOT / "data" / "processed" / "reports" / "final_metrics.json"
    )

    results_file = (
        ROOT / "data" / "processed" / "reports" / "final_test_results.csv"
    )

    if metrics_file.exists():

        with open(metrics_file, "r") as file:
            metrics = json.load(file)

        st.subheader("Final test performance")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Precision@10",
            f'{metrics["precision_at_10"]:.4f}'
        )

        c2.metric(
            "Recall@10",
            f'{metrics["recall_at_10"]:.4f}'
        )

        c3.metric(
            "F1@10",
            f'{metrics["f1_at_10"]:.4f}'
        )

        st.write("**Model:**", metrics["model"])
        st.write("**Similar customers (Top K):**", metrics["top_k"])
        st.write("**Recommendation count (Top N):**", metrics["top_n"])
        st.write("**Customers evaluated:**", metrics["customers_evaluated"])

        if results_file.exists():
            results = pd.read_csv(results_file)

            st.subheader("Customer-level evaluation results")
            st.dataframe(
                results,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download evaluation results",
                results.to_csv(index=False),
                "smartcart_test_results.csv",
                "text/csv"
            )

    else:
        st.warning("Final evaluation metrics not found. Run the model evaluation notebook first.")

