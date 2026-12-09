# 🛒 SmartCart
### Personalized E-commerce Recommendation System

<p align="center">
  <strong>An intelligent product recommendation engine powered by Machine Learning, Collaborative Filtering and Content-Based Similarity.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Status-Working-success?style=for-the-badge" alt="Status"/>
</p>

---

## 📌 Project Overview

**SmartCart** is an end-to-end machine learning project that analyzes historical e-commerce transactions and generates personalized product recommendations.

The system uses customer purchasing behaviour, product descriptions and historical transaction patterns to identify relevant products for individual customers.

It combines user-based collaborative filtering, TF-IDF content similarity and popularity-based recommendations within an interactive Streamlit application.

The project demonstrates the complete machine learning lifecycle:

- Data collection and preprocessing
- Exploratory Data Analysis (EDA)
- Feature engineering
- Recommendation model development
- Model validation and evaluation
- Model persistence
- Interactive application development

## ✨ Key Features

| Feature | Description |
|---|---|
| 👤 Customer Selection | Explore individual customer profiles and purchase history |
| 🎯 Personalized Recommendations | Generate personalized product recommendations |
| 🔍 Similar Products | Discover products using TF-IDF and cosine similarity |
| 📊 Analytics Dashboard | Explore sales, customers, products and country-level revenue |
| 🆕 New Customer Mode | Provide popularity-based recommendations for cold-start users |
| 📈 Model Evaluation | Display final Precision@10, Recall@10 and F1@10 |
| 📥 CSV Export | Download recommendation results |
| 🛍️ Demo Session | Simulate anonymous product-selection activity |

## 🖥️ Application Screenshots

The following screenshots showcase the key features and interactive capabilities of SmartCart. Each section highlights a different part of the recommendation system, from customer analysis to model evaluation.

### 1. 👤 Customer Selection

Allows users to select a customer and explore their purchasing behaviour. Displays customer information, purchase statistics and historical transactions.

![Customer Selection](screenshots/01_customer_selection.png)

### 2. 🎯 Personalized Recommendations

Generates personalised product recommendations using user-based collaborative filtering. Recommendations are ranked using the purchasing patterns of similar customers.

![Personalized Recommendations](screenshots/02_personalized_recommendations.png)

### 3. 🔍 Similar Products

Helps users discover products related to a selected item. Uses TF-IDF vectorization and cosine similarity to compare product descriptions.

![Similar Products](screenshots/03_similar_products.png)

### 4. 📊 Analytics Dashboard

Provides an overview of historical e-commerce sales and customer activity. Visualises revenue trends, popular products and country-level sales performance.

![Analytics Dashboard](screenshots/04_analytics_dashboard.png)

### 5. 🆕 New Customer Mode

Demonstrates recommendations for customers without an existing purchase history. Uses popularity-based recommendations to address the cold-start problem.

![New Customer Mode](screenshots/05_new_customer_mode.png)

### 6. 📈 Model Evaluation

Presents the final recommendation model's performance using Precision@10, Recall@10 and F1@10. Also provides customer-level evaluation results.

![Model Evaluation](screenshots/06_model_evaluation.png)

### 7. 🗂️ Project Structure

Shows the organised project architecture and separation of application code, datasets, notebooks, models and supporting scripts.

![Project Structure](screenshots/07_project_structure.png)

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Recommendation Algorithms | Collaborative Filtering, Content-Based Filtering |
| Text Processing | TF-IDF |
| Similarity Calculation | Cosine Similarity |
| Scientific Computing | SciPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Model Persistence | Joblib |
| Development Environment | VS Code, Jupyter Notebook |

## 🏗️ System Architecture

The following diagram illustrates the SmartCart recommendation workflow.

```mermaid
flowchart TD
    A["🗂️ UCI Online Retail Dataset"]
    B["Data Cleaning & Preprocessing"]
    C["Exploratory Data Analysis"]
    D["Feature Engineering"]
    E["Customer-Product Interaction Matrix"]
    F["User-Based Collaborative Filtering"]
    G["TF-IDF Product Description Model"]
    H["Popularity-Based Recommendation"]
    I["Recommendation Engine"]
    J["Model Evaluation"]
    K["Joblib Model Persistence"]
    L["Streamlit Application"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    D --> G
    D --> H
    F --> I
    G --> I
    H --> I
    I --> J
    I --> K
    K --> L
    J --> L
```

## 🧠 Recommendation Methodology

### 1. User-Based Collaborative Filtering

Collaborative filtering identifies customers with similar purchasing behaviour.

**Implementation workflow:**

1. Construct a customer-product interaction matrix.
2. Represent customer purchasing behaviour using product quantities.
3. Calculate customer-to-customer cosine similarity.
4. Identify the most similar customers.
5. Calculate weighted product recommendation scores.
6. Exclude products already purchased by the selected customer.
7. Return the highest-ranked products.

The recommendation score is calculated using the weighted purchase interactions of similar customers.

### 2. Content-Based Filtering

SmartCart uses TF-IDF (Term Frequency–Inverse Document Frequency) to represent product descriptions numerically.

Cosine similarity measures the similarity between product descriptions.

**Implementation:**

- TF-IDF vectorization
- Unigrams and bigrams
- English stop-word removal
- Cosine similarity
- Ranking of similar products

Products with zero description similarity are excluded from the results.

### 3. Popularity-Based Recommendations

Popularity-based recommendations use historical purchase activity to identify frequently purchased products.

This approach provides a fallback for new customers without an existing purchase history.

### 4. Recommendation Strategy

The application integrates personalized recommendations, product-description similarity and popularity-based fallback functionality.

The final evaluated collaborative-filtering model and the content-based product similarity component are documented separately to distinguish their implementations.

---

## 📊 Dataset Information

**Dataset:** UCI Online Retail

**Source:** [UCI Machine Learning Repository – Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)

The dataset contains historical transactions from a UK-based online retailer between December 2010 and December 2011.

### Processed Dataset Statistics

| Metric | Value |
|---|---:|
| Clean Transactions | 392,692 |
| Unique Customers | 4,338 |
| Unique Products | 3,665 |
| Countries | 37 |

### Data Processing

The preprocessing pipeline includes:

- Removal of cancelled invoices
- Handling of missing Customer IDs
- Removal of invalid quantities
- Removal of invalid unit prices
- Duplicate transaction handling
- Date conversion and validation
- Revenue calculation
- Product catalogue creation

The project uses valid customer-linked positive-quantity purchases for personalized recommendation modelling.

---

## 📈 Model Evaluation

The final user-based collaborative-filtering model was evaluated using a held-out test dataset.

### Final Test Performance

| Evaluation Metric | Score |
|---|---:|
| 🎯 Precision@10 | **0.0637** |
| 📌 Recall@10 | **0.0806** |
| ⚖️ F1@10 | **0.0546** |

### Model Configuration

| Parameter | Value |
|---|---|
| Recommendation Algorithm | User-Based Collaborative Filtering |
| Top N Recommendations | 10 |
| Top K Similar Customers | 100 |
| Customers Evaluated | 4,247 |

### Evaluation Methodology

The dataset was divided into training, validation and test interactions.

- Training interactions were used to build the recommendation model.
- Validation interactions were used to tune the number of similar customers.
- The final test dataset was kept separate for final evaluation.
- The product interaction split was performed independently for each eligible customer.

The selected Top K value was 100 based on the highest validation F1@10 among the tested configurations.

**Important:** The evaluation uses a random per-customer product holdout, not a chronological or temporal evaluation. The results should therefore be interpreted in the context of this experimental split.

---

## 📂 Project Structure

SmartCart follows a modular project structure that separates data, machine learning workflows, application code, reports and supporting resources.

```text
SmartCart-Recommendation-System/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   │   └── Online Retail.xlsx
│   │
│   └── processed/
│       ├── features/
│       │   ├── customer_product_interactions.csv
│       │   ├── customer_similarity.csv
│       │   ├── interaction_matrix.csv
│       │   └── sample_recommendations.csv
│       │
│       ├── reports/
│       │   ├── final_metrics.json
│       │   └── final_test_results.csv
│       │
│       ├── clean_transactions.csv
│       └── product_catalog.csv
│
├── models/
│   └── smartcart_model.joblib
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_recommendation_model.ipynb
│   └── README.md
│
├── reports/
│   └── data_quality_summary.json
│
├── screenshots/
│   ├── 01_customer_selection.png
│   ├── 02_personalized_recommendations.png
│   ├── 03_similar_products.png
│   ├── 04_analytics_dashboard.png
│   ├── 05_new_customer_mode.png
│   ├── 06_model_evaluation.png
│   └── 07_project_structure.png
│
├── scripts/
│   ├── download_dataset.py
│   ├── evaluate_models.py
│   └── prepare_data.py
│
├── src/
│   ├── __init__.py
│   ├── analytics.py
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── pipeline.py
│   ├── preprocessing.py
│   ├── recommender.py
│   └── trained_recommender.py
│
├── .env.example
├── .gitignore
├── EXECUTION_ORDER.md
├── README.md
└── requirements.txt
```

### Folder Responsibilities

| Directory | Purpose |
|---|---|
| `app/` | Streamlit user interface |
| `data/raw/` | Original dataset |
| `data/processed/` | Cleaned data and generated features |
| `models/` | Saved recommendation model |
| `notebooks/` | EDA, feature engineering and model development |
| `reports/` | Data quality and analysis reports |
| `screenshots/` | Application screenshots |
| `scripts/` | Dataset download, preparation and evaluation scripts |
| `src/` | Core recommendation and data-processing modules |

*Note: `.venv/`, `__pycache__/` and generated data/model files are excluded from Git where configured in `.gitignore`. The structure above shows your local project, not necessarily every file that will appear in the GitHub repository.*

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11
- Git
- VS Code (recommended)
- Internet connection for obtaining the dataset

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/SmartCart-Recommendation-System.git

cd SmartCart-Recommendation-System
```

### 2. Create a Virtual Environment

**macOS / Linux**

```bash
python3.11 -m venv .venv

source .venv/bin/activate
```

**Windows**

```powershell
py -3.11 -m venv .venv

.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Download the Dataset

Download the Online Retail dataset from:

[UCI Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail)

Place the Excel file inside:

```text
data/raw/Online Retail.xlsx
```

### 5. Prepare the Dataset

Run the preprocessing script:

```bash
python scripts/prepare_data.py
```

This generates the cleaned transaction data and product catalogue.

### 6. Train and Save the Recommendation Model

Open the following notebook:

```text
notebooks/03_recommendation_model.ipynb
```

Execute the notebook cells in order to reproduce the training, validation, evaluation and model-saving workflow.

The trained model is saved as:

```text
models