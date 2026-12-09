# 📓 SmartCart – Jupyter Notebooks

This folder contains the Jupyter notebooks used to explore the Online Retail dataset, engineer customer-product features and develop the recommendation model.

The notebooks provide a step-by-step explanation of the machine learning workflow behind SmartCart.

## 📂 Notebook Overview

### 1. Exploratory Data Analysis (EDA)

**File:** `01_exploratory_data_analysis.ipynb`

Explores the historical e-commerce transaction dataset to understand customer purchasing behaviour and sales patterns.

**Key activities:**
- Load and inspect the cleaned transaction data
- Analyse transaction and customer statistics
- Identify top-selling products
- Explore revenue by country
- Analyse top customers
- Visualise important sales patterns

### 2. Feature Engineering

**File:** `02_feature_engineering.ipynb`

Transforms transaction records into structured features required by the recommendation system.

**Key activities:**
- Build customer-product interactions
- Aggregate purchase quantities
- Generate the customer-product interaction matrix
- Calculate customer similarity using cosine similarity
- Generate sample recommendations
- Save processed feature files

### 3. Recommendation Model Development

**File:** `03_recommendation_model.ipynb`

Develops and evaluates the user-based collaborative-filtering recommendation model.

**Key activities:**
- Prepare training, validation and test interactions
- Calculate customer similarity
- Generate personalised product recommendations
- Tune the number of similar customers (Top K)
- Evaluate Precision@10, Recall@10 and F1@10
- Save the final trained model using Joblib

## ▶️ Execution Order

Run the notebooks in the following order:

1. `01_exploratory_data_analysis.ipynb`
2. `02_feature_engineering.ipynb`
3. `03_recommendation_model.ipynb`

Execute the notebook cells sequentially to reproduce the analysis and model-development workflow.

## 📊 Final Model Performance

The final user-based collaborative-filtering model achieved the following test results:

| Metric | Score |
|---|---:|
| Precision@10 | **0.0637** |
| Recall@10 | **0.0806** |
| F1@10 | **0.0546** |

The model was evaluated on 4,247 customers using a random per-customer product holdout.

## 📁 Generated Outputs

The notebooks generate or use the following project artefacts:

- Customer-product interaction data
- Customer similarity matrix
- Interaction matrix
- Sample recommendations
- Final evaluation results
- Trained recommendation model

Refer to the main [SmartCart README](../README.md) for the complete project overview, architecture, setup instructions and application screenshots.

---

**Project:** SmartCart – Personalized E-commerce Recommendation System  
**Tools:** Python, Pandas, NumPy, Scikit-learn, Jupyter Notebook