# SmartCart – Exact execution order

Run every command from the repository root (the folder containing README.md).

1. Create and activate a Python 3.11 virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Download data: `python scripts/download_dataset.py`
4. Prepare and inspect cleaned data: `python scripts/prepare_data.py`
5. Build and save recommender: `python -m src.pipeline`
6. Launch dashboard: `streamlit run app/streamlit_app.py`
7. In a second terminal, evaluate models: `python scripts/evaluate_models.py`
8. Refresh the Streamlit Model evaluation page.
9. Capture genuine screenshots in `screenshots/`.
10. Review README, add your own project/report details, then push to GitHub.

If a command fails, stop at that step and resolve the error before continuing. Do not skip ahead.
