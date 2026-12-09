# SmartCart – Execution Order

Run all commands from the project root directory.

1. Create a Python 3.11 virtual environment.

2. Activate the virtual environment.

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies.

   ```bash
   pip install -r requirements.txt
   ```

4. Download the dataset.

   ```bash
   python scripts/download_dataset.py
   ```

5. Prepare the dataset.

   ```bash
   python scripts/prepare_data.py
   ```

6. Build and save the recommendation model.

   ```bash
   python -m src.pipeline
   ```

7. Evaluate recommendation models.

   ```bash
   python scripts/evaluate_models.py
   ```

8. Launch the Streamlit application.

   ```bash
   streamlit run app/streamlit_app.py
   ```

9. Verify all six application sections.

10. Review the README and project screenshots.

11. Commit and push changes to GitHub.

   ```bash
   git add .
   git commit -m "Update SmartCart project"
   git push
   ```