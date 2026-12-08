# Customer Churn Prediction

**Tech Stack:** Python · Pandas · scikit-learn · Seaborn · Matplotlib · Streamlit

**Live demo:** [customer-churn-prediction.streamlit.app](https://customer-churn-prediction-6ihdzmb9chx5vcpcjqg93k.streamlit.app/)

An end-to-end machine learning project that predicts customer churn on a ~7,000-customer Telco dataset, compares **Logistic Regression** and **Random Forest**, evaluates both with accuracy, precision, recall, F1, ROC-AUC, and confusion matrices, and surfaces the primary churn drivers (**contract type, tenure, and monthly charges**).

---

## Architecture & Data Flow

```text
scripts/generate_telco_data.py
        │  generates ~7,068 raw Telco rows (with blank TotalCharges, nulls & duplicates)
        ▼
data/raw/telco_churn_raw.csv
        │
        ▼
scripts/train_and_evaluate.py
        ├──► data/cleaned/telco_churn_cleaned.csv   (7,043 cleaned customers)
        ├──► models/logistic_regression.joblib      (trained sklearn Pipeline)
        ├──► models/random_forest.joblib            (trained sklearn Pipeline)
        ├──► outputs/metrics.json                   (accuracy, precision, recall, F1, ROC-AUC, CM)
        └──► outputs/charts/*.png                   (5 Seaborn evaluation & driver charts)
        │
        ▼
dashboard/app.py ──► Interactive Streamlit app (evaluation, drivers & live churn predictor)
```

---

## Why Each Folder & File Exists

| Path | Purpose | Why it is designed this way |
| :--- | :--- | :--- |
| `scripts/generate_telco_data.py` | Creates a reproducible Telco dataset (`SEED = 42`). | Mirrors the classic Telco schema and injects real-world issues (blank `TotalCharges` strings, nulls, duplicates) so data cleaning is demonstrable. |
| `scripts/train_and_evaluate.py` | Cleans data, trains Logistic Regression & Random Forest inside `scikit-learn` Pipelines, saves models, metrics, and Seaborn charts. | Wrapping preprocessing (`StandardScaler` + `OneHotEncoder`) inside `Pipeline` prevents data leakage and lets the live dashboard score raw customer inputs directly. |
| `models/*.joblib` | Serialized trained pipelines. | Allows `dashboard/app.py` to load models instantly without retraining on every page load. |
| `outputs/charts/*.png` | Static Seaborn charts (churn by contract, tenure/charges KDE, confusion matrices, model comparison, top 10 drivers). | Ready for GitHub README previews, slide decks, or reports. |
| `dashboard/app.py` | Interactive Streamlit web app with a live **Churn Risk Predictor**. | Makes the model interactive and deployable to Streamlit Community Cloud. |

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate data, train models, and create Seaborn charts
python scripts/generate_telco_data.py
python scripts/train_and_evaluate.py

# 4. Launch the interactive Streamlit app
streamlit run dashboard/app.py
```
