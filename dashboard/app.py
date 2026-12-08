"""
Interactive Customer Churn Prediction Dashboard (Streamlit).
Run with: streamlit run dashboard/app.py
"""

import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data" / "cleaned" / "telco_churn_cleaned.csv"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
CHARTS_DIR = ROOT / "outputs" / "charts"
MODELS_DIR = ROOT / "models"


@st.cache_data
def load_assets():
    df = pd.read_csv(CLEAN_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return df, metrics


@st.cache_resource
def load_models():
    return {
        "Logistic Regression": joblib.load(MODELS_DIR / "logistic_regression.joblib"),
        "Random Forest": joblib.load(MODELS_DIR / "random_forest.joblib"),
    }


def main() -> None:
    st.title("Customer Churn Prediction — Telco Dataset")
    st.caption("Logistic Regression vs Random Forest · Evaluation Metrics, Churn Drivers & Live Predictor")

    if not CLEAN_PATH.exists() or not METRICS_PATH.exists():
        st.error("Run `python scripts/generate_telco_data.py` and `python scripts/train_and_evaluate.py` first.")
        return

    df, metrics = load_assets()
    models = load_models()
    audit = metrics["audit"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers Analysed", f"{audit['cleaned_rows']:,}")
    k2.metric("Overall Churn Rate", f"{audit['churn_rate_pct']:.1f}%")
    k3.metric("Logistic Regression ROC-AUC", f"{metrics['models'][0]['roc_auc']:.3f}")
    k4.metric("Random Forest ROC-AUC", f"{metrics['models'][1]['roc_auc']:.3f}")

    tab1, tab2, tab3 = st.tabs(["Model Evaluation", "Churn Drivers", "Live Churn Predictor"])

    with tab1:
        st.subheader("Logistic Regression vs Random Forest")
        comp_df = pd.DataFrame(
            [
                {
                    "Model": m["model"],
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1 Score": m["f1"],
                    "ROC-AUC": m["roc_auc"],
                }
                for m in metrics["models"]
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(CHARTS_DIR / "04_model_comparison.png"), use_container_width=True)
        with c2:
            st.image(str(CHARTS_DIR / "03_confusion_matrices.png"), use_container_width=True)

    with tab2:
        st.subheader("Key Churn Drivers: Contract Type, Tenure & Monthly Charges")
        c1, c2 = st.columns(2)
        with c1:
            st.image(str(CHARTS_DIR / "01_churn_by_contract.png"), use_container_width=True)
        with c2:
            st.image(str(CHARTS_DIR / "05_top_churn_drivers.png"), use_container_width=True)
        st.image(str(CHARTS_DIR / "02_tenure_and_charges_by_churn.png"), use_container_width=True)

    with tab3:
        st.subheader("Predict Churn Risk for a Customer")
        model_choice = st.selectbox("Model", list(models.keys()))
        col1, col2, col3 = st.columns(3)
        with col1:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            tenure = st.slider("Tenure (Months)", 1, 72, 12)
            monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 75.0, step=1.0)
        with col2:
            internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        with col3:
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

        sample = pd.DataFrame(
            [
                {
                    "gender": "Female",
                    "SeniorCitizen": senior,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": tenure,
                    "InternetService": internet,
                    "OnlineSecurity": security,
                    "TechSupport": tech_support,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly,
                    "TotalCharges": round(monthly * tenure, 2),
                }
            ]
        )
        prob = float(models[model_choice].predict_proba(sample)[0, 1]) * 100.0
        st.metric("Predicted Churn Probability", f"{prob:.1f}%")
        if prob >= 50.0:
            st.error("High churn risk — consider offering an annual contract discount or proactive support.")
        else:
            st.success("Low churn risk — customer profile looks stable.")


if __name__ == "__main__":
    main()
