"""
Clean the Telco Customer Churn dataset, train and compare Logistic Regression
and Random Forest classifiers, save evaluation metrics, models, and Seaborn charts.
"""

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "telco_churn_raw.csv"
CLEAN_PATH = ROOT / "data" / "cleaned" / "telco_churn_cleaned.csv"
METRICS_PATH = ROOT / "outputs" / "metrics.json"
CHARTS_DIR = ROOT / "outputs" / "charts"
MODELS_DIR = ROOT / "models"

NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    raw_rows = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = raw_rows - len(df)

    # Convert TotalCharges from string (handles blank spaces like real Telco data)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip(), errors="coerce")
    missing_before = int(df.isna().sum().sum())

    df["TotalCharges"] = df["TotalCharges"].fillna((df["MonthlyCharges"] * df["tenure"]).round(2))
    df["PaymentMethod"] = df["PaymentMethod"].fillna(df["PaymentMethod"].mode()[0])
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

    missing_after = int(df.isna().sum().sum())
    audit = {
        "raw_rows": raw_rows,
        "cleaned_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "churn_rate_pct": round(float(df["ChurnFlag"].mean() * 100.0), 2),
    }
    return df, audit


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ]
    )


def evaluate_model(name: str, pipe: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, preds)
    return {
        "model": name,
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds)), 4),
        "recall": round(float(recall_score(y_test, preds)), 4),
        "f1": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
        "confusion_matrix": cm.tolist(),
    }


def generate_charts(df: pd.DataFrame, results: list[dict], top_drivers: pd.DataFrame) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Churn rate by Contract Type
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    order = ["Month-to-month", "One year", "Two year"]
    rates = df.groupby("Contract")["ChurnFlag"].mean().reindex(order) * 100
    sns.barplot(x=rates.index, y=rates.values, hue=rates.index, palette=["#ef4444", "#f59e0b", "#10b981"], legend=False, ax=ax)
    ax.set_title("Churn Rate by Contract Type", fontsize=13, fontweight="bold")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_xlabel("")
    for i, v in enumerate(rates.values):
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "01_churn_by_contract.png", dpi=150)
    plt.close()

    # 2. Tenure & Monthly Charges Distribution by Churn
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, palette={"No": "#10b981", "Yes": "#ef4444"}, ax=axes[0])
    axes[0].set_title("Tenure Distribution by Churn", fontweight="bold")
    axes[0].set_xlabel("Tenure (Months)")

    sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, palette={"No": "#10b981", "Yes": "#ef4444"}, ax=axes[1])
    axes[1].set_title("Monthly Charges Distribution by Churn", fontweight="bold")
    axes[1].set_xlabel("Monthly Charges ($)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "02_tenure_and_charges_by_churn.png", dpi=150)
    plt.close()

    # 3. Confusion Matrices Side-by-Side
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred No", "Pred Yes"],
            yticklabels=["Actual No", "Actual Yes"],
            ax=ax,
        )
        ax.set_title(f"{res['model']}\nAcc: {res['accuracy']:.3f} | Recall: {res['recall']:.3f}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "03_confusion_matrices.png", dpi=150)
    plt.close()

    # 4. Model Comparison Bar Chart
    comp_rows = []
    for r in results:
        for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
            comp_rows.append({"Model": r["model"], "Metric": m.upper(), "Score": r[m]})
    comp_df = pd.DataFrame(comp_rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=comp_df, x="Metric", y="Score", hue="Model", palette=["#2563eb", "#10b981"], ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Logistic Regression vs Random Forest", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "04_model_comparison.png", dpi=150)
    plt.close()

    # 5. Top Churn Drivers (Random Forest Feature Importance)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(data=top_drivers.head(10), x="importance", y="feature", hue="feature", palette="viridis", legend=False, ax=ax)
    ax.set_title("Top 10 Churn Drivers (Random Forest Importance)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Feature Importance")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "05_top_churn_drivers.png", dpi=150)
    plt.close()


def main() -> None:
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at {RAW_PATH}. Run generate_telco_data.py first.")

    raw_df = pd.read_csv(RAW_PATH)
    df, audit = clean_data(raw_df)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN_PATH, index=False)

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["ChurnFlag"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)

    lr_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )
    rf_pipe = Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=10,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    lr_metrics = evaluate_model("Logistic Regression", lr_pipe, X_test, y_test)
    rf_metrics = evaluate_model("Random Forest", rf_pipe, X_test, y_test)
    results = [lr_metrics, rf_metrics]

    # Extract Random Forest feature importances
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    top_drivers = (
        pd.DataFrame({"feature": [f.replace("num__", "").replace("cat__", "") for f in feature_names], "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(lr_pipe, MODELS_DIR / "logistic_regression.joblib")
    joblib.dump(rf_pipe, MODELS_DIR / "random_forest.joblib")

    payload = {
        "audit": audit,
        "models": results,
        "top_drivers": top_drivers.head(10).round(4).to_dict(orient="records"),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    generate_charts(df, results, top_drivers)
    print(f"Cleaned dataset saved: {CLEAN_PATH} ({len(df):,} rows)")
    print(f"Metrics saved:         {METRICS_PATH}")
    print(f"Charts saved in:       {CHARTS_DIR}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
