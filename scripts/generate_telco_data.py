"""
Generate a realistic ~7,043-row Telco Customer Churn dataset.
Mirrors the classic Telco schema and injects realistic churn drivers
(Month-to-month contracts, short tenure, high monthly charges) plus
minor data quality issues (blank TotalCharges, a few duplicates) for cleaning.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_CUSTOMERS = 7043
DUPLICATES = 25

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "telco_churn_raw.csv"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    rng = np.random.default_rng(SEED)
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)

    gender = rng.choice(["Male", "Female"], size=N_CUSTOMERS)
    senior = rng.choice([0, 1], size=N_CUSTOMERS, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=N_CUSTOMERS, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=N_CUSTOMERS, p=[0.30, 0.70])

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=N_CUSTOMERS,
        p=[0.55, 0.21, 0.24],
    )

    # Tenure correlates strongly with contract length
    tenure = np.where(
        contract == "Two year",
        rng.integers(24, 73, size=N_CUSTOMERS),
        np.where(
            contract == "One year",
            rng.integers(10, 60, size=N_CUSTOMERS),
            rng.integers(1, 36, size=N_CUSTOMERS),
        ),
    )

    internet = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=N_CUSTOMERS,
        p=[0.44, 0.34, 0.22],
    )
    tech_support = np.where(
        internet == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=N_CUSTOMERS, p=[0.37, 0.63]),
    )
    online_security = np.where(
        internet == "No",
        "No internet service",
        rng.choice(["Yes", "No"], size=N_CUSTOMERS, p=[0.36, 0.64]),
    )
    paperless = rng.choice(["Yes", "No"], size=N_CUSTOMERS, p=[0.59, 0.41])
    payment = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=N_CUSTOMERS,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # Monthly charges driven by internet type + add-ons
    base_charge = np.where(
        internet == "Fiber optic",
        rng.normal(86, 14, size=N_CUSTOMERS),
        np.where(
            internet == "DSL",
            rng.normal(56, 12, size=N_CUSTOMERS),
            rng.normal(22, 4, size=N_CUSTOMERS),
        ),
    )
    monthly_charges = np.clip(base_charge, 18.25, 118.75).round(2)
    total_charges = (monthly_charges * tenure + rng.normal(0, 25, size=N_CUSTOMERS)).clip(18.0).round(2)

    # Churn probability driven mainly by contract type, tenure, and monthly charges
    logit = (
        -1.15
        + np.where(contract == "Month-to-month", 1.35, np.where(contract == "One year", -0.25, -1.25))
        - 0.042 * tenure
        + 0.022 * (monthly_charges - 60.0)
        + np.where(internet == "Fiber optic", 0.40, 0.0)
        + np.where(payment == "Electronic check", 0.35, 0.0)
        + np.where(tech_support == "No", 0.25, 0.0)
        + 0.20 * senior
        + rng.normal(0, 0.35, size=N_CUSTOMERS)
    )
    churn_prob = sigmoid(logit)
    churn = np.where(rng.random(N_CUSTOMERS) < churn_prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": [f"TELCO-{10000 + i}" for i in range(N_CUSTOMERS)],
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "TechSupport": tech_support,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges.astype(str),
            "Churn": churn,
        }
    )

    # Inject classic Telco data issue: blank strings in TotalCharges + a few nulls & duplicates
    blank_idx = rng.choice(df.index, size=15, replace=False)
    df.loc[blank_idx, "TotalCharges"] = " "
    null_idx = rng.choice(df.index, size=20, replace=False)
    df.loc[null_idx, "PaymentMethod"] = np.nan

    dup_idx = rng.choice(df.index, size=DUPLICATES, replace=False)
    df = pd.concat([df, df.loc[dup_idx]], ignore_index=True)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    df.to_csv(RAW_PATH, index=False)
    churn_rate = (df["Churn"] == "Yes").mean() * 100
    print(f"Generated raw Telco dataset: {RAW_PATH} ({len(df):,} rows, churn rate: {churn_rate:.1f}%)")


if __name__ == "__main__":
    main()
