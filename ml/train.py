"""
LoanWise AI - ML Training Pipeline
Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost,
compares performance, selects the best model, and saves versioned artifacts.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
FEATURE_COLUMNS = [
    "monthly_income",
    "coapplicant_income",
    "existing_debt",
    "loan_amount",
    "loan_tenure_months",
    "credit_score",
    "employment_years",
    "dependents",
    "employment_type_encoded",  # 0: Unemployed/Other, 1: Self-Employed, 2: Salaried
    "education_encoded",        # 0: Non-Graduate, 1: Graduate
    "property_area_encoded",    # 0: Rural, 1: Semiurban, 2: Urban
    "dti_ratio",
    "income_to_loan_ratio",
]


def generate_synthetic_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate realistic loan application dataset for training and drift baseline."""
    rng = np.random.default_rng(seed)

    monthly_income = rng.lognormal(mean=10.6, sigma=0.55, size=n_samples).clip(1500, 35000)
    coapplicant_income = np.where(
        rng.random(n_samples) < 0.45,
        rng.lognormal(mean=9.8, sigma=0.5, size=n_samples).clip(0, 20000),
        0.0,
    )
    existing_debt = (monthly_income * rng.uniform(0.0, 0.55, size=n_samples)).round(2)
    loan_amount = rng.uniform(5000, 250000, size=n_samples).round(2)
    loan_tenure_months = rng.choice([12, 24, 36, 48, 60, 84, 120, 180, 240], size=n_samples)
    credit_score = rng.normal(loc=680, scale=75, size=n_samples).clip(300, 850).round(0)
    employment_years = rng.exponential(scale=5.0, size=n_samples).clip(0, 35).round(1)
    dependents = rng.choice([0, 1, 2, 3, 4], size=n_samples, p=[0.35, 0.25, 0.22, 0.12, 0.06])
    employment_type_encoded = rng.choice([0, 1, 2], size=n_samples, p=[0.08, 0.27, 0.65])
    education_encoded = rng.choice([0, 1], size=n_samples, p=[0.22, 0.78])
    property_area_encoded = rng.choice([0, 1, 2], size=n_samples, p=[0.25, 0.40, 0.35])

    total_income = monthly_income + coapplicant_income
    estimated_emi = loan_amount / np.maximum(loan_tenure_months, 1)
    dti_ratio = ((existing_debt + estimated_emi) / np.maximum(total_income, 1.0)).round(4)
    income_to_loan_ratio = ((total_income * 12) / np.maximum(loan_amount, 1.0)).round(4)

    # Underlying approval logic with realistic noise
    score = (
        0.015 * (credit_score - 620)
        - 3.2 * (dti_ratio - 0.38)
        + 0.45 * np.log1p(income_to_loan_ratio)
        + 0.35 * employment_type_encoded
        + 0.08 * np.minimum(employment_years, 10)
        + 0.25 * education_encoded
        - 0.12 * dependents
        + rng.normal(0, 0.65, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-score))
    approved = (prob >= 0.5).astype(int)

    return pd.DataFrame(
        {
            "monthly_income": monthly_income.round(2),
            "coapplicant_income": coapplicant_income.round(2),
            "existing_debt": existing_debt,
            "loan_amount": loan_amount,
            "loan_tenure_months": loan_tenure_months,
            "credit_score": credit_score,
            "employment_years": employment_years,
            "dependents": dependents,
            "employment_type_encoded": employment_type_encoded,
            "education_encoded": education_encoded,
            "property_area_encoded": property_area_encoded,
            "dti_ratio": dti_ratio,
            "income_to_loan_ratio": income_to_loan_ratio,
            "approved": approved,
        }
    )


def train_and_evaluate(version: str = "v1.0.0") -> dict:
    """Train 4 models, compare metrics, persist best model and baseline stats."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_dataset()
    X = df[FEATURE_COLUMNS]
    y = df["approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=7, min_samples_leaf=10, random_state=42),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=150, max_depth=10, min_samples_leaf=5, random_state=42
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=42,
            ),
            False,
        ),
    }

    comparison = []
    best_name = None
    best_auc = -1.0
    best_model = None
    best_uses_scaler = False

    for name, (model, uses_scaler) in models.items():
        X_tr = X_train_scaled if uses_scaler else X_train
        X_te = X_test_scaled if uses_scaler else X_test

        model.fit(X_tr, y_train)
        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        metrics = {
            "model_name": name,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        }
        comparison.append(metrics)

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = name
            best_model = model
            best_uses_scaler = uses_scaler

    # Save versioned model artifacts
    version_dir = ARTIFACTS_DIR / version
    version_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, version_dir / "best_model.joblib")
    joblib.dump(scaler, version_dir / "scaler.joblib")

    # Save baseline feature statistics for Data Drift monitoring
    baseline_stats = {}
    for col in FEATURE_COLUMNS:
        series = X_train[col]
        baseline_stats[col] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std() or 1.0), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "q25": round(float(series.quantile(0.25)), 4),
            "q50": round(float(series.quantile(0.50)), 4),
            "q75": round(float(series.quantile(0.75)), 4),
        }

    metadata = {
        "version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "best_model_name": best_name,
        "best_uses_scaler": best_uses_scaler,
        "feature_columns": FEATURE_COLUMNS,
        "dataset_size": len(df),
        "approval_rate": round(float(y.mean()), 4),
        "model_comparison": comparison,
        "baseline_stats": baseline_stats,
    }

    with open(version_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(ARTIFACTS_DIR / "active_version.txt", "w", encoding="utf-8") as f:
        f.write(version)

    return metadata


if __name__ == "__main__":
    meta = train_and_evaluate()
    print(f"Trained {meta['version']} | Best Model: {meta['best_model_name']}")
    for m in meta["model_comparison"]:
        print(m)
