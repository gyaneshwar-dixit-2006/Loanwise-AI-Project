"""
LoanWise AI - Prediction, Credit Risk & Explainable AI (SHAP) Engine
"""
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from ml.train import ARTIFACTS_DIR, FEATURE_COLUMNS, train_and_evaluate

EMPLOYMENT_MAP = {"Unemployed": 0, "Self-Employed": 1, "Salaried": 2}
EDUCATION_MAP = {"Non-Graduate": 0, "Graduate": 1}
PROPERTY_MAP = {"Rural": 0, "Semiurban": 1, "Urban": 2}

FEATURE_LABELS = {
    "monthly_income": "Monthly Income",
    "coapplicant_income": "Co-applicant Income",
    "existing_debt": "Existing Monthly Debt",
    "loan_amount": "Requested Loan Amount",
    "loan_tenure_months": "Loan Tenure (Months)",
    "credit_score": "Credit Score",
    "employment_years": "Employment Tenure (Years)",
    "dependents": "Number of Dependents",
    "employment_type_encoded": "Employment Type",
    "education_encoded": "Education Level",
    "property_area_encoded": "Property Area",
    "dti_ratio": "Debt-to-Income (DTI) Ratio",
    "income_to_loan_ratio": "Income-to-Loan Ratio",
}


class LoanPredictor:
    def __init__(self) -> None:
        self.model = None
        self.scaler = None
        self.metadata: dict[str, Any] = {}
        self.explainer = None
        self._load_active_model()

    def _load_active_model(self) -> None:
        active_file = ARTIFACTS_DIR / "active_version.txt"
        if not active_file.exists():
            train_and_evaluate("v1.0.0")

        version = active_file.read_text(encoding="utf-8").strip()
        version_dir = ARTIFACTS_DIR / version
        if not (version_dir / "best_model.joblib").exists():
            train_and_evaluate(version)

        self.model = joblib.load(version_dir / "best_model.joblib")
        self.scaler = joblib.load(version_dir / "scaler.joblib")
        self.metadata = json.loads((version_dir / "metadata.json").read_text(encoding="utf-8"))

        # Initialize SHAP explainer
        try:
            self.explainer = shap.TreeExplainer(self.model)
        except Exception:
            self.explainer = None

    def reload(self) -> None:
        self._load_active_model()

    @staticmethod
    def build_features(payload: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, float]]:
        monthly_income = float(payload["monthly_income"])
        coapplicant_income = float(payload.get("coapplicant_income", 0.0))
        existing_debt = float(payload.get("existing_debt", 0.0))
        loan_amount = float(payload["loan_amount"])
        loan_tenure_months = int(payload["loan_tenure_months"])
        credit_score = float(payload["credit_score"])
        employment_years = float(payload.get("employment_years", 1.0))
        dependents = int(payload.get("dependents", 0))

        emp_enc = EMPLOYMENT_MAP.get(payload.get("employment_type", "Salaried"), 2)
        edu_enc = EDUCATION_MAP.get(payload.get("education", "Graduate"), 1)
        prop_enc = PROPERTY_MAP.get(payload.get("property_area", "Urban"), 2)

        total_income = max(monthly_income + coapplicant_income, 1.0)
        estimated_emi = loan_amount / max(loan_tenure_months, 1)
        dti_ratio = round((existing_debt + estimated_emi) / total_income, 4)
        income_to_loan_ratio = round((total_income * 12) / max(loan_amount, 1.0), 4)

        row = {
            "monthly_income": monthly_income,
            "coapplicant_income": coapplicant_income,
            "existing_debt": existing_debt,
            "loan_amount": loan_amount,
            "loan_tenure_months": loan_tenure_months,
            "credit_score": credit_score,
            "employment_years": employment_years,
            "dependents": dependents,
            "employment_type_encoded": emp_enc,
            "education_encoded": edu_enc,
            "property_area_encoded": prop_enc,
            "dti_ratio": dti_ratio,
            "income_to_loan_ratio": income_to_loan_ratio,
        }
        derived = {
            "total_income": round(total_income, 2),
            "estimated_emi": round(estimated_emi, 2),
            "dti_ratio": dti_ratio,
            "income_to_loan_ratio": income_to_loan_ratio,
        }
        return pd.DataFrame([row], columns=FEATURE_COLUMNS), derived

    @staticmethod
    def classify_risk(approval_prob: float, dti_ratio: float, credit_score: float) -> tuple[str, str]:
        if approval_prob >= 0.72 and dti_ratio <= 0.40 and credit_score >= 670:
            return "Low", "Strong financial profile with manageable debt obligations and healthy credit score."
        if approval_prob >= 0.45 and dti_ratio <= 0.55:
            return "Medium", "Moderate credit risk. Approval is possible, but debt-to-income or credit score could be improved."
        return "High", "High credit risk due to elevated debt burden, low approval probability, or weak credit history."

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        X_df, derived = self.build_features(payload)
        X_input = self.scaler.transform(X_df) if self.metadata.get("best_uses_scaler") else X_df

        prob = float(self.model.predict_proba(X_input)[0][1])
        approved = prob >= 0.50
        prediction_label = "Approved" if approved else "Rejected"

        risk_level, risk_summary = self.classify_risk(
            prob, derived["dti_ratio"], float(payload["credit_score"])
        )

        # SHAP Explainability
        shap_values_dict = {}
        if self.explainer is not None:
            raw_shap = self.explainer.shap_values(X_df)
            if isinstance(raw_shap, list):
                vals = raw_shap[1][0]
            elif getattr(raw_shap, "ndim", 0) == 3:
                vals = raw_shap[0, :, 1]
            else:
                vals = raw_shap[0]
            for idx, col in enumerate(FEATURE_COLUMNS):
                shap_values_dict[col] = round(float(vals[idx]), 4)
        else:
            # Fallback feature importance
            for col in FEATURE_COLUMNS:
                shap_values_dict[col] = 0.0

        sorted_factors = sorted(
            shap_values_dict.items(), key=lambda x: abs(x[1]), reverse=True
        )

        positive_factors = [
            {
                "feature": FEATURE_LABELS.get(k, k),
                "key": k,
                "impact": round(v, 4),
                "value": float(X_df[k].iloc[0]),
            }
            for k, v in sorted_factors
            if v > 0
        ][:5]

        negative_factors = [
            {
                "feature": FEATURE_LABELS.get(k, k),
                "key": k,
                "impact": round(v, 4),
                "value": float(X_df[k].iloc[0]),
            }
            for k, v in sorted_factors
            if v < 0
        ][:5]

        reasons = []
        if float(payload["credit_score"]) >= 700:
            reasons.append(f"Strong credit score ({int(payload['credit_score'])}) boosts eligibility.")
        elif float(payload["credit_score"]) < 620:
            reasons.append(f"Low credit score ({int(payload['credit_score'])}) increases default risk.")

        if derived["dti_ratio"] > 0.45:
            reasons.append(f"High Debt-to-Income ratio ({derived['dti_ratio']:.1%}) strains repayment capacity.")
        else:
            reasons.append(f"Healthy Debt-to-Income ratio ({derived['dti_ratio']:.1%}) supports repayment.")

        if derived["income_to_loan_ratio"] < 0.4:
            reasons.append("Requested loan amount is high relative to annual income.")

        return {
            "prediction": prediction_label,
            "approval_probability": round(prob, 4),
            "risk_level": risk_level,
            "risk_summary": risk_summary,
            "model_used": self.metadata.get("best_model_name", "XGBoost"),
            "model_version": self.metadata.get("version", "v1.0.0"),
            "derived_metrics": derived,
            "shap_values": [
                {"feature": FEATURE_LABELS.get(k, k), "key": k, "impact": round(v, 4)}
                for k, v in sorted_factors[:8]
            ],
            "positive_factors": positive_factors,
            "negative_factors": negative_factors,
            "reasons": reasons,
        }


predictor = LoanPredictor()
