"""
LoanWise AI - End-to-End API & ML Test Suite
"""
import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check():
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["best_model"] in [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]


def test_auth_and_loan_workflow():
    # 1. Register user
    reg_res = client.post(
        "/api/auth/register",
        json={
            "full_name": "Test User",
            "email": "testuser_lw@example.com",
            "password": "password123",
            "role": "user",
        },
    )
    if reg_res.status_code == 400:
        login_res = client.post(
            "/api/auth/login",
            json={"email": "testuser_lw@example.com", "password": "password123"},
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
    else:
        assert reg_res.status_code == 201
        token = reg_res.json()["access_token"]

    headers = {"Authorization": f"Bearer {token}"}

    # 2. Submit loan application
    app_res = client.post(
        "/api/applications",
        headers=headers,
        json={
            "monthly_income": 8500,
            "coapplicant_income": 2000,
            "existing_debt": 500,
            "loan_amount": 40000,
            "loan_tenure_months": 60,
            "credit_score": 760,
            "employment_type": "Salaried",
            "employment_years": 5,
            "education": "Graduate",
            "property_area": "Urban",
            "dependents": 1,
        },
    )
    assert app_res.status_code == 201
    app_data = app_res.json()
    assert app_data["application_id"].startswith("LW-")
    assert app_data["prediction"] in ["Approved", "Rejected"]
    assert "shap_values" in app_data["shap_explanation"]

    # 3. What-If Simulator
    sim_res = client.post(
        "/api/simulator/what-if",
        headers=headers,
        json={
            "monthly_income": 12000,
            "loan_amount": 30000,
            "loan_tenure_months": 48,
            "credit_score": 780,
        },
    )
    assert sim_res.status_code == 200
    assert "approval_probability" in sim_res.json()

    # 4. Analytics & MLOps
    assert client.get("/api/analytics/summary", headers=headers).status_code == 200
    assert client.get("/api/ml/models").status_code == 200
    assert client.get("/api/ml/drift", headers=headers).status_code == 200

    # 5. PDF & CSV Export
    pdf_res = client.get(f"/api/applications/{app_data['application_id']}/pdf", headers=headers)
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert client.get("/api/export/csv", headers=headers).status_code == 200
