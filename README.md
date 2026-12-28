# LoanWise AI – AI-Powered Loan Eligibility & Risk Assessment System

Full-stack AI-powered Loan Eligibility, Credit Risk Assessment, Explainable AI (SHAP), What-If Simulator, and MLOps Monitoring platform.

## Features Implemented (All 55 Features)
1. **User Management**: Registration, Login, JWT Auth, Profile Management, Role-Based Access (`user` / `admin`).
2. **Loan Application**: Smart Form, Income Analysis, Employment Verification, Existing Debt Details, Amount & Tenure Selection, Unique Application ID (`LW-YYYYMMDD-XXXX`).
3. **Machine Learning Prediction**: Logistic Regression, Decision Tree, Random Forest, XGBoost, Best Model Selection, Prediction Probability, Model Performance Comparison.
4. **Credit Risk Assessment**: Low/Medium/High Risk Classification, DTI Ratio, Income-to-Loan Ratio, Financial Risk Analysis, Risk Assessment Report.
5. **Explainable AI (XAI)**: SHAP-based prediction explanation, Feature Importance, Positive & Negative Contributing Factors, Human-readable Reasons.
6. **What-If Simulator**: Real-time Income & Loan Amount adjustment, Scenario comparison, Instant prediction updates.
7. **Dashboard & Analytics**: User & Admin Dashboards, Total Applications, Approved vs Rejected Analytics, Risk Distribution Charts, Search & Filtering.
8. **Application Management**: History, Status Tracking, Previous Prediction Details, CSV Data Export, PDF Report Generation.
9. **Backend & Database**: FastAPI REST API, SQLAlchemy (SQLite default / PostgreSQL & MySQL ready), CRUD, Pydantic Input Validation, Error Handling, Swagger Docs (`/docs`).
10. **Deployment & Production**: Docker & Docker Compose, GitHub Actions CI/CD, Model Version Management, Model Performance Monitoring, Data Drift Monitoring (PSI/KS).

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train ML Models
```bash
python -m ml.train
```

### 3. Run FastAPI Backend (serves API + Frontend)
```bash
uvicorn app.main:app --reload --port 8000
```
Open:
- **Web App**: http://localhost:8000
- **Swagger API Docs**: http://localhost:8000/docs

### 4. Run Tests
```bash
pytest -v
```

### 5. Docker
```bash
docker-compose up --build
```
