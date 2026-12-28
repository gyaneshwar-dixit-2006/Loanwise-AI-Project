"""
LoanWise AI - FastAPI REST API & Web Server
"""
import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from app.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_admin,
    verify_password,
)
from app.config import settings
from app.database import Base, engine, get_db
from app.models import LoanApplication, User
from app.pdf_report import generate_application_pdf
from app.schemas import (
    LoanApplicationCreate,
    LoanApplicationOut,
    StatusUpdate,
    TokenOut,
    UserLogin,
    UserOut,
    UserProfileUpdate,
    UserRegister,
    WhatIfRequest,
)
from ml.monitoring import compute_data_drift, list_model_versions
from ml.predictor import predictor
from ml.train import train_and_evaluate

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-Powered Loan Eligibility, Credit Risk Assessment, Explainable AI (SHAP), What-If Simulator & MLOps Monitoring API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _serialize_application(record: LoanApplication) -> dict:
    return {
        "id": record.id,
        "application_id": record.application_id,
        "user_id": record.user_id,
        "monthly_income": record.monthly_income,
        "coapplicant_income": record.coapplicant_income,
        "existing_debt": record.existing_debt,
        "loan_amount": record.loan_amount,
        "loan_tenure_months": record.loan_tenure_months,
        "credit_score": record.credit_score,
        "employment_type": record.employment_type,
        "employment_years": record.employment_years,
        "education": record.education,
        "property_area": record.property_area,
        "dependents": record.dependents,
        "dti_ratio": record.dti_ratio,
        "income_to_loan_ratio": record.income_to_loan_ratio,
        "estimated_emi": record.estimated_emi,
        "prediction": record.prediction,
        "approval_probability": record.approval_probability,
        "risk_level": record.risk_level,
        "risk_summary": record.risk_summary,
        "model_used": record.model_used,
        "model_version": record.model_version,
        "shap_explanation": json.loads(record.shap_explanation_json),
        "status": record.status,
        "created_at": record.created_at,
    }


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "LoanWise AI API is running. Visit /docs for Swagger UI."}


@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "model_version": predictor.metadata.get("version"),
        "best_model": predictor.metadata.get("best_model_name"),
    }


# ==================== 1. USER MANAGEMENT ====================

@app.post("/api/auth/register", response_model=TokenOut, status_code=status.HTTP_201_CREATED, tags=["Auth"])
def register(payload: UserRegister, db: Session = Depends(get_db)):
    existing = db.query(User).filter(User.email == payload.email).first()
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")

    user = User(
        full_name=payload.full_name,
        email=payload.email,
        hashed_password=hash_password(payload.password),
        phone=payload.phone,
        role=payload.role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = create_access_token({"sub": str(user.id), "role": user.role})
    return {"access_token": token, "token_type": "bearer", "user": user}


@app.post("/api/auth/login", response_model=TokenOut, tags=["Auth"])
def login(payload: UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_access_token({"sub": str(user.id), "role": user.role})
    return {"access_token": token, "token_type": "bearer", "user": user}


@app.get("/api/users/me", response_model=UserOut, tags=["Users"])
def get_profile(current_user: User = Depends(get_current_user)):
    return current_user


@app.put("/api/users/me", response_model=UserOut, tags=["Users"])
def update_profile(
    payload: UserProfileUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if payload.full_name is not None:
        current_user.full_name = payload.full_name
    if payload.phone is not None:
        current_user.phone = payload.phone
    db.commit()
    db.refresh(current_user)
    return current_user


# ==================== 2. LOAN APPLICATION & PREDICTION ====================

@app.post("/api/applications", response_model=LoanApplicationOut, status_code=201, tags=["Applications"])
def create_application(
    payload: LoanApplicationCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    result = predictor.predict(payload.model_dump())
    app_id = f"LW-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"

    xai_payload = {
        "shap_values": result["shap_values"],
        "positive_factors": result["positive_factors"],
        "negative_factors": result["negative_factors"],
        "reasons": result["reasons"],
    }

    record = LoanApplication(
        application_id=app_id,
        user_id=current_user.id,
        monthly_income=payload.monthly_income,
        coapplicant_income=payload.coapplicant_income,
        existing_debt=payload.existing_debt,
        loan_amount=payload.loan_amount,
        loan_tenure_months=payload.loan_tenure_months,
        credit_score=payload.credit_score,
        employment_type=payload.employment_type,
        employment_years=payload.employment_years,
        education=payload.education,
        property_area=payload.property_area,
        dependents=payload.dependents,
        dti_ratio=result["derived_metrics"]["dti_ratio"],
        income_to_loan_ratio=result["derived_metrics"]["income_to_loan_ratio"],
        estimated_emi=result["derived_metrics"]["estimated_emi"],
        prediction=result["prediction"],
        approval_probability=result["approval_probability"],
        risk_level=result["risk_level"],
        risk_summary=result["risk_summary"],
        model_used=result["model_used"],
        model_version=result["model_version"],
        shap_explanation_json=json.dumps(xai_payload),
        status="Evaluated",
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _serialize_application(record)


@app.get("/api/applications", response_model=list[LoanApplicationOut], tags=["Applications"])
def list_applications(
    search: Optional[str] = Query(default=None),
    risk_level: Optional[str] = Query(default=None),
    prediction: Optional[str] = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(LoanApplication)
    if current_user.role != "admin":
        query = query.filter(LoanApplication.user_id == current_user.id)

    if search:
        query = query.filter(LoanApplication.application_id.ilike(f"%{search}%"))
    if risk_level:
        query = query.filter(LoanApplication.risk_level == risk_level)
    if prediction:
        query = query.filter(LoanApplication.prediction == prediction)

    records = query.order_by(LoanApplication.created_at.desc()).all()
    return [_serialize_application(r) for r in records]


@app.get("/api/applications/{application_id}", response_model=LoanApplicationOut, tags=["Applications"])
def get_application(
    application_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = db.query(LoanApplication).filter(LoanApplication.application_id == application_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Application not found")
    if current_user.role != "admin" and record.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized to view this application")
    return _serialize_application(record)


@app.patch("/api/applications/{application_id}/status", response_model=LoanApplicationOut, tags=["Applications"])
def update_application_status(
    application_id: str,
    payload: StatusUpdate,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
):
    record = db.query(LoanApplication).filter(LoanApplication.application_id == application_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Application not found")
    record.status = payload.status
    db.commit()
    db.refresh(record)
    return _serialize_application(record)


@app.delete("/api/applications/{application_id}", status_code=204, tags=["Applications"])
def delete_application(
    application_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = db.query(LoanApplication).filter(LoanApplication.application_id == application_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Application not found")
    if current_user.role != "admin" and record.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")
    db.delete(record)
    db.commit()
    return Response(status_code=204)


# ==================== 3. WHAT-IF SIMULATOR ====================

@app.post("/api/simulator/what-if", tags=["What-If Simulator"])
def run_what_if_simulation(
    payload: WhatIfRequest,
    current_user: User = Depends(get_current_user),
):
    return predictor.predict(payload.model_dump())


# ==================== 4. EXPORT (CSV & PDF) ====================

@app.get("/api/applications/{application_id}/pdf", tags=["Exports"])
def download_pdf_report(
    application_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    record = db.query(LoanApplication).filter(LoanApplication.application_id == application_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Application not found")
    if current_user.role != "admin" and record.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Not authorized")

    applicant = db.query(User).filter(User.id == record.user_id).first()
    pdf_bytes = generate_application_pdf(record, applicant.full_name if applicant else "Applicant")
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={application_id}_report.pdf"},
    )


@app.get("/api/export/csv", tags=["Exports"])
def export_applications_csv(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(LoanApplication)
    if current_user.role != "admin":
        query = query.filter(LoanApplication.user_id == current_user.id)
    records = query.order_by(LoanApplication.created_at.desc()).all()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Application ID", "Monthly Income", "Loan Amount", "Tenure (Mo)",
        "Credit Score", "DTI Ratio", "Prediction", "Probability", "Risk Level", "Status", "Created At"
    ])
    for r in records:
        writer.writerow([
            r.application_id, r.monthly_income, r.loan_amount, r.loan_tenure_months,
            r.credit_score, r.dti_ratio, r.prediction, r.approval_probability,
            r.risk_level, r.status, r.created_at.isoformat()
        ])
    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=loanwise_applications.csv"},
    )


# ==================== 5. DASHBOARD ANALYTICS & MLOPS ====================

@app.get("/api/analytics/summary", tags=["Analytics"])
def analytics_summary(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(LoanApplication)
    if current_user.role != "admin":
        query = query.filter(LoanApplication.user_id == current_user.id)
    records = query.all()

    total = len(records)
    approved = sum(1 for r in records if r.prediction == "Approved")
    rejected = total - approved
    risk_dist = {
        "Low": sum(1 for r in records if r.risk_level == "Low"),
        "Medium": sum(1 for r in records if r.risk_level == "Medium"),
        "High": sum(1 for r in records if r.risk_level == "High"),
    }
    avg_prob = round(sum(r.approval_probability for r in records) / total, 4) if total else 0.0

    return {
        "total_applications": total,
        "approved_count": approved,
        "rejected_count": rejected,
        "approval_rate": round(approved / total, 4) if total else 0.0,
        "average_probability": avg_prob,
        "risk_distribution": risk_dist,
    }


@app.get("/api/ml/models", tags=["MLOps"])
def get_model_comparison():
    return {
        "active_version": predictor.metadata.get("version"),
        "best_model": predictor.metadata.get("best_model_name"),
        "trained_at": predictor.metadata.get("trained_at"),
        "comparison": predictor.metadata.get("model_comparison", []),
        "versions": list_model_versions(),
    }


@app.post("/api/ml/retrain", tags=["MLOps"])
def retrain_models(
    version: str = Query(default="v1.0.1"),
    admin_user: User = Depends(require_admin),
):
    meta = train_and_evaluate(version=version)
    predictor.reload()
    return {"message": f"Retrained and activated {version}", "best_model": meta["best_model_name"]}


@app.get("/api/ml/drift", tags=["MLOps"])
def get_data_drift(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    records = db.query(LoanApplication).order_by(LoanApplication.created_at.desc()).limit(200).all()
    recent_dicts = [
        {
            "monthly_income": r.monthly_income,
            "existing_debt": r.existing_debt,
            "loan_amount": r.loan_amount,
            "credit_score": r.credit_score,
            "dti_ratio": r.dti_ratio,
            "income_to_loan_ratio": r.income_to_loan_ratio,
        }
        for r in records
    ]
    baseline = predictor.metadata.get("baseline_stats", {})
    return compute_data_drift(recent_dicts, baseline)
