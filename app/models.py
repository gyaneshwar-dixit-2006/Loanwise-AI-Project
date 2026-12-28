"""
LoanWise AI - SQLAlchemy ORM Models
"""
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship

from app.database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(150), unique=True, index=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), default="user", nullable=False)  # "user" or "admin"
    phone = Column(String(30), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    applications = relationship("LoanApplication", back_populates="applicant")


class LoanApplication(Base):
    __tablename__ = "loan_applications"

    id = Column(Integer, primary_key=True, index=True)
    application_id = Column(String(40), unique=True, index=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)

    # Financial & Applicant Inputs
    monthly_income = Column(Float, nullable=False)
    coapplicant_income = Column(Float, default=0.0)
    existing_debt = Column(Float, default=0.0)
    loan_amount = Column(Float, nullable=False)
    loan_tenure_months = Column(Integer, nullable=False)
    credit_score = Column(Integer, nullable=False)
    employment_type = Column(String(40), nullable=False)
    employment_years = Column(Float, default=1.0)
    education = Column(String(40), default="Graduate")
    property_area = Column(String(40), default="Urban")
    dependents = Column(Integer, default=0)

    # Derived Risk Metrics
    dti_ratio = Column(Float, nullable=False)
    income_to_loan_ratio = Column(Float, nullable=False)
    estimated_emi = Column(Float, nullable=False)

    # ML Prediction & XAI
    prediction = Column(String(20), nullable=False)  # Approved / Rejected
    approval_probability = Column(Float, nullable=False)
    risk_level = Column(String(20), nullable=False)  # Low / Medium / High
    risk_summary = Column(Text, nullable=False)
    model_used = Column(String(60), nullable=False)
    model_version = Column(String(30), nullable=False)
    shap_explanation_json = Column(Text, nullable=False)

    # Application Status Tracking
    status = Column(String(30), default="Evaluated", nullable=False)  # Evaluated / Under Review / Approved / Rejected
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    applicant = relationship("User", back_populates="applications")
