"""
LoanWise AI - Pydantic Schemas for Input Validation & API Responses
"""
from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, EmailStr, Field


class UserRegister(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=6, max_length=100)
    phone: Optional[str] = Field(default=None, max_length=30)
    role: Literal["user", "admin"] = "user"


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserProfileUpdate(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    phone: Optional[str] = Field(default=None, max_length=30)


class UserOut(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    role: str
    phone: Optional[str]
    created_at: datetime

    class Config:
        from_attributes = True


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class LoanApplicationCreate(BaseModel):
    monthly_income: float = Field(..., gt=0, description="Applicant monthly income")
    coapplicant_income: float = Field(default=0.0, ge=0)
    existing_debt: float = Field(default=0.0, ge=0)
    loan_amount: float = Field(..., gt=0, description="Requested loan amount")
    loan_tenure_months: int = Field(..., ge=6, le=360)
    credit_score: int = Field(..., ge=300, le=850)
    employment_type: Literal["Salaried", "Self-Employed", "Unemployed"] = "Salaried"
    employment_years: float = Field(default=2.0, ge=0, le=50)
    education: Literal["Graduate", "Non-Graduate"] = "Graduate"
    property_area: Literal["Urban", "Semiurban", "Rural"] = "Urban"
    dependents: int = Field(default=0, ge=0, le=10)


class WhatIfRequest(LoanApplicationCreate):
    pass


class StatusUpdate(BaseModel):
    status: Literal["Evaluated", "Under Review", "Approved", "Rejected"]


class LoanApplicationOut(BaseModel):
    id: int
    application_id: str
    user_id: int
    monthly_income: float
    coapplicant_income: float
    existing_debt: float
    loan_amount: float
    loan_tenure_months: int
    credit_score: int
    employment_type: str
    employment_years: float
    education: str
    property_area: str
    dependents: int
    dti_ratio: float
    income_to_loan_ratio: float
    estimated_emi: float
    prediction: str
    approval_probability: float
    risk_level: str
    risk_summary: str
    model_used: str
    model_version: str
    shap_explanation: dict[str, Any]
    status: str
    created_at: datetime
