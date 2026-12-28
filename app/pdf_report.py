"""
LoanWise AI - PDF Risk Assessment Report Generator
"""
import io
import json
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.models import LoanApplication


def generate_application_pdf(app_record: LoanApplication, applicant_name: str) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("LoanWise AI - Loan Eligibility & Risk Assessment Report", styles["Title"]))
    elements.append(Spacer(1, 12))

    summary_data = [
        ["Application ID", app_record.application_id, "Applicant", applicant_name],
        ["Prediction", app_record.prediction, "Approval Probability", f"{app_record.approval_probability * 100:.1f}%"],
        ["Credit Risk Level", app_record.risk_level, "Status", app_record.status],
        ["Model Used", f"{app_record.model_used} ({app_record.model_version})", "Date", app_record.created_at.strftime("%Y-%m-%d %H:%M")],
    ]
    t1 = Table(summary_data, colWidths=[110, 145, 115, 140])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2ff")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#eef2ff")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t1)
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Financial & Risk Metrics", styles["Heading2"]))
    fin_data = [
        ["Monthly Income", f"${app_record.monthly_income:,.2f}", "Co-applicant Income", f"${app_record.coapplicant_income:,.2f}"],
        ["Existing Debt", f"${app_record.existing_debt:,.2f}", "Loan Amount", f"${app_record.loan_amount:,.2f}"],
        ["Tenure", f"{app_record.loan_tenure_months} months", "Credit Score", str(app_record.credit_score)],
        ["DTI Ratio", f"{app_record.dti_ratio * 100:.1f}%", "Income-to-Loan Ratio", f"{app_record.income_to_loan_ratio:.2f}x"],
        ["Estimated EMI", f"${app_record.estimated_emi:,.2f}/mo", "Employment", f"{app_record.employment_type} ({app_record.employment_years} yrs)"],
    ]
    t2 = Table(fin_data, colWidths=[115, 140, 115, 140])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f8fafc")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    elements.append(t2)
    elements.append(Spacer(1, 14))

    elements.append(Paragraph("Risk Summary", styles["Heading2"]))
    elements.append(Paragraph(app_record.risk_summary, styles["BodyText"]))
    elements.append(Spacer(1, 10))

    xai = json.loads(app_record.shap_explanation_json)
    reasons = xai.get("reasons", [])
    if reasons:
        elements.append(Paragraph("Key Decision Factors (Explainable AI)", styles["Heading2"]))
        for r in reasons:
            elements.append(Paragraph(f"• {r}", styles["BodyText"]))

    doc.build(elements)
    buffer.seek(0)
    return buffer.read()
