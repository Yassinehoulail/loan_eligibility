"""Simple, explicit project-policy eligibility rules.

These criteria are chosen for this learning project. They are not a real
bank's official lending policy or a real loan offer.
"""

from __future__ import annotations

import math


BANK_NAME = "Project policy"
PRODUCT_NAME = "Personal loan"
LOAN_TYPES = (
    {"id": "personal", "label": "Personal loan"},
    {"id": "auto", "label": "Auto loan"},
    {"id": "education", "label": "Education loan"},
    {"id": "medical", "label": "Medical loan"},
    {"id": "small_business", "label": "Small business loan"},
)
LOAN_TYPE_LABELS = {item["id"]: item["label"] for item in LOAN_TYPES}
POLICY_NAME = "Simple project policy"
POLICY_VERSION = "project-policy-1.0"
ANNUAL_RATE = 0.12
MIN_AGE = 18
MIN_AMOUNT = 2000.0
MAX_AMOUNT = 100000.0
MIN_MONTHS = 6
MAX_MONTHS = 60
MAX_DEBT_RATIO = 0.40

REQUIRED_DOCUMENTS = (
    {"id": "identity_recto", "label": "Moroccan CIN — recto", "description": "Front side of the national identity card"},
    {"id": "identity_verso", "label": "Moroccan CIN — verso", "description": "Back side of the national identity card"},
    {"id": "income_proof", "label": "Proof of income", "description": "Payslip, salary certificate, pension notice, or other income proof"},
    {"id": "bank_statement", "label": "Bank statement", "description": "One PDF containing recent account activity"},
)


def normalize_employment(value: str) -> str:
    return value


def required_document_specs(application: dict) -> list[dict]:
    return list(REQUIRED_DOCUMENTS)


def evaluate_eligibility(
    application: dict,
    documents: dict,
    annual_rate: float = ANNUAL_RATE,
) -> dict:
    """Return a structured result; RAG may explain it but may not change it."""
    required_ids = {spec["id"] for spec in REQUIRED_DOCUMENTS}
    missing_documents = required_ids - set(documents.keys())
    if missing_documents:
        labels = {spec["id"]: spec["label"] for spec in REQUIRED_DOCUMENTS}
        return _result(
            "Manual review required",
            [f"Missing required document: {labels[doc_id]}" for doc_id in sorted(missing_documents)],
            {"required_document_ids": sorted(required_ids)},
        )

    parsed, error = _parse_application(application)
    if error:
        return _result("Manual review required", [error], {"required_document_ids": sorted(required_ids)})

    age, income, expenses, existing_payments, amount, months = parsed
    product_name = LOAN_TYPE_LABELS.get(application.get("loan_type", "personal"), PRODUCT_NAME)

    if age < MIN_AGE:
        return _result(
            "Refused under project policy",
            [f"The applicant must be at least {MIN_AGE} years old."],
            {"required_document_ids": sorted(required_ids)},
            product=product_name,
        )
    if not MIN_AMOUNT <= amount <= MAX_AMOUNT:
        return _result(
            "Refused under project policy",
            [f"The requested amount must be between {MIN_AMOUNT:.0f} and {MAX_AMOUNT:.0f} MAD."],
            {"required_document_ids": sorted(required_ids)},
        )
    if not MIN_MONTHS <= months <= MAX_MONTHS:
        return _result(
            "Refused under project policy",
            [f"The repayment period must be between {MIN_MONTHS} and {MAX_MONTHS} months."],
            {"required_document_ids": sorted(required_ids)},
        )

    monthly_rate = annual_rate / 12
    if monthly_rate == 0:
        estimated_payment = amount / months
    else:
        estimated_payment = amount * monthly_rate / (1 - (1 + monthly_rate) ** -months)

    debt_ratio = (existing_payments + estimated_payment) / income
    remaining_income = income - expenses - existing_payments - estimated_payment
    reasons = [
        f"Estimated monthly payment: {estimated_payment:.2f} MAD at a {annual_rate:.1%} annual rate.",
        f"Existing payments plus the estimated payment are {debt_ratio:.1%} of monthly income.",
        f"Estimated income remaining after expenses and payments: {remaining_income:.2f} MAD.",
    ]

    if debt_ratio > MAX_DEBT_RATIO:
        reasons.append("The payment ratio is above the project's 40% maximum.")
        return _result("Refused under project policy", reasons, _calculation_details(estimated_payment, debt_ratio, remaining_income, required_ids), product=product_name)
    if remaining_income < 0:
        reasons.append("Income does not cover expenses and loan payments.")
        return _result("Refused under project policy", reasons, _calculation_details(estimated_payment, debt_ratio, remaining_income, required_ids), product=product_name)

    reasons.append("The application meets all project-policy rules.")
    return _result("Approved under project policy", reasons, _calculation_details(estimated_payment, debt_ratio, remaining_income, required_ids), product=product_name)


def _parse_application(application: dict) -> tuple[tuple | None, str | None]:
    required_fields = (
        "age",
        "monthly_income",
        "monthly_expenses",
        "existing_loan_payments",
        "requested_amount",
        "repayment_months",
    )
    if any(field not in application for field in required_fields):
        return None, "Some application information is missing."

    try:
        age = int(application["age"])
        income = float(application["monthly_income"])
        expenses = float(application["monthly_expenses"])
        existing_payments = float(application["existing_loan_payments"])
        amount = float(application["requested_amount"])
        months = int(application["repayment_months"])
    except (TypeError, ValueError):
        return None, "Some application information is invalid."

    numbers = (income, expenses, existing_payments, amount)
    if not all(math.isfinite(value) for value in numbers):
        return None, "Some application information is invalid."
    if income <= 0 or expenses < 0 or existing_payments < 0:
        return None, "Income and expense values must be valid non-negative amounts, with income greater than zero."
    return (age, income, expenses, existing_payments, amount, months), None


def _calculation_details(payment: float, debt_ratio: float, remaining_income: float, required_ids: set[str]) -> dict:
    return {
        "estimated_payment": payment,
        "debt_ratio": debt_ratio,
        "remaining_income": remaining_income,
        "required_document_ids": sorted(required_ids),
    }


def _result(status: str, reasons: list[str], details: dict, product: str = PRODUCT_NAME) -> dict:
    return {
        "decision": "approved" if status.startswith("Approved") else "refused" if status.startswith("Refused") else "manual_review_required",
        "status": status,
        "reasons": reasons,
        "bank": BANK_NAME,
        "product": product,
        "policy_name": POLICY_NAME,
        "policy_version": POLICY_VERSION,
        **details,
    }
