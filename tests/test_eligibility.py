from eligibility import evaluate_eligibility, required_document_specs
from rag import generate_rag_response, retrieve_policy_passages


BASE_APPLICATION = {
    "age": 32,
    "employment": "Employed",
    "monthly_income": 12000.0,
    "monthly_expenses": 3000.0,
    "existing_loan_payments": 500.0,
    "requested_amount": 50000.0,
    "repayment_months": 36,
}


def complete_documents(application=BASE_APPLICATION):
    return {spec["id"]: {"filename": f"{spec['id']}.pdf"} for spec in required_document_specs(application)}


def test_identity_requires_recto_and_verso_plus_financial_documents():
    specs = required_document_specs(BASE_APPLICATION)
    ids = {spec["id"] for spec in specs}

    assert ids == {"identity_recto", "identity_verso", "income_proof", "bank_statement"}


def test_missing_documents_require_manual_review():
    documents = complete_documents()
    documents.pop("bank_statement")

    result = evaluate_eligibility(BASE_APPLICATION, documents)

    assert result["decision"] == "manual_review_required"
    assert result["status"] == "Manual review required"
    assert "Missing required document: Bank statement" in result["reasons"]


def test_complete_file_can_be_approved_under_project_policy():
    result = evaluate_eligibility(BASE_APPLICATION, complete_documents())

    assert result["status"] == "Approved under project policy"
    assert result["decision"] == "approved"
    assert result["estimated_payment"] > 0
    assert result["debt_ratio"] <= 0.40
    assert result["remaining_income"] >= 0


def test_selected_loan_type_is_reflected_in_the_policy_result():
    result = evaluate_eligibility(
        {**BASE_APPLICATION, "loan_type": "education"},
        complete_documents(),
    )

    assert result["product"] == "Education loan"


def test_failed_rule_is_refused_under_project_policy():
    application = {**BASE_APPLICATION, "existing_loan_payments": 5000.0}
    result = evaluate_eligibility(application, complete_documents())

    assert result["decision"] == "refused"
    assert result["status"] == "Refused under project policy"
    assert any("40% maximum" in reason for reason in result["reasons"])


def test_underage_applicant_is_refused_under_project_policy():
    application = {**BASE_APPLICATION, "age": 17}
    result = evaluate_eligibility(application, complete_documents())

    assert result["status"] == "Refused under project policy"
    assert "at least 18" in result["reasons"][0]


def test_rag_retrieves_policy_notes_and_generates_grounded_response():
    result = evaluate_eligibility(BASE_APPLICATION, complete_documents())
    response = generate_rag_response(result)

    assert response["mode"] == "local-policy-grounded"
    assert response["sources"]
    assert "Approved under project policy" in response["text"]
    assert "# Simple project policy" not in response["text"]
    assert len(response["sources"]) == len(set(response["sources"]))
    assert retrieve_policy_passages("Moroccan bank solvency report documents")
