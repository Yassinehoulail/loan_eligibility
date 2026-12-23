import sqlite3
from io import BytesIO

import pytest

from app import create_app
from eligibility import required_document_specs


@pytest.fixture()
def client(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "SECRET_KEY": "test-secret",
            "DATABASE": str(tmp_path / "test.db"),
            "TEMP_DOCUMENTS_PATH": str(tmp_path / "tmp_documents"),
        }
    )
    return app.test_client()


def csrf(client):
    with client.session_transaction() as session:
        return session["csrf_token"]


def test_dashboard_requires_login(client):
    response = client.get("/dashboard")
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]


def test_user_can_signup_login_and_logout(client):
    response = client.get("/signup")
    assert response.status_code == 200
    token = csrf(client)

    response = client.post(
        "/signup",
        data={
            "csrf_token": token,
            "name": "Fictional Applicant",
            "email": "applicant@example.com",
            "password": "correct horse battery",
            "confirm_password": "correct horse battery",
        },
    )
    assert response.status_code == 302
    assert "/login" in response.headers["Location"]

    response = client.get("/login")
    token = csrf(client)
    response = client.post(
        "/login",
        data={
            "csrf_token": token,
            "email": "APPLICANT@example.com",
            "password": "correct horse battery",
        },
    )
    assert response.status_code == 302
    assert "/dashboard" in response.headers["Location"]

    response = client.get("/dashboard")
    assert response.status_code == 200
    assert b"Fictional Applicant" in response.data
    assert b"applicant@example.com" in response.data

    with client.session_transaction() as session:
        logout_token = session["csrf_token"]
    response = client.post("/logout", data={"csrf_token": logout_token})
    assert response.status_code == 302
    assert "/" in response.headers["Location"]
    assert client.get("/dashboard").status_code == 302


def test_password_is_hashed_and_duplicate_email_is_rejected(client):
    client.get("/signup")
    token = csrf(client)
    payload = {
        "csrf_token": token,
        "name": "First Applicant",
        "email": "same@example.com",
        "password": "strong password",
        "confirm_password": "strong password",
    }
    client.post("/signup", data=payload)

    database = client.application.config["DATABASE"]
    with sqlite3.connect(database) as db:
        stored_password = db.execute("SELECT password_hash FROM users").fetchone()[0]
    assert stored_password != payload["password"]
    assert stored_password.startswith("scrypt:") or stored_password.startswith("pbkdf2:")

    client.get("/signup")
    payload["csrf_token"] = csrf(client)
    payload["name"] = "Second Applicant"
    response = client.post("/signup", data=payload)
    assert response.status_code == 200
    assert b"already exists" in response.data


def login_user(client, email="applicant@example.com"):
    client.get("/login")
    return client.post(
        "/login",
        data={
            "csrf_token": csrf(client),
            "email": email,
            "password": "correct horse battery",
        },
    )


def test_loan_application_is_protected_and_saved_in_database(client):
    client.get("/signup")
    client.post(
        "/signup",
        data={
            "csrf_token": csrf(client),
            "name": "Fictional Applicant",
            "email": "applicant@example.com",
            "password": "correct horse battery",
            "confirm_password": "correct horse battery",
        },
    )
    login_user(client)

    response = client.get("/application")
    assert response.status_code == 200
    assert b"Tell us about your" in response.data

    response = client.post(
        "/application",
        data={
            "csrf_token": csrf(client),
            "age": "17",
            "employment": "Employed",
            "monthly_income": "10000",
            "monthly_expenses": "3000",
            "existing_loan_payments": "0",
            "requested_amount": "50000",
            "repayment_months": "36",
        },
    )
    assert response.status_code == 200
    assert b"at least 18" in response.data

    response = client.post(
        "/application",
        data={
            "csrf_token": csrf(client),
            "age": "32",
            "loan_type": "auto",
            "employment": "Employed",
            "monthly_income": "10000",
            "monthly_expenses": "3000",
            "existing_loan_payments": "1000",
            "requested_amount": "50000",
            "repayment_months": "36",
        },
    )
    assert response.status_code == 302
    assert "/application" in response.headers["Location"]

    with client.session_transaction() as session:
        application_id = session["application_id"]
        assert "loan_application" not in session

    with sqlite3.connect(client.application.config["DATABASE"]) as db:
        row = db.execute("SELECT age, requested_amount, loan_type FROM applications WHERE id = ?", (application_id,)).fetchone()
        assert row == (32, 50000.0, "auto")

    response = client.get("/application")
    assert b"10000.0" in response.data
    assert b"Nothing is being decided yet" in response.data


def save_loan_application(client):
    client.post(
        "/application",
        data={
            "csrf_token": csrf(client),
            "age": "32",
            "employment": "Employed",
            "monthly_income": "10000",
            "monthly_expenses": "3000",
            "existing_loan_payments": "1000",
            "requested_amount": "50000",
            "repayment_months": "36",
        },
    )


def test_documents_require_application_and_save_temporary_files(client, tmp_path):
    client.get("/signup")
    client.post(
        "/signup",
        data={
            "csrf_token": csrf(client),
            "name": "Document Applicant",
            "email": "documents@example.com",
            "password": "correct horse battery",
            "confirm_password": "correct horse battery",
        },
    )
    login_user(client, "documents@example.com")

    response = client.get("/documents")
    assert response.status_code == 302
    assert "/application" in response.headers["Location"]

    save_loan_application(client)
    response = client.post(
        "/documents",
        data=document_payload(client),
        content_type="multipart/form-data",
    )
    assert response.status_code == 302
    assert "/identity-details" in response.headers["Location"]

    with client.session_transaction() as session:
        application_id = session["application_id"]

    with sqlite3.connect(client.application.config["DATABASE"]) as db:
        application_row = db.execute("SELECT document_key FROM applications WHERE id = ?", (application_id,)).fetchone()
        documents = {
            row[0]: row[1]
            for row in db.execute(
                "SELECT category, original_filename FROM application_documents WHERE application_id = ?",
                (application_id,),
            ).fetchall()
        }
        assert documents["identity_recto"] == "identity_recto.pdf"
        assert documents["identity_verso"] == "identity_verso.pdf"
        document_key = application_row[0]

    document_dir = tmp_path / "tmp_documents" / document_key
    assert (document_dir / "identity_recto.pdf").read_bytes() == b"fictional identity_recto"
    assert (document_dir / "bank_statement.pdf").read_bytes() == b"fictional bank_statement"


def test_documents_reject_missing_invalid_and_oversized_files(client):
    client.get("/signup")
    client.post(
        "/signup",
        data={
            "csrf_token": csrf(client),
            "name": "Upload Applicant",
            "email": "uploads@example.com",
            "password": "correct horse battery",
            "confirm_password": "correct horse battery",
        },
    )
    login_user(client, "uploads@example.com")
    save_loan_application(client)

    missing_data = document_payload(client)
    missing_data.pop("document_bank_statement")
    missing_response = client.post("/documents", data=missing_data, content_type="multipart/form-data")
    assert b"required documents" in missing_response.data

    invalid_data = document_payload(client)
    invalid_data["document_identity_recto"] = (BytesIO(b"identity"), "identity.exe")
    invalid_response = client.post(
        "/documents",
        data=invalid_data,
        content_type="multipart/form-data",
    )
    assert b"must be a PDF, PNG, JPG, or JPEG" in invalid_response.data

    oversized_data = document_payload(client)
    oversized_data["document_income_proof"] = (
        BytesIO(b"x" * (10 * 1024 * 1024 + 1)),
        "income.pdf",
    )
    oversized_response = client.post(
        "/documents",
        data=oversized_data,
        content_type="multipart/form-data",
    )
    assert b"10 MB or smaller" in oversized_response.data


def test_face_failure_keeps_loan_pending_instead_of_refusing(client):
    client.get("/signup")
    client.post(
        "/signup",
        data={
            "csrf_token": csrf(client),
            "name": "Biometric Applicant",
            "email": "biometric@example.com",
            "password": "correct horse battery",
            "confirm_password": "correct horse battery",
        },
    )
    login_user(client, "biometric@example.com")
    save_loan_application(client)

    with client.session_transaction() as session:
        application_id = session["application_id"]
        token = session["csrf_token"]

    with sqlite3.connect(client.application.config["DATABASE"]) as db:
        db.execute(
            "INSERT INTO application_documents (application_id, category, original_filename, stored_name, file_type, size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (application_id, "identity_recto", "recto.pdf", "identity_recto.pdf", "application/pdf", 1, "now"),
        )
        db.execute(
            "INSERT INTO application_documents (application_id, category, original_filename, stored_name, file_type, size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (application_id, "identity_verso", "verso.pdf", "identity_verso.pdf", "application/pdf", 1, "now"),
        )
        db.execute(
            "INSERT INTO application_documents (application_id, category, original_filename, stored_name, file_type, size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (application_id, "income_proof", "income.pdf", "income.pdf", "application/pdf", 1, "now"),
        )
        db.execute(
            "INSERT INTO application_documents (application_id, category, original_filename, stored_name, file_type, size, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (application_id, "bank_statement", "bank.pdf", "bank.pdf", "application/pdf", 1, "now"),
        )
        db.execute(
            "INSERT INTO identity_verifications (application_id, status, message, quality_json, created_at) VALUES (?, ?, ?, ?, ?)",
            (application_id, "NOT_VERIFIED", "Face mismatch", "{}", "now"),
        )
        db.commit()

    response = client.post("/eligibility", data={"csrf_token": token})

    assert response.status_code == 200
    assert b"Identity verification pending" in response.data
    assert b"not automatically rejected" in response.data


def test_reviewer_queue_requires_reviewer_role(client):
    client.get("/signup")
    client.post(
        "/signup",
        data={
            "csrf_token": csrf(client),
            "name": "Applicant Reviewer Test",
            "email": "role@example.com",
            "password": "correct horse battery",
            "confirm_password": "correct horse battery",
        },
    )
    login_user(client, "role@example.com")
    assert client.get("/reviewer").status_code == 403

    with sqlite3.connect(client.application.config["DATABASE"]) as db:
        db.execute("UPDATE users SET role = 'reviewer' WHERE email = ?", ("role@example.com",))
        db.commit()

    response = client.get("/reviewer")
    assert response.status_code == 200
    assert b"review queue" in response.data


def document_payload(client):
    specs = required_document_specs({})
    data = {"csrf_token": csrf(client)}
    for spec in specs:
        data[f"document_{spec['id']}"] = (
            BytesIO(f"fictional {spec['id']}".encode()),
            f"{spec['id']}.pdf",
        )
    return data
