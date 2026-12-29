"""Loan application learning project: account creation and authentication."""

from __future__ import annotations

import os
import secrets
import sqlite3
import math
import shutil
import json
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.security import check_password_hash, generate_password_hash

from eligibility import (
    LOAN_TYPES,
    LOAN_TYPE_LABELS,
    evaluate_eligibility,
    required_document_specs,
    normalize_employment,
)
from biometrics import (
    BiometricError,
    MANUAL_REVIEW_REQUIRED,
    VERIFIED,
    decode_capture_data_url,
    extract_identity_portrait,
    save_image,
    verify_face_pair,
)
from identity_ocr import extract_identity_fields
from rag import generate_rag_response


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.environ.get("LOAN_DATABASE", BASE_DIR / "data" / "loan.db"))
TEMP_DOCUMENTS_PATH = BASE_DIR / "data" / "tmp_documents"
ALLOWED_DOCUMENT_TYPES = {"pdf", "png", "jpg", "jpeg"}
MAX_DOCUMENT_SIZE = 10 * 1024 * 1024
MAX_IDENTITY_DOCUMENT_SIZE = 20 * 1024 * 1024
# Four files can be uploaded together: two identity sides at 20 MB each and
# two supporting documents at 10 MB each. Leave room for multipart overhead.
MAX_UPLOAD_REQUEST_SIZE = 64 * 1024 * 1024


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("LOAN_SECRET_KEY", "dev-only-change-me"),
        DATABASE=str(DATABASE_PATH),
        TEMP_DOCUMENTS_PATH=str(TEMP_DOCUMENTS_PATH),
        MAX_DOCUMENT_SIZE=MAX_DOCUMENT_SIZE,
        MAX_IDENTITY_DOCUMENT_SIZE=MAX_IDENTITY_DOCUMENT_SIZE,
        MAX_CONTENT_LENGTH=MAX_UPLOAD_REQUEST_SIZE,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=False,  # Set to True when deployed behind HTTPS.
    )
    if test_config:
        app.config.update(test_config)

    init_database(app)

    @app.context_processor
    def inject_csrf_token():
        return {"csrf_token": csrf_token}

    @app.after_request
    def add_security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_entity_too_large(_error):
        flash("The upload is too large. Please keep the total upload below 64 MB.", "error")
        destination = "identity_verification" if request.path.startswith("/identity-verification") else "documents"
        return redirect(url_for(destination))

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        if user_id is None:
            g.user = None
        else:
            g.user = get_db().execute(
                "SELECT id, name, email, role, created_at FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if g.user is None:
                session.clear()

    app.teardown_appcontext(close_db)

    @app.route("/")
    def index():
        if g.user:
            return redirect(url_for("dashboard"))
        return render_template("index.html")

    @app.route("/signup", methods=("GET", "POST"))
    def signup():
        if g.user:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("signup.html"), 400

            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            error = validate_signup(name, email, password, confirm_password)
            if error:
                flash(error, "error")
                return render_template("signup.html", name=name, email=email)

            db = get_db()
            try:
                db.execute(
                    """
                    INSERT INTO users (name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        name,
                        email,
                        generate_password_hash(password),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                db.commit()
            except sqlite3.IntegrityError:
                flash("An account with that email already exists. Try logging in.", "error")
                return render_template("signup.html", name=name, email=email)

            flash("Account created. You can now log in.", "success")
            return redirect(url_for("login"))

        return render_template("signup.html")

    @app.route("/login", methods=("GET", "POST"))
    def login():
        if g.user:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("login.html"), 400

            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            user = get_db().execute(
                "SELECT * FROM users WHERE email = ?", (email,)
            ).fetchone()

            if user is None or not check_password_hash(user["password_hash"], password):
                flash("That email and password combination was not recognised.", "error")
                return render_template("login.html", email=email)

            session.clear()
            session["user_id"] = user["id"]
            session["csrf_token"] = secrets.token_urlsafe(32)
            return redirect(url_for("dashboard"))

        return render_template("login.html")

    @app.post("/logout")
    def logout():
        if not valid_csrf(request.form.get("csrf_token")):
            flash("Your form expired. Please try again.", "error")
            return redirect(url_for("dashboard"))
        clear_temporary_documents()
        session.clear()
        flash("You have been logged out securely.", "success")
        return redirect(url_for("index"))

    @app.route("/dashboard")
    @login_required
    def dashboard():
        application = get_current_application()
        documents = get_application_documents(application["id"]) if application else {}
        verification = get_latest_identity_verification(application["id"]) if application else None
        return render_template(
            "dashboard.html",
            application=application,
            documents=documents,
            verification=verification,
        )

    @app.route("/application", methods=("GET", "POST"))
    @login_required
    def loan_application():
        stored_application = get_current_application()
        application = application_to_dict(stored_application) if stored_application else {}

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("application.html", application=request.form, loan_types=LOAN_TYPES), 400

            application, error = validate_loan_application(request.form)
            if error:
                flash(error, "error")
                return render_template("application.html", application=request.form, loan_types=LOAN_TYPES)

            application_id = save_application(g.user["id"], application, stored_application["id"] if stored_application else None)
            session["application_id"] = application_id
            record_application_event(application_id, g.user["id"], "application_saved", {"fields": sorted(application)})
            flash("Application information saved.", "success")
            return redirect(url_for("loan_application"))

        return render_template("application.html", application=application, loan_types=LOAN_TYPES)

    @app.route("/documents", methods=("GET", "POST"))
    @login_required
    def documents():
        application = get_current_application()
        if application is None:
            flash("Complete your loan application before uploading documents.", "error")
            return redirect(url_for("loan_application"))
        application_data = application_to_dict(application)
        documents = get_application_documents(application["id"])

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template(
                    "documents.html",
                    documents=documents,
                    document_specs=required_document_specs(application_data),
                ), 400

            document_specs = required_document_specs(application_data)
            uploaded_files = {
                spec["id"]: request.files.get(f"document_{spec['id']}")
                for spec in document_specs
            }
            missing = [name for name, file in uploaded_files.items() if not file or not file.filename]
            if missing:
                labels = {spec["id"]: spec["label"] for spec in document_specs}
                missing_labels = ", ".join(labels[name] for name in missing)
                flash(f"Please upload the required documents: {missing_labels}.", "error")
                return render_template(
                    "documents.html",
                    documents=documents,
                    document_specs=document_specs,
                )

            invalid_type = next(
                (
                    (name, Path(file.filename).suffix.lower().lstrip("."))
                    for name, file in uploaded_files.items()
                    if Path(file.filename).suffix.lower().lstrip(".") not in ALLOWED_DOCUMENT_TYPES
                ),
                None,
            )
            if invalid_type:
                flash(
                    f"The {invalid_type[0].replace('_', ' ')} must be a PDF, PNG, JPG, or JPEG file.",
                    "error",
                )
                return render_template(
                    "documents.html",
                    documents=documents,
                    document_specs=document_specs,
                )

            document_key = secrets.token_urlsafe(24)
            target_directory = Path(app.config["TEMP_DOCUMENTS_PATH"]) / document_key
            target_directory.parent.mkdir(parents=True, exist_ok=True)
            target_directory.mkdir()

            saved_documents = {}
            try:
                for name, file in uploaded_files.items():
                    content = file.read()
                    max_size = (
                        app.config["MAX_IDENTITY_DOCUMENT_SIZE"]
                        if name in {"identity_recto", "identity_verso"}
                        else app.config["MAX_DOCUMENT_SIZE"]
                    )
                    if len(content) > max_size:
                        limit_mb = max_size // (1024 * 1024)
                        raise DocumentUploadError(
                            f"The {name.replace('_', ' ')} must be {limit_mb} MB or smaller. '{file.filename}' is too large."
                        )

                    extension = Path(file.filename).suffix.lower()
                    stored_name = f"{name}{extension}"
                    (target_directory / stored_name).write_bytes(content)
                    saved_documents[name] = {
                        "filename": file.filename,
                        "file_type": file.mimetype or "application/octet-stream",
                        "size": len(content),
                        "stored_name": stored_name,
                    }
            except DocumentUploadError as error:
                shutil.rmtree(target_directory)
                flash(str(error), "error")
                return render_template(
                    "documents.html",
                    documents=documents,
                    document_specs=document_specs,
                )

            db = get_db()
            old_key = application["document_key"]
            db.execute(
                "UPDATE applications SET document_key = ?, updated_at = ?, status = ? WHERE id = ?",
                (document_key, utc_now(), "documents_uploaded", application["id"]),
            )
            db.execute("DELETE FROM application_documents WHERE application_id = ?", (application["id"],))
            for category, metadata in saved_documents.items():
                db.execute(
                    """
                    INSERT INTO application_documents
                    (application_id, category, original_filename, stored_name, file_type, size, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        application["id"], category, metadata["filename"], metadata["stored_name"],
                        metadata["file_type"], metadata["size"], utc_now(),
                    ),
                )
            db.execute("DELETE FROM identity_details WHERE application_id = ?", (application["id"],))
            db.execute("DELETE FROM identity_verifications WHERE application_id = ?", (application["id"],))
            db.execute("DELETE FROM application_events WHERE application_id = ? AND event_type IN (?, ?)", (application["id"], "identity_verification", "eligibility_result"))
            db.commit()
            if old_key:
                remove_document_directory(old_key)

            ocr_result = extract_identity_fields(
                target_directory / saved_documents["identity_recto"]["stored_name"],
                target_directory / saved_documents["identity_verso"]["stored_name"],
            )
            save_identity_details(application["id"], ocr_result)
            record_application_event(application["id"], g.user["id"], "documents_uploaded", {"categories": sorted(saved_documents)})
            flash("Documents saved for this session.", "success")
            return redirect(url_for("identity_details"))

        return render_template(
            "documents.html",
            documents=documents,
            document_specs=required_document_specs(application_data),
        )

    @app.route("/identity-details", methods=("GET", "POST"))
    @login_required
    def identity_details():
        application = get_current_application()
        if application is None:
            flash("Complete your loan application first.", "error")
            return redirect(url_for("loan_application"))
        documents = get_application_documents(application["id"])
        if not {"identity_recto", "identity_verso"}.issubset(documents):
            flash("Upload both sides of your identity card first.", "error")
            return redirect(url_for("documents"))
        details = get_identity_details(application["id"])
        fields = details.get("fields", {}) if details else {}
        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("identity_details.html", details=details, fields=request.form), 400
            fields = clean_identity_fields(request.form)
            error = validate_identity_fields(fields)
            if error:
                flash(error, "error")
                return render_template("identity_details.html", details=details, fields=fields)
            save_identity_details(
                application["id"],
                {
                    "ocr_status": details.get("ocr_status", "OCR_COMPLETE") if details else "OCR_COMPLETE",
                    "ocr_confidence": details.get("ocr_confidence", 0.0) if details else 0.0,
                    "fields": fields,
                    "warnings": details.get("warnings", []) if details else [],
                    "confirmed": True,
                },
            )
            record_application_event(application["id"], g.user["id"], "identity_details_confirmed", {"fields": sorted(fields)})
            flash("Identity details confirmed.", "success")
            return redirect(url_for("identity_verification"))
        return render_template("identity_details.html", details=details, fields=fields)

    @app.route("/identity-verification", methods=("GET", "POST"))
    @login_required
    def identity_verification():
        application = get_current_application()
        if application is None:
            flash("Complete your loan application before verifying your identity.", "error")
            return redirect(url_for("loan_application"))
        documents = get_application_documents(application["id"])
        if not {"identity_recto", "identity_verso"}.issubset(documents):
            flash("Upload both sides of your identity card before starting face verification.", "error")
            return redirect(url_for("documents"))
        details = get_identity_details(application["id"])
        if not details or not details.get("confirmed"):
            flash("Confirm the extracted identity details before face verification.", "error")
            return redirect(url_for("identity_details"))

        target_directory = document_directory_for(application)
        portrait_path = target_directory / "identity_portrait.jpg"
        preparation = None
        preparation_error = None
        try:
            if not portrait_path.exists():
                identity_path = stored_document_path_for(application, "identity_recto")
                preparation = extract_identity_portrait(identity_path, portrait_path)
            else:
                preparation = {"status": "ready"}
        except BiometricError as error:
            preparation_error = str(error)
            session.pop("identity_portrait", None)

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template(
                    "identity_verification.html",
                    preparation=preparation,
                    preparation_error=preparation_error,
                    result=get_latest_identity_verification(application["id"]),
                    portrait_url=url_for("identity_portrait") if portrait_path.exists() else None,
                    challenge="turn your head slowly to one side and back",
                ), 400
            if preparation_error or not portrait_path.exists():
                flash("The portrait could not be extracted. Please upload a clearer identity document.", "error")
                return redirect(url_for("identity_verification"))

            try:
                sequence_payload = request.form.get("capture_sequence_json", "")
                try:
                    sequence_data = json.loads(sequence_payload)
                except (TypeError, ValueError) as error:
                    raise BiometricError("The liveness sequence is missing or invalid.") from error
                if not isinstance(sequence_data, list):
                    raise BiometricError("The liveness sequence is missing or invalid.")
                liveness_frames = [decode_capture_data_url(item) for item in sequence_data]
                capture = decode_capture_data_url(request.form.get("capture_data_url", ""))
                capture_path = target_directory / "webcam_capture.jpg"
                save_image(capture, capture_path)
                result = verify_face_pair(
                    portrait_path,
                    capture_path,
                    liveness_frames=liveness_frames,
                    liveness_challenge=request.form.get("liveness_challenge", ""),
                )
            except BiometricError as error:
                result = {
                    "status": MANUAL_REVIEW_REQUIRED,
                    "verified": False,
                    "anti_spoofing": False,
                    "message": str(error),
                }
            record_identity_verification(application["id"], result, "webcam_capture.jpg")
            record_application_event(application["id"], g.user["id"], "identity_verification", {"status": result.get("status")})
            if result.get("status") == VERIFIED:
                flash("Identity verified. You can continue your application.", "success")
            else:
                flash("Identity verification was not conclusive. You can try the capture again.", "error")
            return redirect(url_for("identity_verification"))

        challenge = "turn your head slowly to one side and back"
        return render_template(
            "identity_verification.html",
            preparation=preparation,
            preparation_error=preparation_error,
            result=get_latest_identity_verification(application["id"]),
            portrait_url=url_for("identity_portrait") if portrait_path.exists() else None,
            challenge=challenge,
        )

    @app.route("/identity-verification/manual-review", methods=("GET", "POST"))
    @login_required
    def identity_manual_review():
        application = get_current_application()
        result = get_latest_identity_verification(application["id"]) if application else None
        if not result or result.get("status") == VERIFIED:
            return redirect(url_for("identity_verification"))
        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("manual_identity_review.html", result=result), 400
            update_latest_verification(
                application["id"],
                MANUAL_REVIEW_REQUIRED,
                "Your identity check was sent for manual review. This does not automatically reject your loan application.",
                "manual_document_review",
            )
            record_application_event(application["id"], g.user["id"], "manual_review_requested", {})
            flash("Your identity check was sent for manual review.", "success")
            return redirect(url_for("eligibility"))
        return render_template("manual_identity_review.html", result=result)

    @app.get("/identity-verification/portrait")
    @login_required
    def identity_portrait():
        application = get_current_application()
        if application is None:
            return ("Portrait not available", 404)
        portrait_path = document_directory_for(application) / "identity_portrait.jpg"
        if not portrait_path.exists():
            return ("Portrait not available", 404)
        return send_file(portrait_path, mimetype="image/jpeg", max_age=0)

    @app.route("/eligibility", methods=("GET", "POST"))
    @login_required
    def eligibility():
        application = get_current_application()
        if application is None:
            flash("Complete your loan application before checking eligibility.", "error")
            return redirect(url_for("loan_application"))
        documents = get_application_documents(application["id"])
        if not documents:
            flash("Upload the required documents before checking eligibility.", "error")
            return redirect(url_for("documents"))
        identity_result = get_latest_identity_verification(application["id"])
        if not identity_result:
            flash("Complete identity verification before checking policy gates.", "error")
            return redirect(url_for("identity_verification"))

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                stored_result = get_stored_eligibility(application["id"])
                return render_template(
                    "eligibility.html",
                    result=stored_result[0] if stored_result else None,
                    generated_response=stored_result[1] if stored_result else None,
                ), 400

            result = evaluate_eligibility(application_to_dict(application), documents)
            if identity_result.get("status") != VERIFIED:
                result = add_identity_manual_review(result, identity_result)
            response = generate_rag_response(result)
            save_eligibility_result(application["id"], result, response)

        stored_result = get_stored_eligibility(application["id"])
        return render_template(
            "eligibility.html",
            result=stored_result[0] if stored_result else None,
            generated_response=stored_result[1] if stored_result else None,
        )

    @app.get("/reviewer")
    @reviewer_required
    def reviewer_dashboard():
        rows = list(
            get_db().execute(
                """
                SELECT a.*, u.name AS applicant_name, u.email AS applicant_email,
                       iv.status AS verification_status, iv.created_at AS verification_at,
                       idt.ocr_status, idt.confirmed AS identity_confirmed
                FROM applications a
                JOIN users u ON u.id = a.user_id
                LEFT JOIN identity_verifications iv ON iv.id = (
                    SELECT MAX(id) FROM identity_verifications WHERE application_id = a.id
                )
                LEFT JOIN identity_details idt ON idt.application_id = a.id
                ORDER BY a.updated_at DESC
                """
            ).fetchall()
        )
        return render_template("reviewer_dashboard.html", applications=rows)

    @app.route("/reviewer/applications/<int:application_id>", methods=("GET", "POST"))
    @reviewer_required
    def reviewer_application(application_id: int):
        application = get_application_by_id(application_id)
        if application is None:
            return ("Application not found", 404)
        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return redirect(url_for("reviewer_application", application_id=application_id))
            decision = request.form.get("reviewer_decision", "").strip().upper()
            note = request.form.get("reviewer_note", "").strip()[:2000]
            if decision not in {"APPROVED", "REJECTED", "NEEDS_MORE_INFO"}:
                flash("Choose a valid reviewer decision.", "error")
                return redirect(url_for("reviewer_application", application_id=application_id))
            update_reviewer_decision(application_id, decision, note, g.user["id"])
            record_application_event(application_id, g.user["id"], "reviewer_decision", {"decision": decision})
            flash("Reviewer decision saved.", "success")
            return redirect(url_for("reviewer_application", application_id=application_id))
        return render_template(
            "reviewer_application.html",
            application=application,
            documents=get_application_documents(application_id),
            details=get_identity_details(application_id),
            verifications=get_identity_verification_history(application_id),
            events=get_application_events(application_id),
        )

    @app.get("/reviewer/applications/<int:application_id>/documents/<category>")
    @reviewer_required
    def reviewer_document(application_id: int, category: str):
        application = get_application_by_id(application_id)
        if application is None:
            return ("Application not found", 404)
        try:
            path = (
                document_directory_for(application) / "identity_portrait.jpg"
                if category == "identity_portrait"
                else stored_document_path_for(application, category)
            )
            if not path.exists():
                raise BiometricError("The requested document is not available.")
        except BiometricError:
            return ("Document not found", 404)
        return send_file(path, download_name=path.name, max_age=0)

    return app


def validate_signup(name: str, email: str, password: str, confirm_password: str) -> str | None:
    if not name:
        return "Please enter your name."
    if len(name) > 100:
        return "Your name must be 100 characters or fewer."
    if not email or "@" not in email or len(email) > 254:
        return "Please enter a valid email address."
    if len(password) < 8:
        return "Your password must be at least 8 characters long."
    if password != confirm_password:
        return "The passwords do not match."
    return None


def validate_loan_application(form) -> tuple[dict | None, str | None]:
    """Validate form input without making an eligibility decision."""
    employment_options = {
        "Employed",
        "Self-employed",
        "Unemployed",
        "Student",
        "Retired",
    }
    loan_type = form.get("loan_type") or "personal"

    try:
        age = int(form.get("age", ""))
        monthly_income = float(form.get("monthly_income", ""))
        monthly_expenses = float(form.get("monthly_expenses", ""))
        existing_loan_payments = float(form.get("existing_loan_payments", ""))
        requested_amount = float(form.get("requested_amount", ""))
        repayment_months = int(form.get("repayment_months", ""))
    except (TypeError, ValueError):
        return None, "Please complete each field with a valid number."

    numeric_values = (
        monthly_income,
        monthly_expenses,
        existing_loan_payments,
        requested_amount,
    )
    if not all(math.isfinite(value) for value in numeric_values):
        return None, "Please enter finite numeric values."
    if age < 18:
        return None, "The applicant must be at least 18 years old."
    if age > 120:
        return None, "Please enter an age between 18 and 120."
    if form.get("employment") not in employment_options:
        return None, "Please choose an employment status."
    if loan_type not in LOAN_TYPE_LABELS:
        return None, "Please choose a valid loan type."
    if monthly_income <= 0:
        return None, "Enter a monthly income greater than zero."
    if min(monthly_expenses, existing_loan_payments, requested_amount) < 0:
        return None, "Amounts cannot be negative."
    if requested_amount <= 0:
        return None, "Enter a loan amount greater than zero."
    if repayment_months <= 0:
        return None, "Enter a repayment period greater than zero."

    return {
        "age": age,
        "loan_type": loan_type,
        "employment": normalize_employment(form.get("employment")),
        "monthly_income": monthly_income,
        "monthly_expenses": monthly_expenses,
        "existing_loan_payments": existing_loan_payments,
        "requested_amount": requested_amount,
        "repayment_months": repayment_months,
    }, None


class DocumentUploadError(Exception):
    """A user-facing validation error for a temporary document upload."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def application_to_dict(application) -> dict:
    if application is None:
        return {}
    return {
        field: application[field]
        for field in (
            "id", "user_id", "loan_type", "age", "employment", "monthly_income", "monthly_expenses",
            "existing_loan_payments", "requested_amount", "repayment_months",
        )
    }


def get_application_by_id(application_id: int):
    return get_db().execute(
        "SELECT a.*, u.name AS applicant_name, u.email AS applicant_email FROM applications a JOIN users u ON u.id = a.user_id WHERE a.id = ?",
        (application_id,),
    ).fetchone()


def get_current_application():
    application_id = session.get("application_id")
    if application_id:
        application = get_db().execute(
            "SELECT * FROM applications WHERE id = ? AND user_id = ?",
            (application_id, g.user["id"]),
        ).fetchone()
        if application:
            return application
    return get_db().execute(
        "SELECT * FROM applications WHERE user_id = ? ORDER BY updated_at DESC LIMIT 1",
        (g.user["id"],),
    ).fetchone()


def save_application(user_id: int, application: dict, application_id: int | None = None) -> int:
    db = get_db()
    timestamp = utc_now()
    if application_id:
        db.execute(
            """
            UPDATE applications
            SET loan_type = ?, age = ?, employment = ?, monthly_income = ?, monthly_expenses = ?,
                existing_loan_payments = ?, requested_amount = ?, repayment_months = ?,
                updated_at = ?, status = ?
            WHERE id = ? AND user_id = ?
            """,
            (
                application["loan_type"], application["age"], application["employment"], application["monthly_income"],
                application["monthly_expenses"], application["existing_loan_payments"],
                application["requested_amount"], application["repayment_months"],
                timestamp, "draft", application_id, user_id,
            ),
        )
        db.execute("DELETE FROM identity_details WHERE application_id = ?", (application_id,))
        db.execute("DELETE FROM identity_verifications WHERE application_id = ?", (application_id,))
        db.commit()
        return application_id
    cursor = db.execute(
        """
        INSERT INTO applications
        (user_id, loan_type, age, employment, monthly_income, monthly_expenses, existing_loan_payments,
         requested_amount, repayment_months, document_key, status, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id, application["loan_type"], application["age"], application["employment"], application["monthly_income"],
            application["monthly_expenses"], application["existing_loan_payments"],
            application["requested_amount"], application["repayment_months"],
            secrets.token_urlsafe(24), "draft", timestamp, timestamp,
        ),
    )
    db.commit()
    return int(cursor.lastrowid)


def get_application_documents(application_id: int) -> dict[str, dict]:
    rows = get_db().execute(
        "SELECT * FROM application_documents WHERE application_id = ?",
        (application_id,),
    ).fetchall()
    return {row["category"]: dict(row) for row in rows}


def document_directory_for(application) -> Path:
    key = str(application["document_key"] or "")
    if not key or Path(key).name != key:
        raise BiometricError("The temporary document reference is invalid.")
    root = Path(current_app().config["TEMP_DOCUMENTS_PATH"]).resolve()
    directory = (root / key).resolve()
    if directory.parent != root:
        raise BiometricError("The temporary document reference is invalid.")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def stored_document_path_for(application, category: str) -> Path:
    metadata = get_application_documents(application["id"]).get(category)
    if not metadata:
        raise BiometricError("The requested document is not available.")
    stored_name = str(metadata["stored_name"])
    if Path(stored_name).name != stored_name:
        raise BiometricError("The document reference is invalid.")
    path = (document_directory_for(application) / stored_name).resolve()
    if path.parent != document_directory_for(application).resolve() or not path.exists():
        raise BiometricError("The requested document is not available.")
    return path


def remove_document_directory(document_key: str | None) -> None:
    if not document_key or Path(str(document_key)).name != str(document_key):
        return
    root = Path(current_app().config["TEMP_DOCUMENTS_PATH"]).resolve()
    target = (root / str(document_key)).resolve()
    if target.parent == root and target.exists():
        shutil.rmtree(target)


def save_identity_details(application_id: int, result: dict[str, Any]) -> None:
    db = get_db()
    db.execute(
        """
        INSERT INTO identity_details
        (application_id, fields_json, ocr_status, ocr_confidence, warnings_json, confirmed, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(application_id) DO UPDATE SET
            fields_json = excluded.fields_json,
            ocr_status = excluded.ocr_status,
            ocr_confidence = excluded.ocr_confidence,
            warnings_json = excluded.warnings_json,
            confirmed = excluded.confirmed,
            confirmed_at = CASE WHEN excluded.confirmed = 1 THEN excluded.updated_at ELSE identity_details.confirmed_at END,
            updated_at = excluded.updated_at
        """,
        (
            application_id,
            json.dumps(result.get("fields", {}), ensure_ascii=False),
            result.get("ocr_status", "OCR_UNAVAILABLE"),
            float(result.get("ocr_confidence", 0.0)),
            json.dumps(result.get("warnings", []), ensure_ascii=False),
            int(bool(result.get("confirmed", False))),
            utc_now(),
        ),
    )
    db.commit()


def get_identity_details(application_id: int) -> dict | None:
    row = get_db().execute("SELECT * FROM identity_details WHERE application_id = ?", (application_id,)).fetchone()
    if not row:
        return None
    result = dict(row)
    result["fields"] = json.loads(result.pop("fields_json") or "{}")
    result["warnings"] = json.loads(result.pop("warnings_json") or "[]")
    result["confirmed"] = bool(result["confirmed"])
    return result


def clean_identity_fields(form) -> dict[str, str]:
    names = ("first_name", "last_name", "birth_date", "national_id_number", "address", "sex")
    return {name: form.get(name, "").strip()[:200] for name in names}


def validate_identity_fields(fields: dict[str, str]) -> str | None:
    required = ("first_name", "last_name", "birth_date", "national_id_number")
    if any(not fields.get(name) for name in required):
        return "Please confirm the first name, last name, birth date, and national ID number."
    if fields.get("sex") and fields["sex"].upper() not in {"M", "F"}:
        return "Sex must be M or F when provided."
    return None


def record_identity_verification(application_id: int, result: dict, capture_name: str | None) -> None:
    db = get_db()
    db.execute(
        """
        INSERT INTO identity_verifications
        (application_id, status, message, model, detector, distance_metric, similarity, distance,
         threshold, anti_spoofing, quality_json, capture_stored_name, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            application_id, result.get("status", MANUAL_REVIEW_REQUIRED), result.get("message", ""),
            result.get("model"), result.get("detector"), result.get("distance_metric"),
            result.get("similarity"), result.get("distance"), result.get("threshold"),
            int(bool(result.get("anti_spoofing", False))), json.dumps(result.get("quality", {}), ensure_ascii=False),
            capture_name, utc_now(),
        ),
    )
    db.execute("UPDATE applications SET status = ?, updated_at = ? WHERE id = ?", ("identity_review", utc_now(), application_id))
    db.commit()


def _verification_dict(row) -> dict:
    result = dict(row)
    result["quality"] = json.loads(result.pop("quality_json") or "{}")
    result["verified"] = result["status"] == VERIFIED
    result["anti_spoofing"] = bool(result["anti_spoofing"])
    return result


def get_latest_identity_verification(application_id: int) -> dict | None:
    row = get_db().execute(
        "SELECT * FROM identity_verifications WHERE application_id = ? ORDER BY id DESC LIMIT 1",
        (application_id,),
    ).fetchone()
    return _verification_dict(row) if row else None


def get_identity_verification_history(application_id: int) -> list[dict]:
    return [_verification_dict(row) for row in get_db().execute(
        "SELECT * FROM identity_verifications WHERE application_id = ? ORDER BY id DESC", (application_id,)
    ).fetchall()]


def update_latest_verification(application_id: int, status: str, message: str, workflow: str) -> None:
    db = get_db()
    db.execute(
        "UPDATE identity_verifications SET status = ?, message = ?, alternative_workflow = ? WHERE id = (SELECT MAX(id) FROM identity_verifications WHERE application_id = ?)",
        (status, message, workflow, application_id),
    )
    db.execute("UPDATE applications SET status = ?, updated_at = ? WHERE id = ?", ("manual_review", utc_now(), application_id))
    db.commit()


def save_eligibility_result(application_id: int, result: dict, response: dict) -> None:
    db = get_db()
    db.execute(
        "UPDATE applications SET eligibility_result_json = ?, eligibility_response_json = ?, status = ?, updated_at = ? WHERE id = ?",
        (json.dumps(result, ensure_ascii=False), json.dumps(response, ensure_ascii=False), result.get("status", "review"), utc_now(), application_id),
    )
    db.commit()
    record_application_event(application_id, g.user["id"], "eligibility_result", {"status": result.get("status")})


def get_stored_eligibility(application_id: int) -> tuple[dict, dict] | None:
    row = get_db().execute("SELECT eligibility_result_json, eligibility_response_json FROM applications WHERE id = ?", (application_id,)).fetchone()
    if not row or not row["eligibility_result_json"]:
        return None
    return json.loads(row["eligibility_result_json"]), json.loads(row["eligibility_response_json"] or "{}")


def record_application_event(application_id: int, actor_user_id: int | None, event_type: str, details: dict) -> None:
    get_db().execute(
        "INSERT INTO application_events (application_id, actor_user_id, actor_role, event_type, details_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (application_id, actor_user_id, "reviewer" if g.user and g.user["role"] == "reviewer" else "applicant", event_type, json.dumps(details, ensure_ascii=False), utc_now()),
    )
    get_db().commit()


def get_application_events(application_id: int) -> list[dict]:
    rows = get_db().execute(
        "SELECT e.*, u.email AS actor_email FROM application_events e LEFT JOIN users u ON u.id = e.actor_user_id WHERE e.application_id = ? ORDER BY e.id DESC",
        (application_id,),
    ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        item["details"] = json.loads(item.pop("details_json") or "{}")
        result.append(item)
    return result


def update_reviewer_decision(application_id: int, decision: str, note: str, reviewer_id: int) -> None:
    db = get_db()
    db.execute(
        "UPDATE identity_verifications SET reviewer_decision = ?, reviewer_note = ?, reviewed_at = ? WHERE id = (SELECT MAX(id) FROM identity_verifications WHERE application_id = ?)",
        (decision, note, utc_now(), application_id),
    )
    status = {
        "APPROVED": "identity_verified_by_reviewer",
        "REJECTED": "identity_review_rejected",
        "NEEDS_MORE_INFO": "identity_more_info_required",
    }[decision]
    db.execute("UPDATE applications SET status = ?, updated_at = ? WHERE id = ?", (status, utc_now(), application_id))
    db.commit()


def reviewer_required(view):
    @wraps(view)
    def wrapped_view(**kwargs):
        if g.user is None:
            flash("Please log in to continue.", "error")
            return redirect(url_for("login", next=request.path))
        if g.user["role"] != "reviewer":
            return ("Reviewer access required", 403)
        return view(**kwargs)
    return wrapped_view


def add_identity_manual_review(result: dict, identity_result: dict) -> dict:
    """Keep policy calculations visible without making a biometric refusal.

    The applicant-facing wording deliberately avoids exposing the reviewer
    workflow. Reviewer handling remains available in the protected dashboard.
    """
    return {
        **result,
        "decision": "identity_verification_pending",
        "status": "Identity verification pending",
        "identity_verification_status": identity_result.get("status", MANUAL_REVIEW_REQUIRED),
        "reasons": [
            "Facial verification was not conclusive; the application is not automatically rejected.",
            *result.get("reasons", []),
        ],
    }


def clear_temporary_documents() -> None:
    application = get_current_application() if g.user else None
    if application:
        remove_document_directory(application["document_key"])


def init_database(app: Flask) -> None:
    database = Path(app.config["DATABASE"])
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'applicant',
                created_at TEXT NOT NULL
            )
            """
        )
        columns = {row[1] for row in db.execute("PRAGMA table_info(users)").fetchall()}
        if "role" not in columns:
            db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'applicant'")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id),
                loan_type TEXT NOT NULL DEFAULT 'personal',
                age INTEGER NOT NULL,
                employment TEXT NOT NULL,
                monthly_income REAL NOT NULL,
                monthly_expenses REAL NOT NULL,
                existing_loan_payments REAL NOT NULL,
                requested_amount REAL NOT NULL,
                repayment_months INTEGER NOT NULL,
                document_key TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'draft',
                eligibility_result_json TEXT,
                eligibility_response_json TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        application_columns = {row[1] for row in db.execute("PRAGMA table_info(applications)").fetchall()}
        if "loan_type" not in application_columns:
            db.execute("ALTER TABLE applications ADD COLUMN loan_type TEXT NOT NULL DEFAULT 'personal'")
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS application_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL REFERENCES applications(id),
                category TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                file_type TEXT NOT NULL,
                size INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(application_id, category)
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS identity_details (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL UNIQUE REFERENCES applications(id),
                fields_json TEXT NOT NULL,
                ocr_status TEXT NOT NULL,
                ocr_confidence REAL NOT NULL DEFAULT 0,
                warnings_json TEXT NOT NULL,
                confirmed INTEGER NOT NULL DEFAULT 0,
                confirmed_at TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS identity_verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL REFERENCES applications(id),
                status TEXT NOT NULL,
                message TEXT NOT NULL,
                model TEXT,
                detector TEXT,
                distance_metric TEXT,
                similarity REAL,
                distance REAL,
                threshold REAL,
                anti_spoofing INTEGER NOT NULL DEFAULT 0,
                quality_json TEXT NOT NULL,
                capture_stored_name TEXT,
                alternative_workflow TEXT,
                reviewer_decision TEXT,
                reviewer_note TEXT,
                reviewed_at TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS application_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL REFERENCES applications(id),
                actor_user_id INTEGER REFERENCES users(id),
                actor_role TEXT NOT NULL,
                event_type TEXT NOT NULL,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        db.execute("CREATE INDEX IF NOT EXISTS idx_applications_user_updated ON applications(user_id, updated_at)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_events_application ON application_events(application_id, created_at)")
        db.commit()


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(current_app().config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


def close_db(_error: BaseException | None = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def current_app() -> Flask:
    # Keeping this tiny wrapper makes the helper functions easy to test.
    from flask import current_app as flask_current_app

    return flask_current_app


def csrf_token() -> str:
    token = session.get("csrf_token")
    if token is None:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def valid_csrf(token: str | None) -> bool:
    return bool(token) and secrets.compare_digest(token, session.get("csrf_token", ""))


def login_required(view):
    @wraps(view)
    def wrapped_view(**kwargs):
        if g.user is None:
            flash("Please log in to continue.", "error")
            return redirect(url_for("login", next=request.path))
        return view(**kwargs)

    return wrapped_view


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
