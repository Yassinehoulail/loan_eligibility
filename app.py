"""Loan application learning project: account creation and authentication."""

from __future__ import annotations

import os
import secrets
import sqlite3
import math
import shutil
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from eligibility import evaluate_eligibility, required_document_specs, normalize_employment
from rag import generate_rag_response


BASE_DIR = Path(__file__).resolve().parent
DATABASE_PATH = Path(os.environ.get("LOAN_DATABASE", BASE_DIR / "data" / "loan.db"))
TEMP_DOCUMENTS_PATH = BASE_DIR / "data" / "tmp_documents"
ALLOWED_DOCUMENT_TYPES = {"pdf", "png", "jpg", "jpeg"}
MAX_DOCUMENT_SIZE = 10 * 1024 * 1024


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(__name__)
    app.config.from_mapping(
        SECRET_KEY=os.environ.get("LOAN_SECRET_KEY", "dev-only-change-me"),
        DATABASE=str(DATABASE_PATH),
        TEMP_DOCUMENTS_PATH=str(TEMP_DOCUMENTS_PATH),
        MAX_DOCUMENT_SIZE=MAX_DOCUMENT_SIZE,
        MAX_CONTENT_LENGTH=32 * 1024 * 1024,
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

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        if user_id is None:
            g.user = None
        else:
            g.user = get_db().execute(
                "SELECT id, name, email, created_at FROM users WHERE id = ?", (user_id,)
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
        return render_template("dashboard.html")

    @app.route("/application", methods=("GET", "POST"))
    @login_required
    def loan_application():
        application = session.get("loan_application", {})

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("application.html", application=request.form), 400

            application, error = validate_loan_application(request.form)
            if error:
                flash(error, "error")
                return render_template("application.html", application=request.form)

            # Temporary session storage for this learning step. Permanent database
            # storage will be added after the application flow is complete.
            session["loan_application"] = application
            flash("Application information saved.", "success")
            return redirect(url_for("loan_application"))

        return render_template("application.html", application=application)

    @app.route("/documents", methods=("GET", "POST"))
    @login_required
    def documents():
        if "loan_application" not in session:
            flash("Complete your loan application before uploading documents.", "error")
            return redirect(url_for("loan_application"))

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template(
                    "documents.html",
                    documents=session.get("documents", {}),
                    document_specs=required_document_specs(session["loan_application"]),
                ), 400

            document_specs = required_document_specs(session["loan_application"])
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
                    documents=session.get("documents", {}),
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
                    documents=session.get("documents", {}),
                    document_specs=document_specs,
                )

            document_key = session.get("document_key") or secrets.token_urlsafe(24)
            target_directory = Path(app.config["TEMP_DOCUMENTS_PATH"]) / document_key
            target_directory.parent.mkdir(parents=True, exist_ok=True)
            if target_directory.exists():
                shutil.rmtree(target_directory)
            target_directory.mkdir()

            saved_documents = {}
            try:
                for name, file in uploaded_files.items():
                    content = file.read()
                    if len(content) > app.config["MAX_DOCUMENT_SIZE"]:
                        raise DocumentUploadError(
                            f"Each document must be 10 MB or smaller. '{file.filename}' is too large."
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
                    documents=session.get("documents", {}),
                    document_specs=document_specs,
                )

            session["document_key"] = document_key
            session["documents"] = saved_documents
            flash("Documents saved for this session.", "success")
            return redirect(url_for("documents"))

        return render_template(
            "documents.html",
            documents=session.get("documents", {}),
            document_specs=required_document_specs(session["loan_application"]),
        )

    @app.route("/eligibility", methods=("GET", "POST"))
    @login_required
    def eligibility():
        if "loan_application" not in session:
            flash("Complete your loan application before checking eligibility.", "error")
            return redirect(url_for("loan_application"))
        if "documents" not in session:
            flash("Upload the required documents before checking eligibility.", "error")
            return redirect(url_for("documents"))

        if request.method == "POST":
            if not valid_csrf(request.form.get("csrf_token")):
                flash("Your form expired. Please try again.", "error")
                return render_template("eligibility.html", result=session.get("eligibility_result")), 400

            result = evaluate_eligibility(session["loan_application"], session["documents"])
            response = generate_rag_response(result)
            session["eligibility_result"] = result
            session["eligibility_response"] = response

        return render_template(
            "eligibility.html",
            result=session.get("eligibility_result"),
            generated_response=session.get("eligibility_response"),
        )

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
        "employment": normalize_employment(form.get("employment")),
        "monthly_income": monthly_income,
        "monthly_expenses": monthly_expenses,
        "existing_loan_payments": existing_loan_payments,
        "requested_amount": requested_amount,
        "repayment_months": repayment_months,
    }, None


class DocumentUploadError(Exception):
    """A user-facing validation error for a temporary document upload."""


def clear_temporary_documents() -> None:
    document_key = session.get("document_key")
    if not document_key:
        return
    temp_root = Path(current_app().config["TEMP_DOCUMENTS_PATH"])
    target_directory = temp_root / document_key
    if target_directory.parent == temp_root and target_directory.exists():
        shutil.rmtree(target_directory)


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
                created_at TEXT NOT NULL
            )
            """
        )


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
