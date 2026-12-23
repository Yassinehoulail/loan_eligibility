# ClearPath Loans

A learning project for a transparent loan application flow. The first milestones implement account creation, login, logout, a protected dashboard, and a temporary loan application form.

## Run locally

```powershell
python -m pip install -r requirements.txt
$env:LOAN_SECRET_KEY = "replace-this-with-a-random-development-secret"
python app.py
```

Open <http://127.0.0.1:5000>.

The SQLite database is created at `data/loan.db` on first run. Passwords are stored using Werkzeug's password hashing helpers, never as plain text. All data is fictional while developing.

## Step 1 acceptance flow

1. Open **Create account** and submit a name, email, and password of at least eight characters.
2. Log in with the new account.
3. Confirm that `/dashboard` shows the signed-in user's name and email.
4. Use **Log out**, then confirm `/dashboard` redirects to login.

## Step 2 acceptance flow

1. While logged in, open **Start your application** on the dashboard or visit `/application`.
2. Enter age, employment, income, expenses, existing payments, requested amount, and repayment period.
3. Confirm invalid ages, zero income, and zero requested amounts are rejected.
4. Submit valid values and confirm the page shows **Application information saved**.
5. Refresh or return to the dashboard; the form remains populated from the current session.

The application is stored temporarily in Flask's signed session cookie. It is not written to the database and does not make an eligibility decision. Supporting documents, Python eligibility rules, result explanations, and permanent application history are the next milestones.

## Step 3 acceptance flow

1. Complete and save the loan application first.
2. Open the document upload step and provide a fictional identity document, proof of income, and bank statement.
3. Confirm all three categories are required and only PDF, PNG, JPG, and JPEG extensions are accepted.
4. Confirm the CIN is limited to 20 MB, other documents to 10 MB, and successful uploads show their filenames.

Uploaded file contents are kept in an ignored temporary application folder while the database stores only short-lived document references and metadata. Session cookies store only the current application ID and CSRF state. This is prototype storage, not permanent or production document storage.

## Step 4 acceptance flow

1. Complete the loan application using a simple employment category.
2. Upload exactly three files: identity document, proof of income, and bank statement.
3. Open **Verify my identity** first, then review the retrieved policy-grounded response.

This version uses the Simple project policy: 18+ applicants, 2,000–100,000 MAD, 6–60 months, a configurable 12% annual rate, a 40% payment ratio, and income remaining after expenses and payments. Python calculates Approved, Refused, or Manual review; RAG explains that structured result from the policy text without changing it.

## Step 5 identity verification

After uploading the Moroccan national identity card, open **Verify my identity**. The application renders PDFs with PyMuPDF, detects the most prominent portrait without fixed CIN coordinates, and asks for a webcam capture. DeepFace uses RetinaFace for live-face detection and ArcFace embeddings with cosine distance; server-side anti-spoofing must pass before a match can be marked `VERIFIED`. Distances near the fixed threshold remain inconclusive and are shown to the applicant as an identity-verification retry state; clear mismatches become `NOT_VERIFIED`. The threshold is never lowered based on the age of the identity card.

If facial verification is inconclusive, the applicant can retry the capture. Policy calculations remain visible, but the result stays pending identity verification; a facial failure alone never produces an automatic loan refusal. Protected reviewer tools remain available for authorized staff.

## Step 6 age-gap evaluation

Use an authorized CSV, JSON, or JSONL manifest with `reference`, `live`, and `label` (`same` or `different`). Add `age_gap`, or provide `reference_age` and `live_age`, to group results into 0–4, 5–9, 10–14, and 15+ year gaps:

```powershell
python scripts/evaluate_biometric.py --manifest path\to\authorized_pairs.csv --output biometric-results.json
```

The report includes false match rate, false non-match rate, manual-review rate, quality signals, and the fixed thresholds by age-gap group. Static offline images cannot evaluate liveness, so the report explicitly marks liveness as not evaluated.

Identity images and the webcam capture are temporary files referenced by the application database. Loan applications, document metadata, OCR confirmation, verification attempts, reviewer decisions, and audit events are stored in SQLite. Face embeddings are not stored in the session or database. This is a prototype flow and is not a production banking KYC control; deployment requires consent, retention/deletion controls, access logging, encryption, bias and threshold validation, and an audited liveness provider.

## Step 7 identity details and reviewer workflow

The document step accepts separate CIN recto and verso uploads. RapidOCR creates an editable draft, then the applicant must confirm the extracted fields before face verification. OCR values are never treated as authoritative without confirmation.

Reviewer access is role-protected. Promote an existing local account with:

```powershell
python scripts/promote_reviewer.py reviewer@example.com
```

Then open `/reviewer`. The reviewer can inspect the recto, verso, extracted portrait, OCR fields, quality and liveness signals, verification history, and audit events before recording **Approve identity**, **Reject identity**, or **Request more information**.
