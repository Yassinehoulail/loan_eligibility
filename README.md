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
4. Confirm each file is limited to 10 MB and successful uploads show their filenames.

Flask's default session is a signed browser cookie, so 10 MB file contents are kept in an ignored temporary per-session folder while the session stores only upload metadata. This is prototype storage, not permanent or production document storage.

## Step 4 acceptance flow

1. Complete the loan application using a simple employment category.
2. Upload exactly three files: identity document, proof of income, and bank statement.
3. Open **Check policy gates** and review the retrieved policy-grounded response.

This version uses the Simple project policy: 18+ applicants, 2,000–100,000 MAD, 6–60 months, a configurable 12% annual rate, a 40% payment ratio, and income remaining after expenses and payments. Python calculates Approved, Refused, or Manual review; RAG explains that structured result from the policy text without changing it.
