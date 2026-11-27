# Simple project policy

This is the approved policy text for the learning project. It is not a real bank's official policy or a real loan offer.

## Completeness

- Missing or invalid application information requires **Manual review**.
- Missing one or more of the three required documents requires **Manual review**.
- Required documents: identity document, proof of income, and bank statement.

## Eligibility rules

- Applicant must be at least 18 years old.
- Requested amount must be between 2,000 and 100,000 MAD.
- Repayment period must be between 6 and 60 months.
- Estimate the monthly payment using a configurable 12% annual interest rate.
- Existing monthly payments plus the estimated new payment must be no more than 40% of monthly income.
- Monthly income must still cover monthly expenses, existing payments, and the estimated new payment.

## Outcomes

- If all rules pass: **Approved under project policy**.
- If an eligibility rule fails: **Refused under project policy**.
- If application information or required documents are missing or invalid: **Manual review required**.

Python calculates the structured outcome. RAG may explain that outcome using this policy text, but it must not change the outcome or invent additional rules.
