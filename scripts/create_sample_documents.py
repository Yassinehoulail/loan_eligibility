"""Create three synthetic PDFs for manually testing the document upload step."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "sample_documents"


def make_pdf(filename: str, title: str, lines: list[str]) -> None:
    path = OUTPUT_DIR / filename
    pdf = canvas.Canvas(str(path), pagesize=A4)
    _width, height = A4
    pdf.setTitle(title)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(64, height - 76, title)
    pdf.setFont("Helvetica", 10)
    pdf.setFillColorRGB(0.35, 0.4, 0.38)
    y = height - 112
    for line in lines:
        pdf.drawString(64, y, line)
        y -= 21
    pdf.setFont("Helvetica-Oblique", 9)
    pdf.drawString(64, 64, "FICTIONAL TEST DOCUMENT - CLEARPATH LOANS LEARNING PROJECT")
    pdf.save()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_pdf(
        "fictional_identity.pdf",
        "Fictional Identity Document",
        [
            "Name: Sam Taylor",
            "CIN number: TEST-ID-2026-001",
            "This identity document is synthetic and for upload testing only.",
        ],
    )
    make_pdf(
        "fictional_income_proof.pdf",
        "Fictional Proof of Income",
        [
            "Applicant: Sam Taylor",
            "Employer: Example Studio SARL",
            "Monthly income: 12,000 MAD",
            "This income document is synthetic and for upload testing only.",
        ],
    )
    make_pdf(
        "fictional_bank_statement.pdf",
        "Fictional Bank Statement",
        [
            "Account holder: Sam Taylor",
            "Statement period: October 2026",
            "This bank statement is synthetic and for upload testing only.",
        ],
    )


if __name__ == "__main__":
    main()
