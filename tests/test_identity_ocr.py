from pathlib import Path

import identity_ocr


def test_identity_ocr_extracts_editable_fields(monkeypatch, tmp_path):
    def fake_ocr(_path: Path):
        return (
            ["ROYAUME DUMAROC", "YASSINE", "HOULAIL", "Ne le", "11.11.2003"],
            [0.9] * 5,
        ) if "recto" in _path.name else (
            ["Adresse LOT ZOUBIR IMM 279 NR 5 OULFA CASA", "Sexe", "MH", "BK727174"],
            [0.9] * 4,
        )

    monkeypatch.setattr(identity_ocr, "_ocr_path", fake_ocr)
    result = identity_ocr.extract_identity_fields(tmp_path / "recto.jpg", tmp_path / "verso.jpg")

    assert result["ocr_status"] == "OCR_COMPLETE"
    assert result["fields"] == {
        "first_name": "YASSINE",
        "last_name": "HOULAIL",
        "birth_date": "11.11.2003",
        "national_id_number": "BK727174",
        "address": "LOT ZOUBIR IMM 279 NR 5 OULFA CASA",
        "sex": "M",
    }
