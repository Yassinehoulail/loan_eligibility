"""Small local retrieval-and-generation layer for policy-grounded responses.

The retrieval step reads only configured local policy notes. The current generator
is deterministic so the app cannot silently invent a bank decision. An LLM can
be connected later behind the same function, with the structured decision and
retrieved passages kept read-only.
"""

from __future__ import annotations

import re
from pathlib import Path


POLICY_DIRECTORY = Path(__file__).resolve().parent / "policy_docs"


SOURCE_LABELS = {
    "project_policy.md": "Simple project policy",
}


def retrieve_policy_passages(query: str, top_k: int = 4) -> list[dict]:
    terms = {term.lower() for term in re.findall(r"[a-zA-ZÀ-ÿ0-9]+", query) if len(term) > 2}
    best_by_source = {}
    for path in sorted(POLICY_DIRECTORY.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        for section in re.split(r"\n(?=##? )", content):
            normalized = section.lower()
            score = sum(normalized.count(term) for term in terms)
            if score:
                candidate = {
                    "source": path.name,
                    "label": SOURCE_LABELS.get(path.name, path.stem.replace("_", " ").title()),
                    "text": section.strip(),
                    "score": score,
                }
                current = best_by_source.get(path.name)
                if current is None or candidate["score"] > current["score"]:
                    best_by_source[path.name] = candidate

    passages = list(best_by_source.values())
    passages.sort(key=lambda item: (-item["score"], item["source"]))
    return passages[:top_k]


def generate_rag_response(structured_result: dict) -> dict:
    """Generate a policy-grounded applicant response from a structured result."""
    query = " ".join(
        [
            structured_result.get("bank", ""),
            structured_result.get("product", ""),
            *structured_result.get("reasons", []),
        ]
    )
    passages = retrieve_policy_passages(query)
    status = structured_result.get("status", "Manual review required")
    reasons = structured_result.get("reasons", [])

    if status == "Manual review required":
        opening = (
            "Your application cannot receive a final approval or refusal from this system yet. "
            "It requires manual review by the bank's authorized credit process."
        )
    else:
        opening = f"Application status: {status}."

    reason_text = " ".join(reasons)
    # Keep the applicant-facing response concise; retrieved passages stay internal.
    source_labels = [passage["label"] for passage in passages]
    if not source_labels:
        source_labels = ["configured bank policy notes"]
    source_text = ", ".join(source_labels) if source_labels else "the configured policy notes"
    response_text = f"{opening} {reason_text} The explanation is grounded in {source_text}."

    return {
        "text": response_text,
        "sources": source_labels,
        "mode": "local-policy-grounded",
    }
