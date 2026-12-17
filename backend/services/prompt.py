"""Prompt construction and structured answer parsing for PubMedQA inference."""

from __future__ import annotations

import re

from backend.schemas import PubMedQALabel

SYSTEM_PROMPT = (
    "You are a medical question answering assistant. Based ONLY on the provided context, "
    "answer the question with 'yes', 'no', or 'maybe'."
)

_EXPLICIT_ANSWER_RE = re.compile(
    r"(?is)^(?:\s*(?:final\s+)?answer\s*[:\-]\s*|<answer>\s*)(yes|no|maybe)\b(?:\s*</answer>)?[\s\.\:\-\n]*"
)
_INLINE_EXPLICIT_RE = re.compile(
    r"(?i)(?:(?:final\s+)?answer\s*[:\-]\s*|<answer>\s*)(yes|no|maybe)\b"
)
_LEADING_LABEL_RE = re.compile(r"(?is)^\s*(yes|no|maybe)\b[\s\.\,\:\-\n]*")
_ANY_LABEL_RE = re.compile(r"(?i)\b(yes|no|maybe)\b")
_EXPLANATION_PREFIX_RE = re.compile(r"(?i)^(?:explanation|rationale|reasoning)\s*[:\-]\s*")


def build_chat_messages(question: str, context: str) -> list[dict[str, str]]:
    """Construct the Qwen chat messages that yield grounded PubMedQA verdicts."""
    clean_context = context.strip()
    clean_question = question.strip()
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Context: {clean_context}\n\n"
                f"Question: {clean_question}\n\n"
                "Respond with 'Answer: yes', 'Answer: no', or 'Answer: maybe' "
                "and a short explanation."
            ),
        },
    ]


def _clean_explanation(text: str, label: PubMedQALabel) -> str:
    cleaned = _EXPLANATION_PREFIX_RE.sub("", text.strip()).strip()
    if cleaned:
        return cleaned
    return f"Model predicted '{label}' based on the provided medical research context."


def parse_model_output(raw_response: str) -> tuple[PubMedQALabel, str]:
    """Extract a canonical ('yes' | 'no' | 'maybe') label and explanation from raw text."""
    text = (raw_response or "").strip()
    if not text:
        return "maybe", "The model did not generate an output for this input."

    # 1. Leading "Answer: yes|no|maybe" or "<answer>yes</answer>"
    match = _EXPLICIT_ANSWER_RE.match(text)
    if match:
        label = match.group(1).lower()
        remainder = text[match.end() :].strip()
        return label, _clean_explanation(remainder, label)  # type: ignore[return-value]

    # 2. Leading bare verdict word ("Yes. ...", "No, because...", "Maybe\n...")
    match = _LEADING_LABEL_RE.match(text)
    if match:
        label = match.group(1).lower()
        remainder = text[match.end() :].strip()
        return label, _clean_explanation(remainder, label)  # type: ignore[return-value]

    # 3. Inline "Final answer: yes" / "Answer: no" anywhere in the response
    match = _INLINE_EXPLICIT_RE.search(text)
    if match:
        label = match.group(1).lower()
        return label, _clean_explanation(text, label)  # type: ignore[return-value]

    # 4. Fallback: first standalone occurrence of yes/no/maybe
    match = _ANY_LABEL_RE.search(text)
    if match:
        label = match.group(1).lower()
        return label, _clean_explanation(text, label)  # type: ignore[return-value]

    # 5. Safe fallback when no explicit label token appears
    return "maybe", _clean_explanation(text, "maybe")
