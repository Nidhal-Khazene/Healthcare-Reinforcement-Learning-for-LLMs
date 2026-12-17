"""Unit tests for prompt construction and PubMedQA response parsing."""

from __future__ import annotations

import pytest

from backend.services.prompt import build_chat_messages, parse_model_output


def test_build_chat_messages_structure() -> None:
    messages = build_chat_messages(
        question="  Does therapy improve survival?  ",
        context="  Survival increased by 15% in the treatment arm.  ",
    )
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Context: Survival increased by 15% in the treatment arm." in messages[1]["content"]
    assert "Question: Does therapy improve survival?" in messages[1]["content"]


@pytest.mark.parametrize(
    ("raw", "expected_label", "expected_substr"),
    [
        (
            "Answer: yes\n\nMitochondria aggregate near the nucleus during early PCD.",
            "yes",
            "Mitochondria aggregate",
        ),
        (
            "Answer: NO\n\nExplanation: No statistically significant reduction was observed.",
            "no",
            "No statistically significant reduction",
        ),
        (
            "Final answer: Maybe - Evidence across cohorts remains inconclusive.",
            "maybe",
            "Evidence across cohorts",
        ),
        (
            "Yes. Treatment reduced mortality significantly.",
            "yes",
            "Treatment reduced mortality",
        ),
        (
            "Answer: no",
            "no",
            "Model predicted 'no'",
        ),
        (
            "<answer>maybe</answer>\nFurther randomized trials are needed.",
            "maybe",
            "Further randomized trials",
        ),
        (
            "Based on the abstract, the final answer: yes due to P < 0.001.",
            "yes",
            "P < 0.001",
        ),
        (
            "",
            "maybe",
            "did not generate an output",
        ),
    ],
)
def test_parse_model_output_variants(
    raw: str,
    expected_label: str,
    expected_substr: str,
) -> None:
    label, explanation = parse_model_output(raw)
    assert label == expected_label
    assert expected_substr in explanation
