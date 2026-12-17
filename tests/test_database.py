"""Unit tests for the SQLite persistence layer and Option 2 reward computation."""

from __future__ import annotations

from pathlib import Path

from backend.database import Database, compute_option2_reward


def test_compute_option2_reward() -> None:
    assert compute_option2_reward("yes", "yes") == 1
    assert compute_option2_reward("no", "no") == 1
    assert compute_option2_reward("maybe", "maybe") == 1
    assert compute_option2_reward("yes", "no") == 0
    assert compute_option2_reward("no", "maybe") == 0
    assert compute_option2_reward("yes", None) is None


def test_database_crud_and_stats(tmp_path: Path) -> None:
    db = Database(tmp_path / "test_pubmedqa.db")
    db.init_db()

    assert db.count_predictions() == 0
    empty_stats = db.get_stats()
    assert empty_stats.total_predictions == 0
    assert empty_stats.accuracy is None

    rec1 = db.create_prediction(
        question="Does drug A reduce mortality?",
        context="In a randomized trial, drug A significantly reduced mortality (P < 0.01).",
        predicted_answer="yes",
        explanation="The trial demonstrated a significant reduction in mortality.",
        raw_response="Answer: yes\n\nThe trial demonstrated a significant reduction in mortality.",
        model_id="tahabelachi/pubmedqa-grpo-qwen0.5b",
        device="cpu",
        latency_ms=420.5,
        max_new_tokens=128,
        ground_truth="yes",
    )
    assert rec1.id == 1
    assert rec1.reward == 1

    rec2 = db.create_prediction(
        question="Does vitamin X prevent fractures?",
        context="Evidence across cohorts was mixed and statistically inconclusive.",
        predicted_answer="no",
        explanation="No consistent fracture reduction was established.",
        raw_response="Answer: no\n\nNo consistent fracture reduction was established.",
        model_id="tahabelachi/pubmedqa-grpo-qwen0.5b",
        device="cpu",
        latency_ms=580.5,
        max_new_tokens=128,
    )
    assert rec2.ground_truth is None
    assert rec2.reward is None

    # Update feedback on rec2 -> Option 2 reward = 0 (predicted 'no', ground truth 'maybe')
    updated = db.update_feedback(rec2.id, "maybe")
    assert updated is not None
    assert updated.ground_truth == "maybe"
    assert updated.reward == 0

    # List & filter
    total_all, all_items = db.list_predictions()
    assert total_all == 2
    assert [item.id for item in all_items] == [rec2.id, rec1.id]

    total_yes, yes_items = db.list_predictions(answer="yes")
    assert total_yes == 1
    assert yes_items[0].id == rec1.id

    total_search, search_items = db.list_predictions(search="fractures")
    assert total_search == 1
    assert search_items[0].id == rec2.id

    # Stats check
    stats = db.get_stats()
    assert stats.total_predictions == 2
    assert stats.answer_distribution == {"yes": 1, "no": 1, "maybe": 0}
    assert stats.average_latency_ms == 500.5
    assert stats.evaluated_count == 2
    assert stats.correct_count == 1
    assert stats.accuracy == 0.5

    # Delete single & clear
    assert db.delete_prediction(rec1.id) is True
    assert db.delete_prediction(rec1.id) is False
    assert db.count_predictions() == 1
    assert db.clear_predictions() == 1
    assert db.count_predictions() == 0
