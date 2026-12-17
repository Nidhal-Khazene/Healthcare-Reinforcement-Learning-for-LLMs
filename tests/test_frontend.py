"""UI smoke tests for the Streamlit frontend using Streamlit AppTest."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "frontend" / "app.py"


def test_streamlit_app_renders_offline_backend() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception


def test_streamlit_app_renders_all_tabs_with_online_backend() -> None:
    sample_record = {
        "id": 1,
        "question": "Does treatment improve survival?",
        "context": "A randomized trial showed significantly improved 5-year survival.",
        "predicted_answer": "yes",
        "explanation": "The trial demonstrated significantly higher survival.",
        "raw_response": "Answer: yes\n\nThe trial demonstrated significantly higher survival.",
        "model_id": "tahabelachi/pubmedqa-grpo-qwen0.5b",
        "device": "mps",
        "latency_ms": 380.0,
        "max_new_tokens": 128,
        "ground_truth": "yes",
        "reward": 1,
        "created_at": "2026-12-17T16:00:00+00:00",
    }
    health_payload = {
        "status": "ok",
        "model_id": "tahabelachi/pubmedqa-grpo-qwen0.5b",
        "model_loaded": True,
        "device": "mps",
        "total_predictions": 1,
        "error": None,
    }
    stats_payload = {
        "total_predictions": 1,
        "answer_distribution": {"yes": 1, "no": 0, "maybe": 0},
        "average_latency_ms": 380.0,
        "evaluated_count": 1,
        "correct_count": 1,
        "accuracy": 1.0,
    }
    history_payload = {"total": 1, "items": [sample_record]}
    model_info_payload = {
        "model_id": "tahabelachi/pubmedqa-grpo-qwen0.5b",
        "hub_url": "https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b",
        "task": "Medical Research Question Answering (PubMedQA — Option 2: Healthcare)",
        "dataset": "PubMedQA (question + context -> yes / no / maybe)",
        "reward_function": "Binary exact-match reward: 1 if final answer is correct, 0 otherwise",
        "labels": ["yes", "no", "maybe"],
        "model_loaded": True,
        "device": "mps",
        "dtype": "float16",
        "load_time_seconds": 1.15,
    }

    with (
        patch("frontend.api_client.MedRLApiClient.get_health", return_value=health_payload),
        patch("frontend.api_client.MedRLApiClient.get_stats", return_value=stats_payload),
        patch("frontend.api_client.MedRLApiClient.get_history", return_value=history_payload),
        patch("frontend.api_client.MedRLApiClient.get_model_info", return_value=model_info_payload),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.session_state["last_prediction"] = sample_record
        at.run()
        assert not at.exception
        assert not at.error
