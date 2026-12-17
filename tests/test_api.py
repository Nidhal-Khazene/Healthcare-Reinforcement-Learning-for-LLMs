"""Integration tests for the FastAPI REST endpoints with SQLite persistence."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import Database
from backend.main import create_app
from backend.services.model_service import InferenceResult


class StubModelService:
    """Fast deterministic stub matching PubMedQAModelService for API tests."""

    def __init__(self) -> None:
        self.model_id = "tahabelachi/pubmedqa-grpo-qwen0.5b"
        self.is_loaded = True
        self.device = "cpu"
        self.dtype_name = "float32"
        self.load_time_seconds = 0.05
        self.last_error = None

    def load(self) -> None:
        self.is_loaded = True

    def predict(
        self,
        *,
        question: str,
        context: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.7,
    ) -> InferenceResult:
        lower = context.lower()
        if "did not" in lower or "no significant" in lower:
            label = "no"
        elif "inconclusive" in lower:
            label = "maybe"
        else:
            label = "yes"

        raw = f"Answer: {label}\n\nStubbed rationale based on context length {len(context)}."
        return InferenceResult(
            predicted_answer=label,  # type: ignore[arg-type]
            explanation=f"Stubbed rationale based on context length {len(context)}.",
            raw_response=raw,
            model_id=self.model_id,
            device="cpu",
            latency_ms=12.5,
        )


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        database_path=tmp_path / "api_test.db",
        load_model_on_startup=False,
    )
    db = Database(cfg.database_path)
    app = create_app(app_settings=cfg, database=db, model_service=StubModelService())  # type: ignore[arg-type]
    return TestClient(app)


def test_health_and_model_info(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert root.json()["model_id"] == "tahabelachi/pubmedqa-grpo-qwen0.5b"

        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["total_predictions"] == 0

        info = client.get("/api/model-info")
        assert info.status_code == 200
        assert info.json()["hub_url"] == "https://huggingface.co/tahabelachi/pubmedqa-grpo-qwen0.5b"


def test_predict_history_feedback_stats_and_delete(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # 1. Create a prediction with ground truth
        resp1 = client.post(
            "/api/predict",
            json={
                "question": "Does treatment improve survival?",
                "context": "Patients receiving treatment had significantly higher 5-year survival.",
                "ground_truth": "yes",
            },
        )
        assert resp1.status_code == 201
        rec1 = resp1.json()
        assert rec1["predicted_answer"] == "yes"
        assert rec1["reward"] == 1

        # 2. Create a second prediction without ground truth
        resp2 = client.post(
            "/api/predict",
            json={
                "question": "Does intervention reduce pain?",
                "context": "There was no significant reduction in pain compared to placebo.",
            },
        )
        assert resp2.status_code == 201
        rec2 = resp2.json()
        assert rec2["predicted_answer"] == "no"
        assert rec2["reward"] is None

        # 3. Record feedback -> mismatch yields Option 2 reward 0
        fb = client.patch(
            f"/api/history/{rec2['id']}/feedback",
            json={"ground_truth": "maybe"},
        )
        assert fb.status_code == 200
        assert fb.json()["reward"] == 0

        # 4. List & filter history
        hist_all = client.get("/api/history").json()
        assert hist_all["total"] == 2
        hist_no = client.get("/api/history", params={"answer": "no"}).json()
        assert hist_no["total"] == 1
        assert hist_no["items"][0]["id"] == rec2["id"]

        # 5. Get single item & stats
        single = client.get(f"/api/history/{rec1['id']}")
        assert single.status_code == 200
        assert single.json()["question"] == "Does treatment improve survival?"

        stats = client.get("/api/stats").json()
        assert stats["total_predictions"] == 2
        assert stats["answer_distribution"] == {"yes": 1, "no": 1, "maybe": 0}
        assert stats["evaluated_count"] == 2
        assert stats["correct_count"] == 1
        assert stats["accuracy"] == 0.5

        # 6. Delete item and verify 404
        deleted = client.delete(f"/api/history/{rec1['id']}")
        assert deleted.status_code == 204
        assert client.get(f"/api/history/{rec1['id']}").status_code == 404

        # 7. Clear remaining
        cleared = client.delete("/api/history")
        assert cleared.status_code == 200
        assert cleared.json() == {"deleted": 1}


def test_predict_validation_errors(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        resp = client.post(
            "/api/predict",
            json={"question": "   ", "context": "short"},
        )
        assert resp.status_code == 422
