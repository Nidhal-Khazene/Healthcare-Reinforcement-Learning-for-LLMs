"""Health and model metadata endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas import HealthResponse, ModelInfoResponse

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    """Return backend health, Hugging Face model readiness, and DB count."""
    db = request.app.state.db
    model_service = request.app.state.model_service
    total_predictions = db.count_predictions()

    return HealthResponse(
        status="ok" if model_service.last_error is None else "degraded",
        model_id=model_service.model_id,
        model_loaded=model_service.is_loaded,
        device=model_service.device,
        total_predictions=total_predictions,
        error=model_service.last_error,
    )


@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info(request: Request) -> ModelInfoResponse:
    """Return metadata for the locally loaded RL-trained PubMedQA model."""
    model_service = request.app.state.model_service

    return ModelInfoResponse(
        model_id=model_service.model_id,
        hub_url=f"https://huggingface.co/{model_service.model_id}",
        task="Medical Research Question Answering (PubMedQA — Option 2: Healthcare)",
        dataset="PubMedQA (question + context -> yes / no / maybe)",
        reward_function="Binary exact-match reward: 1 if final answer is correct, 0 otherwise",
        labels=["yes", "no", "maybe"],
        model_loaded=model_service.is_loaded,
        device=model_service.device,
        dtype=model_service.dtype_name,
        load_time_seconds=model_service.load_time_seconds,
    )
