"""Prediction, SQLite history, feedback, and analytics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request, status

from backend.schemas import (
    FeedbackRequest,
    HistoryListResponse,
    PredictionRecord,
    PredictRequest,
    PubMedQALabel,
    StatsResponse,
)

router = APIRouter(prefix="/api", tags=["predictions"])


@router.post(
    "/predict",
    response_model=PredictionRecord,
    status_code=status.HTTP_201_CREATED,
)
def predict_pubmedqa(payload: PredictRequest, request: Request) -> PredictionRecord:
    """Run local inference with the RL-trained model and persist the result in SQLite."""
    db = request.app.state.db
    model_service = request.app.state.model_service

    try:
        result = model_service.predict(
            question=payload.question,
            context=payload.context,
            max_new_tokens=payload.max_new_tokens,
            do_sample=payload.do_sample,
            temperature=payload.temperature,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model inference failed: {exc}",
        ) from exc

    return db.create_prediction(
        question=payload.question,
        context=payload.context,
        predicted_answer=result.predicted_answer,
        explanation=result.explanation,
        raw_response=result.raw_response,
        model_id=result.model_id,
        device=result.device,
        latency_ms=result.latency_ms,
        max_new_tokens=payload.max_new_tokens,
        ground_truth=payload.ground_truth,
    )


@router.get("/history", response_model=HistoryListResponse)
def list_history(
    request: Request,
    answer: PubMedQALabel | None = Query(
        default=None,
        description="Filter history by predicted label (yes, no, maybe).",
    ),
    search: str | None = Query(
        default=None,
        max_length=200,
        description="Case-insensitive substring search in question, context, or explanation.",
    ),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> HistoryListResponse:
    """List past PubMedQA predictions stored in SQLite."""
    db = request.app.state.db
    total, items = db.list_predictions(
        answer=answer,
        search=search,
        limit=limit,
        offset=offset,
    )
    return HistoryListResponse(total=total, items=items)


@router.get("/history/{prediction_id}", response_model=PredictionRecord)
def get_history_item(prediction_id: int, request: Request) -> PredictionRecord:
    """Fetch a single prediction record by ID."""
    db = request.app.state.db
    record = db.get_prediction(prediction_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction {prediction_id} not found.",
        )
    return record


@router.patch("/history/{prediction_id}/feedback", response_model=PredictionRecord)
def update_feedback(
    prediction_id: int,
    payload: FeedbackRequest,
    request: Request,
) -> PredictionRecord:
    """Record ground truth for a prediction and compute the Option 2 binary reward."""
    db = request.app.state.db
    updated = db.update_feedback(prediction_id, payload.ground_truth)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction {prediction_id} not found.",
        )
    return updated


@router.delete("/history/{prediction_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_history_item(prediction_id: int, request: Request) -> None:
    """Delete a single prediction record by ID."""
    db = request.app.state.db
    deleted = db.delete_prediction(prediction_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Prediction {prediction_id} not found.",
        )


@router.delete("/history")
def clear_history(request: Request) -> dict[str, int]:
    """Delete all stored prediction records."""
    db = request.app.state.db
    deleted_count = db.clear_predictions()
    return {"deleted": deleted_count}


@router.get("/stats", response_model=StatsResponse)
def get_stats(request: Request) -> StatsResponse:
    """Return aggregate statistics and Option 2 reward accuracy from SQLite."""
    db = request.app.state.db
    return db.get_stats()
