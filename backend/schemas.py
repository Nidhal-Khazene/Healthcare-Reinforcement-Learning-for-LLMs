"""Pydantic schemas for FastAPI request validation and API responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

PubMedQALabel = Literal["yes", "no", "maybe"]


class PredictRequest(BaseModel):
    """Input payload for submitting a medical question and context."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Medical research question to answer (yes, no, or maybe).",
    )
    context: str = Field(
        ...,
        min_length=10,
        max_length=12000,
        description="Abstract or clinical research context supporting the question.",
    )
    max_new_tokens: int = Field(
        default=128,
        ge=8,
        le=512,
        description="Maximum number of tokens to generate.",
    )
    do_sample: bool = Field(
        default=False,
        description="Use sampling instead of deterministic greedy decoding.",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.1,
        le=1.5,
        description="Sampling temperature (used only when do_sample=True).",
    )
    ground_truth: PubMedQALabel | None = Field(
        default=None,
        description="Optional known PubMedQA label to compute the binary Option 2 reward.",
    )

    @field_validator("question", "context")
    @classmethod
    def strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class PredictionRecord(BaseModel):
    """Stored prediction record returned by prediction and history endpoints."""

    id: int
    question: str
    context: str
    predicted_answer: PubMedQALabel
    explanation: str
    raw_response: str
    model_id: str
    device: str
    latency_ms: float
    max_new_tokens: int
    ground_truth: PubMedQALabel | None = None
    reward: int | None = None
    created_at: str


class FeedbackRequest(BaseModel):
    """Payload to attach or update a ground-truth label on an existing prediction."""

    ground_truth: PubMedQALabel = Field(
        ...,
        description="Ground-truth PubMedQA answer ('yes', 'no', or 'maybe').",
    )


class HistoryListResponse(BaseModel):
    """Paginated list of stored prediction records."""

    total: int
    items: list[PredictionRecord]


class StatsResponse(BaseModel):
    """Aggregate usage and evaluation metrics computed from SQLite history."""

    total_predictions: int
    answer_distribution: dict[PubMedQALabel, int]
    average_latency_ms: float
    evaluated_count: int
    correct_count: int
    accuracy: float | None = None


class HealthResponse(BaseModel):
    """Service health and model readiness payload."""

    status: Literal["ok", "degraded"]
    model_id: str
    model_loaded: bool
    device: str | None = None
    total_predictions: int
    error: str | None = None


class ModelInfoResponse(BaseModel):
    """Metadata describing the locally loaded RL-trained model."""

    model_id: str
    hub_url: str
    task: str
    dataset: str
    reward_function: str
    labels: list[PubMedQALabel]
    model_loaded: bool
    device: str | None = None
    dtype: str | None = None
    load_time_seconds: float | None = None
