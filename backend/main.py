"""FastAPI application factory and entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, settings as default_settings
from backend.database import Database
from backend.routers.health import router as health_router
from backend.routers.predictions import router as predictions_router
from backend.services.model_service import PubMedQAModelService

logger = logging.getLogger("medrl.backend")


def create_app(
    *,
    app_settings: Settings | None = None,
    database: Database | None = None,
    model_service: PubMedQAModelService | None = None,
) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    cfg = app_settings or default_settings
    db = database or Database(cfg.database_path)
    service = model_service or PubMedQAModelService(
        model_id=cfg.model_id,
        preferred_device=cfg.model_device,
        max_input_tokens=cfg.max_input_tokens,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        db.init_db()
        if cfg.load_model_on_startup and not service.is_loaded:
            try:
                logger.info("Loading Hugging Face model '%s'...", service.model_id)
                service.load()
                logger.info(
                    "Model '%s' loaded on %s in %.2fs",
                    service.model_id,
                    service.device,
                    service.load_time_seconds or 0.0,
                )
            except Exception as exc:  # pragma: no cover - surfaced via /api/health
                logger.exception("Failed to load model on startup: %s", exc)
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "FastAPI backend for PubMedQA medical question answering powered locally "
            "by our GRPO RL-trained model (`tahabelachi/pubmedqa-grpo-qwen0.5b`)."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.db = db
    app.state.model_service = service

    app.include_router(health_router)
    app.include_router(predictions_router)

    @app.get("/", tags=["root"])
    def root() -> dict[str, str]:
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "model_id": service.model_id,
            "docs": "/docs",
        }

    return app


app = create_app()
