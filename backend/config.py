"""Application configuration for the MedRL PubMedQA backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "pubmedqa.db"
DEFAULT_MODEL_ID = "tahabelachi/pubmedqa-grpo-qwen0.5b"


def _parse_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    app_name: str = "MedRL PubMedQA API"
    app_version: str = "1.0.0"
    model_id: str = DEFAULT_MODEL_ID
    model_device: str = "auto"  # "auto", "cuda", "mps", or "cpu"
    database_path: Path = DEFAULT_DB_PATH
    load_model_on_startup: bool = True
    default_max_new_tokens: int = 128
    max_input_tokens: int = 1536
    cors_origins: tuple[str, ...] = ("*",)

    @classmethod
    def from_env(cls) -> Settings:
        db_raw = os.getenv("DATABASE_PATH")
        cors_raw = os.getenv("CORS_ORIGINS", "*")
        cors_origins = tuple(
            origin.strip() for origin in cors_raw.split(",") if origin.strip()
        ) or ("*",)

        return cls(
            model_id=os.getenv("MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID,
            model_device=os.getenv("MODEL_DEVICE", "auto").strip().lower() or "auto",
            database_path=Path(db_raw).expanduser() if db_raw else DEFAULT_DB_PATH,
            load_model_on_startup=_parse_bool(os.getenv("LOAD_MODEL_ON_STARTUP"), True),
            default_max_new_tokens=int(os.getenv("DEFAULT_MAX_NEW_TOKENS", "128")),
            max_input_tokens=int(os.getenv("MAX_INPUT_TOKENS", "1536")),
            cors_origins=cors_origins,
        )


settings = Settings.from_env()
