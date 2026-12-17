"""Local Hugging Face Transformers inference service for tahabelachi/pubmedqa-grpo-qwen0.5b."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend.schemas import PubMedQALabel
from backend.services.prompt import build_chat_messages, parse_model_output

logger = logging.getLogger("medrl.model_service")


@dataclass(frozen=True)
class InferenceResult:
    """Structured result returned by local model inference."""

    predicted_answer: PubMedQALabel
    explanation: str
    raw_response: str
    model_id: str
    device: str
    latency_ms: float


def resolve_device(preferred: str = "auto") -> str:
    """Pick the best available PyTorch execution device (CUDA > MPS > CPU)."""
    pref = (preferred or "auto").strip().lower()
    if pref != "auto":
        if pref == "cuda" and torch.cuda.is_available():
            return "cuda"
        if pref == "mps" and torch.backends.mps.is_available():
            return "mps"
        if pref == "cpu":
            return "cpu"
        logger.warning(
            "Requested device '%s' is unavailable; falling back to auto detection.",
            pref,
        )

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _load_causal_lm(model_id: str, dtype: torch.dtype) -> Any:
    """Load AutoModelForCausalLM across both Transformers v4 (torch_dtype) and v5 (dtype)."""
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)


class PubMedQAModelService:
    """Thread-safe local inference wrapper around our RL-trained Hugging Face model."""

    def __init__(
        self,
        model_id: str = "tahabelachi/pubmedqa-grpo-qwen0.5b",
        preferred_device: str = "auto",
        max_input_tokens: int = 1536,
    ) -> None:
        self.model_id = model_id
        self.preferred_device = preferred_device
        self.max_input_tokens = max_input_tokens

        self._lock = threading.Lock()
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str | None = None
        self._dtype_name: str | None = None
        self._load_time_seconds: float | None = None
        self._last_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def device(self) -> str | None:
        return self._device

    @property
    def dtype_name(self) -> str | None:
        return self._dtype_name

    @property
    def load_time_seconds(self) -> float | None:
        return self._load_time_seconds

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def load(self) -> None:
        """Download (if uncached) and load the model locally onto the target device."""
        with self._lock:
            if self.is_loaded:
                return
            started = time.perf_counter()
            try:
                device = resolve_device(self.preferred_device)
                dtype = torch.float16 if device in ("cuda", "mps") else torch.float32

                tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                model = _load_causal_lm(self.model_id, dtype=dtype)
                model.to(device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                self._device = device
                self._dtype_name = str(dtype).replace("torch.", "")
                self._load_time_seconds = round(time.perf_counter() - started, 3)
                self._last_error = None
            except Exception as exc:
                self._last_error = str(exc)
                raise

    def _format_prompt(self, question: str, context: str) -> str:
        assert self._tokenizer is not None
        messages = build_chat_messages(question=question, context=context)
        if getattr(self._tokenizer, "chat_template", None):
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return (
            f"{messages[0]['content']}\n\n"
            f"{messages[1]['content']}\n\n"
            "Answer:"
        )

    def predict(
        self,
        *,
        question: str,
        context: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.7,
    ) -> InferenceResult:
        """Run local generation for a medical question + context pair."""
        if not self.is_loaded:
            self.load()

        with self._lock:
            assert self._tokenizer is not None
            assert self._model is not None
            assert self._device is not None

            started = time.perf_counter()
            prompt_text = self._format_prompt(question=question, context=context)
            encoded = self._tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            ).to(self._device)

            pad_token_id = (
                self._tokenizer.eos_token_id
                if self._tokenizer.eos_token_id is not None
                else self._tokenizer.pad_token_id
            )

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_token_id,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9
            else:
                # Explicitly unset sampling params from generation_config.json to avoid warnings
                gen_kwargs["temperature"] = None
                gen_kwargs["top_p"] = None
                gen_kwargs["top_k"] = None

            with torch.inference_mode():
                output_ids = self._model.generate(**encoded, **gen_kwargs)

            input_len = encoded["input_ids"].shape[1]
            generated_ids = output_ids[0][input_len:]
            raw_response = self._tokenizer.decode(
                generated_ids,
                skip_special_tokens=True,
            ).strip()

            latency_ms = (time.perf_counter() - started) * 1000.0
            predicted_answer, explanation = parse_model_output(raw_response)

            return InferenceResult(
                predicted_answer=predicted_answer,
                explanation=explanation,
                raw_response=raw_response,
                model_id=self.model_id,
                device=self._device,
                latency_ms=round(latency_ms, 2),
            )
