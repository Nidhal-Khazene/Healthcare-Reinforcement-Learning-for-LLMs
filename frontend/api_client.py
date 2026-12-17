"""HTTP client used by the Streamlit frontend to communicate with FastAPI."""

from __future__ import annotations

from typing import Any

import requests


class BackendAPIError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error."""


class MedRLApiClient:
    """Typed wrapper around the MedRL FastAPI REST endpoints."""

    def __init__(self, base_url: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            response = requests.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                timeout=timeout or self.timeout,
            )
        except requests.RequestException as exc:
            raise BackendAPIError(
                f"Cannot reach FastAPI backend at {self.base_url}: {exc}"
            ) from exc

        if response.status_code == 204:
            return None

        if not response.ok:
            detail = response.text
            try:
                payload = response.json()
                detail = payload.get("detail", detail)
            except ValueError:
                pass
            raise BackendAPIError(f"API error ({response.status_code}): {detail}")

        return response.json()

    def get_health(self) -> dict[str, Any]:
        return self._request("GET", "/api/health", timeout=10.0)

    def get_model_info(self) -> dict[str, Any]:
        return self._request("GET", "/api/model-info", timeout=10.0)

    def predict(
        self,
        *,
        question: str,
        context: str,
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 0.7,
        ground_truth: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question": question,
            "context": context,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "temperature": temperature,
        }
        if ground_truth in {"yes", "no", "maybe"}:
            payload["ground_truth"] = ground_truth
        return self._request("POST", "/api/predict", json_body=payload)

    def get_history(
        self,
        *,
        answer: str | None = None,
        search: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if answer in {"yes", "no", "maybe"}:
            params["answer"] = answer
        if search and search.strip():
            params["search"] = search.strip()
        return self._request("GET", "/api/history", params=params, timeout=15.0)

    def submit_feedback(self, prediction_id: int, ground_truth: str) -> dict[str, Any]:
        return self._request(
            "PATCH",
            f"/api/history/{prediction_id}/feedback",
            json_body={"ground_truth": ground_truth},
            timeout=15.0,
        )

    def delete_prediction(self, prediction_id: int) -> None:
        self._request("DELETE", f"/api/history/{prediction_id}", timeout=15.0)

    def clear_history(self) -> dict[str, Any]:
        return self._request("DELETE", "/api/history", timeout=15.0)

    def get_stats(self) -> dict[str, Any]:
        return self._request("GET", "/api/stats", timeout=15.0)
