"""OpenAI-compatible Chat Completions API provider adapter."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from positionscope.providers.base import (
    LLMProvider,
    ProviderInvalidModelError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    sanitize_error_message,
)


class OpenAICompatibleProvider(LLMProvider):
    """Adapter for OpenAI and OpenAI-compatible Chat Completions endpoints."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        api_base: str = "https://api.openai.com/v1",
        api_key: str = "",
        timeout_seconds: int = 120,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self._api_key = api_key  # Never logged or serialized
        self.timeout_seconds = timeout_seconds

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        url = f"{self.api_base}/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        start = time.perf_counter()
        try:
            resp = requests.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise ProviderTimeoutError(f"Request timed out after {self.timeout_seconds}s.") from exc
        except requests.ConnectionError as exc:
            raise ProviderUnavailableError(f"Cannot reach endpoint {self.api_base}.") from exc
        except requests.RequestException as exc:
            raise ProviderUnavailableError(f"HTTP error: {sanitize_error_message(str(exc))}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code == 429:
            retry_after: Optional[float] = None
            raw_ra = getattr(resp, "headers", {}).get("Retry-After") if hasattr(resp, "headers") else None
            if raw_ra is not None:
                try:
                    retry_after = max(0.0, float(str(raw_ra).strip()))
                except ValueError:
                    retry_after = None
            raise ProviderRateLimitError(
                "Provider rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
            )
        if resp.status_code in (401, 403):
            raise ProviderUnavailableError(
                f"Authentication failed (HTTP {resp.status_code}). Check OPENAI_API_KEY."
            )
        if resp.status_code == 404:
            raise ProviderInvalidModelError(f"Model or endpoint not found (HTTP 404) for model '{model}'.")
        if resp.status_code >= 500:
            raise ProviderUnavailableError(f"Upstream server error (HTTP {resp.status_code}).")
        if resp.status_code >= 400:
            raise ProviderResponseError(
                f"API error (HTTP {resp.status_code}): {sanitize_error_message(resp.text[:200])}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderResponseError("Endpoint returned non-JSON response body.") from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError("Response JSON missing non-empty 'choices' array.")

        first = choices[0] or {}
        message = first.get("message") or {}
        text = message.get("content")
        if not isinstance(text, str):
            raise ProviderResponseError("Response choice missing 'message.content' string.")

        usage = data.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

        return ProviderResponse(
            text=text,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
            total_tokens=total_tokens if isinstance(total_tokens, int) else None,
            latency_ms=latency_ms,
            model_name=str(data.get("model") or model),
            provider_name=self.provider_name,
            model_version=str(data.get("system_fingerprint") or data.get("model") or model),
            finish_reason=first.get("finish_reason"),
            raw_metadata={"id": data.get("id"), "system_fingerprint": data.get("system_fingerprint")},
        )

    def check_health(self, model: Optional[str] = None) -> Tuple[bool, str]:
        if not self._api_key and "api.openai.com" in self.api_base:
            return False, "OPENAI_API_KEY is not configured."
        try:
            resp = requests.get(f"{self.api_base}/models", headers=self._headers(), timeout=10)
            if resp.status_code in (401, 403):
                return False, f"Authentication failed (HTTP {resp.status_code}). Verify API key."
            if resp.status_code >= 400:
                return False, f"Endpoint returned HTTP {resp.status_code}."
            return True, f"Connected to {self.api_base}."
        except Exception as exc:
            return False, f"Cannot connect to {self.api_base}: {sanitize_error_message(str(exc))}"
