"""Ollama local LLM provider adapter."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import requests

from positionscope.providers.base import (
    LLMProvider,
    ProviderInvalidModelError,
    ProviderResponse,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


class OllamaProvider(LLMProvider):
    """HTTP adapter for local Ollama Chat API (/api/chat)."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout_seconds: int = 120,
        fixed_num_ctx: Optional[int] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.fixed_num_ctx = fixed_num_ctx

    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        url = f"{self.base_url}/api/chat"
        if self.fixed_num_ctx is not None and self.fixed_num_ctx > 0:
            num_ctx = int(self.fixed_num_ctx)
        else:
            # Auto-scale num_ctx so 40-chunk contexts (~7k-12k tokens) never silently truncate
            approx_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 3 + max_tokens + 512
            if approx_tokens <= 7000:
                num_ctx = 8192
            elif approx_tokens <= 15000:
                num_ctx = 16384
            else:
                num_ctx = 32768

        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }
        start = time.perf_counter()
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout_seconds)
        except requests.Timeout as exc:
            raise ProviderTimeoutError(f"Ollama request timed out after {self.timeout_seconds}s.") from exc
        except requests.ConnectionError as exc:
            raise ProviderUnavailableError(
                f"Cannot connect to Ollama at {self.base_url}. Ensure Ollama is running."
            ) from exc
        except requests.RequestException as exc:
            raise ProviderUnavailableError(f"Ollama request failed: {exc}") from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        if resp.status_code == 404:
            raise ProviderInvalidModelError(
                f"Ollama model '{model}' was not found. Pull it first with `ollama pull {model}`."
            )
        if resp.status_code >= 500:
            raise ProviderUnavailableError(f"Ollama server error (HTTP {resp.status_code}).")
        if resp.status_code >= 400:
            raise ProviderResponseError(f"Ollama rejected request (HTTP {resp.status_code}): {resp.text[:200]}")

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderResponseError("Ollama returned non-JSON response body.") from exc

        message_obj = data.get("message") or {}
        text = message_obj.get("content")
        if not isinstance(text, str):
            raise ProviderResponseError("Ollama response missing 'message.content' text.")

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        total_tokens = (
            (prompt_tokens + completion_tokens)
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            else None
        )
        prompt_eval_duration_ns = data.get("prompt_eval_duration")
        eval_duration_ns = data.get("eval_duration")
        prefill_tok_per_sec = (
            round(prompt_tokens / (prompt_eval_duration_ns / 1e9), 2)
            if isinstance(prompt_tokens, int)
            and prompt_tokens > 0
            and isinstance(prompt_eval_duration_ns, int)
            and prompt_eval_duration_ns > 0
            else None
        )
        decode_tok_per_sec = (
            round(completion_tokens / (eval_duration_ns / 1e9), 2)
            if isinstance(completion_tokens, int)
            and completion_tokens > 0
            and isinstance(eval_duration_ns, int)
            and eval_duration_ns > 0
            else None
        )

        return ProviderResponse(
            text=text,
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=completion_tokens if isinstance(completion_tokens, int) else None,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            model_name=str(data.get("model") or model),
            provider_name=self.provider_name,
            finish_reason=str(data.get("done_reason") or ("stop" if data.get("done") else None)),
            raw_metadata={
                "done": data.get("done"),
                "total_duration_ns": data.get("total_duration"),
                "prompt_eval_duration_ns": prompt_eval_duration_ns,
                "eval_duration_ns": eval_duration_ns,
                "prefill_tok_per_sec": prefill_tok_per_sec,
                "decode_tok_per_sec": decode_tok_per_sec,
                "num_ctx_requested": num_ctx,
                "num_ctx_mode": "fixed" if self.fixed_num_ctx else "dynamic",
            },
        )

    def list_models(self) -> List[str]:
        resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]

    def check_health(self, model: Optional[str] = None) -> Tuple[bool, str]:
        try:
            models = self.list_models()
        except Exception as exc:
            return False, f"Ollama unreachable at {self.base_url}: {exc}"
        if model and models and model not in models:
            # Also match without :latest suffix
            short_models = {m.split(":")[0] for m in models}
            if model.split(":")[0] not in short_models:
                return (
                    False,
                    f"Ollama is running, but model '{model}' is not installed. Available: {', '.join(models[:5])}",
                )
        return True, f"Ollama connected ({len(models)} model(s) installed)."


    def get_runtime_allocation(self, model: str) -> Dict[str, Any]:
        """Query Ollama /api/ps for live GPU VRAM vs CPU execution allocation."""
        alloc: Dict[str, Any] = {
            "model": model,
            "loaded": False,
            "size_bytes": None,
            "size_vram_bytes": None,
            "vram_fraction": None,
            "execution_mode": "not_loaded",
            "context_length_loaded": None,
        }
        try:
            resp = requests.get(f"{self.base_url}/api/ps", timeout=5)
            if resp.status_code != 200:
                return alloc
            for entry in resp.json().get("models", []):
                name = str(entry.get("name", ""))
                if name == model or name == f"{model}:latest" or name.split(":")[0] == model.split(":")[0]:
                    size = entry.get("size")
                    size_vram = entry.get("size_vram")
                    alloc["loaded"] = True
                    alloc["size_bytes"] = size
                    alloc["size_vram_bytes"] = size_vram
                    alloc["context_length_loaded"] = entry.get("context_length")
                    if isinstance(size, int) and size > 0 and isinstance(size_vram, int):
                        frac = round(size_vram / float(size), 4)
                        alloc["vram_fraction"] = frac
                        if frac >= 0.999:
                            alloc["execution_mode"] = "100%_gpu"
                        elif frac <= 0.001:
                            alloc["execution_mode"] = "cpu_only"
                        else:
                            alloc["execution_mode"] = "hybrid_cpu_gpu"
                    break
        except Exception:
            pass
        return alloc

    def get_model_info(self, model: str) -> Dict[str, Any]:
        """Fetch exact Ollama model digest, parameter size, and quantization for reproducibility."""
        info: Dict[str, Any] = {
            "provider": self.provider_name,
            "model": model,
            "model_digest": None,
            "ollama_version": None,
            "response_format": "json",
            "think": False,
        }
        try:
            ver_resp = requests.get(f"{self.base_url}/api/version", timeout=5)
            if ver_resp.status_code == 200:
                info["ollama_version"] = ver_resp.json().get("version")
        except Exception:
            pass
        try:
            tags_resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if tags_resp.status_code == 200:
                for entry in tags_resp.json().get("models", []):
                    name = str(entry.get("name", ""))
                    if name == model or name == f"{model}:latest":
                        info["model_digest"] = entry.get("digest")
                        info["modified_at"] = entry.get("modified_at")
                        info["size_bytes"] = entry.get("size")
                        details = entry.get("details") or {}
                        if details:
                            info["family"] = details.get("family")
                            info["parameter_size"] = details.get("parameter_size")
                            info["quantization_level"] = details.get("quantization_level")
                            info["format"] = details.get("format")
                        break
        except Exception:
            pass

        if not info.get("parameter_size"):
            try:
                show_resp = requests.post(
                    f"{self.base_url}/api/show",
                    json={"name": model},
                    timeout=10,
                )
                if show_resp.status_code == 200:
                    sdata = show_resp.json()
                    details = sdata.get("details") or {}
                    info.setdefault("family", details.get("family"))
                    info["parameter_size"] = details.get("parameter_size") or info.get("parameter_size")
                    info["quantization_level"] = details.get("quantization_level") or info.get("quantization_level")
                    info["format"] = details.get("format") or info.get("format")
            except Exception:
                pass
        return info
