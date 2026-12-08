"""Abstract LLM provider interface, normalized response model, hardware telemetry, and error hierarchy."""

from __future__ import annotations

import os
import platform
import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_SECRET_RE = re.compile(r"(Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9._\-]+)", re.IGNORECASE)


def sanitize_error_message(message: str) -> str:
    """Redact potential API keys or bearer tokens from error messages."""
    return _SECRET_RE.sub("[REDACTED]", str(message))[:500]


def collect_hardware_telemetry() -> Dict[str, Any]:
    """Collect OS, CPU, Python, and GPU/VRAM hardware telemetry for run reproducibility."""
    hw: Dict[str, Any] = {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "gpu_available": False,
        "gpus": [],
    }
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            gpus: List[Dict[str, Any]] = []
            for raw_line in proc.stdout.strip().splitlines():
                parts = [p.strip() for p in raw_line.split(",")]
                if len(parts) >= 3:
                    try:
                        vram_mb: Optional[int] = int(float(parts[1]))
                    except ValueError:
                        vram_mb = None
                    gpus.append(
                        {
                            "name": parts[0],
                            "vram_mb": vram_mb,
                            "driver_version": parts[2],
                        }
                    )
            if gpus:
                hw["gpu_available"] = True
                hw["gpus"] = gpus
    except (OSError, subprocess.SubprocessError):
        pass
    return hw


class ProviderError(RuntimeError):
    """Base error raised by LLM providers."""

    def __init__(self, message: str, *, error_type: str = "provider_error", retryable: bool = False) -> None:
        super().__init__(sanitize_error_message(message))
        self.error_type = error_type
        self.retryable = retryable


class ProviderTimeoutError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_type="timeout", retryable=True)


class ProviderUnavailableError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_type="unavailable", retryable=True)


class ProviderRateLimitError(ProviderError):
    def __init__(self, message: str, *, retry_after_seconds: Optional[float] = None) -> None:
        super().__init__(message, error_type="rate_limit", retryable=True)
        self.retry_after_seconds = retry_after_seconds


class ProviderInvalidModelError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_type="invalid_model", retryable=False)


class ProviderResponseError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, error_type="malformed_response", retryable=False)


@dataclass
class ProviderResponse:
    """Normalized output returned by every LLMProvider implementation."""

    text: str
    prompt_tokens: Optional[int]
    completion_tokens: Optional[int]
    total_tokens: Optional[int]
    latency_ms: float
    model_name: str
    provider_name: str
    model_version: Optional[str] = None
    finish_reason: Optional[str] = None
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


class LLMProvider(ABC):
    """Common interface for local, hosted, and mock LLM providers."""

    provider_name: str = "base"

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        *,
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> ProviderResponse:
        """Execute a chat completion and return a normalized ProviderResponse."""

    def check_health(self, model: Optional[str] = None) -> Tuple[bool, str]:
        """Verify provider connectivity and optional model availability."""
        return True, f"{self.provider_name} is ready."

    def get_model_info(self, model: str) -> Dict[str, Any]:
        """Return reproducibility metadata (digest/version/quantization) for a model."""
        return {"provider": self.provider_name, "model": model, "model_digest": None}
