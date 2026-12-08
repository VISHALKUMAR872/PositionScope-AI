"""Provider factory and exports."""

from __future__ import annotations

from positionscope.config import AppConfig
from positionscope.providers.base import (
    LLMProvider,
    ProviderError,
    ProviderInvalidModelError,
    ProviderRateLimitError,
    ProviderResponse,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    collect_hardware_telemetry,
    sanitize_error_message,
)
from positionscope.providers.mock import MockLLMProvider
from positionscope.providers.ollama import OllamaProvider
from positionscope.providers.openai_compatible import OpenAICompatibleProvider


def create_provider(provider_name: str, config: AppConfig) -> LLMProvider:
    if provider_name == "mock":
        return MockLLMProvider()
    if provider_name == "ollama":
        return OllamaProvider(
            base_url=config.ollama_base_url,
            timeout_seconds=config.ollama_timeout_seconds,
        )
    if provider_name == "openai_compatible":
        return OpenAICompatibleProvider(
            api_base=config.openai_api_base,
            api_key=config.openai_api_key,
            timeout_seconds=config.openai_timeout_seconds,
        )
    raise ValueError(f"Unsupported provider '{provider_name}'.")


__all__ = [
    "LLMProvider",
    "MockLLMProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "ProviderError",
    "ProviderInvalidModelError",
    "ProviderRateLimitError",
    "ProviderResponse",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "ProviderUnavailableError",
    "collect_hardware_telemetry",
    "create_provider",
    "sanitize_error_message",
]
