"""Mocked HTTP unit tests for OllamaProvider and OpenAICompatibleProvider."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from positionscope.providers import (
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderInvalidModelError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


def _mock_response(status_code: int, json_body=None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    if isinstance(json_body, Exception):
        resp.json.side_effect = json_body
    else:
        resp.json.return_value = json_body
    resp.raise_for_status.side_effect = (
        requests.HTTPError(f"HTTP {status_code}") if status_code >= 400 else None
    )
    return resp


class TestProvidersHTTP(unittest.TestCase):
    def test_openai_compatible_200_ok_and_usage(self) -> None:
        prov = OpenAICompatibleProvider(api_base="https://api.example.com/v1", api_key="sk-test-secret")
        payload = {
            "id": "chatcmpl-1",
            "model": "test-model",
            "choices": [{"message": {"content": '{"answer":"14 days"}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 12, "total_tokens": 112},
        }
        with patch("requests.post", return_value=_mock_response(200, payload)):
            res = prov.generate([{"role": "user", "content": "hi"}], model="test-model")
        self.assertEqual(res.text, '{"answer":"14 days"}')
        self.assertEqual(res.prompt_tokens, 100)
        self.assertEqual(res.completion_tokens, 12)
        self.assertEqual(res.total_tokens, 112)
        self.assertEqual(res.provider_name, "openai_compatible")

    def test_openai_compatible_error_codes_and_exceptions(self) -> None:
        prov = OpenAICompatibleProvider(api_base="https://api.example.com/v1", api_key="sk-secret")
        msgs = [{"role": "user", "content": "hi"}]

        with patch("requests.post", return_value=_mock_response(429, text="rate limit")):
            with self.assertRaises(ProviderRateLimitError):
                prov.generate(msgs, model="m")

        with patch("requests.post", return_value=_mock_response(401, text="bad key")):
            with self.assertRaises(ProviderUnavailableError):
                prov.generate(msgs, model="m")

        with patch("requests.post", return_value=_mock_response(404, text="not found")):
            with self.assertRaises(ProviderInvalidModelError):
                prov.generate(msgs, model="m")

        with patch("requests.post", return_value=_mock_response(503, text="server error")):
            with self.assertRaises(ProviderUnavailableError):
                prov.generate(msgs, model="m")

        with patch("requests.post", return_value=_mock_response(200, ValueError("bad json"))):
            with self.assertRaises(ProviderResponseError):
                prov.generate(msgs, model="m")

        with patch("requests.post", return_value=_mock_response(200, {"choices": []})):
            with self.assertRaises(ProviderResponseError):
                prov.generate(msgs, model="m")

        with patch("requests.post", side_effect=requests.Timeout("timed out")):
            with self.assertRaises(ProviderTimeoutError):
                prov.generate(msgs, model="m")

        with patch("requests.post", side_effect=requests.ConnectionError("refused")):
            with self.assertRaises(ProviderUnavailableError):
                prov.generate(msgs, model="m")

    def test_openai_compatible_health_check(self) -> None:
        prov = OpenAICompatibleProvider(api_base="https://api.openai.com/v1", api_key="")
        ok, msg = prov.check_health()
        self.assertFalse(ok)
        self.assertIn("OPENAI_API_KEY", msg)

        prov2 = OpenAICompatibleProvider(api_base="https://api.example.com/v1", api_key="sk-123")
        with patch("requests.get", return_value=_mock_response(200, {"data": []})):
            ok2, _ = prov2.check_health()
            self.assertTrue(ok2)
        with patch("requests.get", return_value=_mock_response(401)):
            ok3, _ = prov2.check_health()
            self.assertFalse(ok3)

    def test_ollama_200_errors_and_health(self) -> None:
        prov = OllamaProvider(base_url="http://localhost:11434")
        msgs = [{"role": "user", "content": "hi"}]
        ok_body = {
            "model": "qwen2.5:7b",
            "message": {"role": "assistant", "content": '{"answer":"75%"}'},
            "done": True,
            "prompt_eval_count": 50,
            "eval_count": 8,
        }
        with patch("requests.post", return_value=_mock_response(200, ok_body)):
            res = prov.generate(msgs, model="qwen2.5:7b")
        self.assertEqual(res.total_tokens, 58)
        self.assertEqual(res.model_name, "qwen2.5:7b")

        with patch("requests.post", return_value=_mock_response(404)):
            with self.assertRaises(ProviderInvalidModelError):
                prov.generate(msgs, model="missing")

        with patch("requests.post", return_value=_mock_response(500)):
            with self.assertRaises(ProviderUnavailableError):
                prov.generate(msgs, model="qwen2.5:7b")

        with patch("requests.post", side_effect=requests.Timeout()):
            with self.assertRaises(ProviderTimeoutError):
                prov.generate(msgs, model="qwen2.5:7b")

        with patch("requests.get", return_value=_mock_response(200, {"models": [{"name": "qwen2.5:7b"}]})):
            ok, _ = prov.check_health(model="qwen2.5:7b")
            self.assertTrue(ok)
            ok_missing, _ = prov.check_health(model="llama3:8b")
            self.assertFalse(ok_missing)


if __name__ == "__main__":
    unittest.main()
