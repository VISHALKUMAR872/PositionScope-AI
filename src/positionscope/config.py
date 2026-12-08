"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class AppConfig:
    """Central runtime configuration. Never serialize API keys to logs or DB."""

    project_root: Path = field(default_factory=_project_root)
    data_dir: Path = field(default_factory=lambda: _project_root() / "storage")
    db_path: Path = field(default_factory=lambda: _project_root() / "storage" / "positionscope.db")
    uploads_dir: Path = field(default_factory=lambda: _project_root() / "storage" / "uploads")
    max_upload_mb: int = 25

    ollama_base_url: str = "http://localhost:11434"
    ollama_default_model: str = "qwen2.5:7b"
    ollama_timeout_seconds: int = 120

    openai_api_base: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_default_model: str = "gpt-4o-mini"
    openai_timeout_seconds: int = 120

    default_seed: int = 42
    default_temperature: float = 0.0
    default_max_tokens: int = 512
    default_chunk_size: int = 500
    default_chunk_overlap: int = 75

    # Optional user-supplied pricing per 1M tokens: {"model_name": {"input": float, "output": float}}
    provider_pricing: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "AppConfig":
        root = _project_root()
        load_dotenv(dotenv_path=env_file or (root / ".env"), override=False)

        def _resolve_path(env_key: str, default_rel: str) -> Path:
            raw = os.getenv(env_key, default_rel).strip()
            p = Path(raw)
            return p if p.is_absolute() else (root / p)

        cfg = cls(
            project_root=root,
            data_dir=_resolve_path("POSITIONSCOPE_DATA_DIR", "storage"),
            db_path=_resolve_path("POSITIONSCOPE_DB_PATH", "storage/positionscope.db"),
            uploads_dir=_resolve_path("POSITIONSCOPE_UPLOADS_DIR", "storage/uploads"),
            max_upload_mb=int(os.getenv("POSITIONSCOPE_MAX_UPLOAD_MB", "25")),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_default_model=os.getenv("OLLAMA_DEFAULT_MODEL", "qwen2.5:7b"),
            ollama_timeout_seconds=int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
            openai_api_base=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1").rstrip("/"),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_default_model=os.getenv("OPENAI_DEFAULT_MODEL", "gpt-4o-mini"),
            openai_timeout_seconds=int(os.getenv("OPENAI_TIMEOUT_SECONDS", "120")),
            default_seed=int(os.getenv("POSITIONSCOPE_DEFAULT_SEED", "42")),
            default_temperature=float(os.getenv("POSITIONSCOPE_DEFAULT_TEMPERATURE", "0.0")),
            default_max_tokens=int(os.getenv("POSITIONSCOPE_DEFAULT_MAX_TOKENS", "512")),
            default_chunk_size=int(os.getenv("POSITIONSCOPE_DEFAULT_CHUNK_SIZE", "500")),
            default_chunk_overlap=int(os.getenv("POSITIONSCOPE_DEFAULT_CHUNK_OVERLAP", "75")),
        )
        cfg.ensure_directories()
        return cfg

    def safe_summary(self) -> Dict[str, object]:
        """Return a secret-free view of configuration suitable for UI/logs."""
        return {
            "db_path": str(self.db_path),
            "uploads_dir": str(self.uploads_dir),
            "max_upload_mb": self.max_upload_mb,
            "ollama_base_url": self.ollama_base_url,
            "ollama_default_model": self.ollama_default_model,
            "openai_api_base": self.openai_api_base,
            "openai_default_model": self.openai_default_model,
            "openai_api_key_configured": bool(self.openai_api_key),
            "default_seed": self.default_seed,
            "default_temperature": self.default_temperature,
            "default_max_tokens": self.default_max_tokens,
        }
