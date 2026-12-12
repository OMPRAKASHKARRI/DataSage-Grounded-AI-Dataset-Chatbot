"""Environment-driven configuration (no API keys are ever hard-coded)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.constants import DEFAULT_EMBEDDING_MODEL, DEFAULT_GROQ_MODEL

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


def _get_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_backend: str = "sentence-transformers"
    top_k: int = 5
    similarity_threshold: float = 0.45
    temperature: float = 0.0
    max_output_tokens: int = 1200
    request_timeout_seconds: float = 30.0
    index_dir: Path = PROJECT_ROOT / "storage"
    default_dataset: Path = PROJECT_ROOT / "data" / "college_faq.csv"
    max_query_chars: int = 500
    enable_verification: bool = True
    chunk_tokens: int = 200
    chunk_overlap_tokens: int = 30
    max_upload_mb: int = 5
    max_upload_rows: int = 5000
    max_context_chars: int = 6000

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from the environment / a local .env file."""
        load_dotenv(PROJECT_ROOT / ".env", override=False)

        def _path(name: str, default: str) -> Path:
            p = Path(os.getenv(name, default))
            return p if p.is_absolute() else PROJECT_ROOT / p

        return cls(
            groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
            groq_model=os.getenv("GROQ_MODEL", "").strip() or DEFAULT_GROQ_MODEL,
            embedding_model=os.getenv("EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL,
            embedding_backend=os.getenv("EMBEDDING_BACKEND", "sentence-transformers").strip().lower(),
            top_k=max(1, _get_int("TOP_K", 5)),
            similarity_threshold=min(1.0, max(0.0, _get_float("SIMILARITY_THRESHOLD", 0.45))),
            temperature=_get_float("TEMPERATURE", 0.0),
            max_output_tokens=max(100, _get_int("MAX_OUTPUT_TOKENS", 1200)),
            request_timeout_seconds=_get_float("REQUEST_TIMEOUT_SECONDS", 30.0),
            index_dir=_path("INDEX_DIR", "storage"),
            default_dataset=_path("DEFAULT_DATASET", "data/college_faq.csv"),
            max_query_chars=_get_int("MAX_QUERY_CHARS", 500),
            enable_verification=_get_bool("ENABLE_VERIFICATION", True),
            chunk_tokens=_get_int("CHUNK_TOKENS", 200),
            chunk_overlap_tokens=_get_int("CHUNK_OVERLAP_TOKENS", 30),
            max_upload_mb=_get_int("MAX_UPLOAD_MB", 5),
            max_upload_rows=_get_int("MAX_UPLOAD_ROWS", 5000),
        )
