"""Environment-based configuration for the local LM Studio OpenAI-compatible server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str | None
    temperature: float
    max_retries: int
    timeout_seconds: float


def normalize_base_url(url: str) -> str:
    """Ensure the OpenAI-compatible base URL ends with /v1 and has no trailing slash."""
    cleaned = url.strip().rstrip("/")
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def load_settings() -> Settings:
    """Load LM Studio settings from .env (if present) and environment variables."""
    load_dotenv()
    raw_model = os.getenv("LM_STUDIO_MODEL", "").strip()
    raw_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    return Settings(
        base_url=normalize_base_url(raw_url),
        api_key=os.getenv("LM_STUDIO_API_KEY", "lm-studio").strip(),
        model=raw_model or None,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
        max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "120")),
    )
