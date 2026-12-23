"""Configuration defaults and environment overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from .hardware import default_threads

DEFAULT_MODEL_DIR = Path(os.environ.get("NINO_MODEL_DIR", str(Path.home() / ".local/share/nino/models")))
DEFAULT_CTX_SIZE = 2048
DEFAULT_MAX_TOKENS = 180
DEFAULT_TEMPERATURE = 0.1
DEFAULT_TIMEOUT = 180.0
DEFAULT_TTL = 300


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model: str | None = None
    server: str | None = None
    endpoint: str | None = None
    threads: int = 0  # 0 means auto (physical cores)
    ctx_size: int = DEFAULT_CTX_SIZE
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    timeout: float = DEFAULT_TIMEOUT
    ttl: int = DEFAULT_TTL
    json_output: bool = False
    debug: bool = False
    no_color: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        server: str | None = None,
        threads: int | None = None,
        json_output: bool = False,
        debug: bool | None = None,
        no_color: bool = False,
        endpoint: str | None = None,
        ttl: int | None = None,
    ) -> "Settings":
        resolved_endpoint = (endpoint or os.environ.get("NINO_ENDPOINT", "")).strip() or None
        if resolved_endpoint:
            resolved_endpoint = resolved_endpoint.rstrip("/")
        chosen_threads = threads if threads is not None else _env_int("NINO_THREADS", 0)
        resolved_ttl = ttl if ttl is not None else _env_int("NINO_TTL", DEFAULT_TTL)
        return cls(
            model=model or os.environ.get("NINO_MODEL", "").strip() or None,
            server=server or os.environ.get("NINO_LLAMA_SERVER", "").strip() or None,
            endpoint=resolved_endpoint,
            threads=max(0, chosen_threads),
            ctx_size=_env_int("NINO_CTX", DEFAULT_CTX_SIZE),
            max_tokens=_env_int("NINO_MAX_TOKENS", DEFAULT_MAX_TOKENS),
            temperature=_env_float("NINO_TEMPERATURE", DEFAULT_TEMPERATURE),
            timeout=_env_float("NINO_TIMEOUT", DEFAULT_TIMEOUT),
            ttl=max(30, resolved_ttl),
            json_output=json_output,
            debug=_env_flag("NINO_DEBUG") if debug is None else debug,
            no_color=no_color,
        )

    def with_threads(self, threads: int) -> "Settings":
        return replace(self, threads=threads)

    def resolved_threads(self) -> int:
        return self.threads if self.threads > 0 else default_threads()
