"""
Central Gemini configuration, secret resolution, and multi-model fallback chain.

Loads credentials from local `.env` / environment variables and Streamlit `st.secrets`,
keeps `gemini-3.5-flash-lite` as the primary default model, and retries transient
503/429 API overload/rate-limit errors across an ordered fallback chain before
falling back to the local grounded Knowledge Base.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google.genai import errors as genai_errors

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
_ENV_LOADED = False

DEFAULT_MODEL = "gemini-3.5-flash-lite"

GEMINI_MODEL_CHAIN: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash-Lite",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
}

DEFAULT_FALLBACK_BACKOFF_SECONDS = 1.5
RETRYABLE_CLIENT_ERROR_CODES = frozenset({404, 429})


def _clean_config_value(value: Optional[str]) -> str:
    """Strip surrounding whitespace and quotes from env/secret values."""
    if not value:
        return ""
    return value.strip().strip('"').strip("'")


def load_environment() -> None:
    """Load `.env` from repository root or working directory without overriding env vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    env_path = ROOT_DIR / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)
    load_dotenv(override=False)
    _ENV_LOADED = True


def _read_streamlit_secret(key: str) -> str:
    """Safely read a string secret from Streamlit `st.secrets` (top-level or 1-level nested)."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return ""
        try:
            if key in secrets:
                val = secrets[key]
                if isinstance(val, str):
                    cleaned = _clean_config_value(val)
                    if cleaned:
                        return cleaned
        except Exception:  # noqa: BLE001 - StreamlitSecretNotFoundError when no secrets.toml
            return ""

        try:
            for section_val in secrets.values():
                if isinstance(section_val, Mapping) and key in section_val:
                    nested = section_val[key]
                    if isinstance(nested, str):
                        cleaned = _clean_config_value(nested)
                        if cleaned:
                            return cleaned
        except Exception:  # noqa: BLE001
            return ""
    except Exception:  # noqa: BLE001
        return ""
    return ""


def resolve_gemini_api_key() -> str:
    """Resolve GEMINI_API_KEY from `.env`/environment first, then `st.secrets`."""
    load_environment()
    for env_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = _clean_config_value(os.getenv(env_key))
        if val:
            return val
    for secret_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = _read_streamlit_secret(secret_key)
        if val:
            return val
    return ""


def resolve_gemini_model(explicit_model: Optional[str] = None) -> str:
    """Resolve Gemini model name: explicit arg -> env/.env -> st.secrets -> DEFAULT_MODEL."""
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    load_environment()
    env_model = _clean_config_value(os.getenv("GEMINI_MODEL"))
    if env_model:
        return env_model
    secret_model = _read_streamlit_secret("GEMINI_MODEL")
    if secret_model:
        return secret_model
    return DEFAULT_MODEL


def format_model_display_name(model_id: str) -> str:
    """Return a clean human-readable label for UI footers (e.g. 'Gemini 3.5 Flash-Lite')."""
    cleaned = (model_id or DEFAULT_MODEL).strip()
    if cleaned in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[cleaned]
    tokens = cleaned.split("-")
    formatted: List[str] = []
    for tok in tokens:
        if tok.lower() == "lite" and formatted:
            formatted[-1] = f"{formatted[-1]}-Lite"
        elif any(ch.isdigit() for ch in tok):
            formatted.append(tok)
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


def build_model_fallback_chain(
    primary_model: Optional[str] = None,
    model_chain: Optional[Sequence[str]] = None,
) -> List[str]:
    """Build an ordered, deduplicated model chain starting with `primary_model`."""
    first = resolve_gemini_model(primary_model)
    source_chain = list(model_chain) if model_chain is not None else list(GEMINI_MODEL_CHAIN)
    ordered: List[str] = []
    for candidate in [first, *source_chain]:
        name = (candidate or "").strip()
        if name and name not in ordered:
            ordered.append(name)
    return ordered


def is_retryable_gemini_error(exc: Exception) -> bool:
    """Return True if an exception represents a 503 overload, 429 rate limit, or unavailable model."""
    if isinstance(exc, genai_errors.ServerError):
        return True
    if isinstance(exc, genai_errors.ClientError):
        code = getattr(exc, "code", None)
        if code in RETRYABLE_CLIENT_ERROR_CODES:
            return True
        upper_msg = str(exc).upper()
        return any(token in upper_msg for token in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    upper_msg = str(exc).upper()
    return any(token in upper_msg for token in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED"))


def generate_content_with_fallback(
    client: Any,
    contents: Any,
    config: Any = None,
    primary_model: Optional[str] = None,
    model_chain: Optional[Sequence[str]] = None,
    backoff_seconds: float = DEFAULT_FALLBACK_BACKOFF_SECONDS,
) -> Tuple[Any, str]:
    """
    Invoke `client.models.generate_content` with automatic fallback across `GEMINI_MODEL_CHAIN`.

    Retries on `google.genai.errors.ServerError` (e.g. 503) and rate-limit/unavailable
    `ClientError` (429/404) with `backoff_seconds` delay between model switches.
    """
    candidates = build_model_fallback_chain(primary_model=primary_model, model_chain=model_chain)
    last_exc: Optional[Exception] = None

    for idx, candidate_model in enumerate(candidates):
        try:
            api_response = client.models.generate_content(
                model=candidate_model,
                contents=contents,
                config=config,
            )
            raw_text = (getattr(api_response, "text", None) or "").strip()
            if not raw_text:
                raise ValueError(f"Empty response text returned by Gemini model '{candidate_model}'.")
            return api_response, candidate_model
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            has_next = idx < len(candidates) - 1
            if has_next and is_retryable_gemini_error(exc):
                next_model = candidates[idx + 1]
                logger.warning(
                    "Gemini model %s returned retryable error (%s: %s); "
                    "backing off %.1fs before switching to %s.",
                    candidate_model,
                    type(exc).__name__,
                    exc,
                    backoff_seconds,
                    next_model,
                )
                if backoff_seconds > 0:
                    time.sleep(backoff_seconds)
                continue
            raise

    assert last_exc is not None
    raise last_exc
