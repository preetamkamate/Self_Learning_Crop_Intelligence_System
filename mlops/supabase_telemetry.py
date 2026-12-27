"""
Fail-Safe Supabase Persistent Telemetry Client & Metrics Helpers.

Uses Python standard library HTTP (`urllib.request`) to talk to Supabase PostgREST
with zero extra third-party dependencies, keeping Streamlit Cloud, Docker, and
Python 3.10 CI builds lightweight and conflict-free.

Security guarantees:
- Strictly gated behind `ENABLE_LIVE_MONITORING=true` (defaults to `false`).
- Sends ONLY allowlisted operational telemetry fields (never prompts, images,
  image hashes, farmer data, or private conversations).
- Redacts API keys, JWTs, bearer tokens, and email addresses from error summaries.
- Never raises exceptions into farmer-facing inference paths.
- Tracks in-process write success/failure health for admin dashboard visibility.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hmac
import json
import logging
import math
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import Request, urlopen
import uuid

logger = logging.getLogger(__name__)

DEFAULT_TABLE_NAME = "inference_telemetry"
DEFAULT_WRITE_TIMEOUT_SECONDS = 3.0
DEFAULT_READ_TIMEOUT_SECONDS = 8.0
DEFAULT_ENVIRONMENT = "production"

TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})

# Allowlisted columns persisted to Supabase (explicitly excludes metadata/raw content)
SUPABASE_ALLOWED_COLUMNS: Tuple[str, ...] = (
    "request_id",
    "timestamp",
    "model_used",
    "primary_model",
    "input_type",
    "mode",
    "api_attempt_count",
    "latency_ms",
    "retry_count",
    "fallback_count",
    "status",
    "error_sanitized",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "rag_retrieval_count",
    "models_tried", # CHANGED
    "attempt_details", # CHANGED
    "mlflow_run_id",
    "environment",
)

# Regex redaction patterns for error sanitization
_GEMINI_KEY_RE = re.compile(r"AI" r"za[0-9A-Za-z_\-]{10,}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\b")
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9_\-\.=]+")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|access[_-]?token|auth[_-]?token|refresh[_-]?token|token|service[_-]?role[_-]?key|secret|password|key)\s*([=:])\s*['\"]?[^\s&,;'\"]+['\"]?"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_LONG_BLOB_RE = re.compile(r"[A-Za-z0-9+/=_\-]{80,}")

# Thread-safe in-process health status for admin visibility
_HEALTH_LOCK = threading.Lock()
_HEALTH_STATE: Dict[str, Any] = {
    "write_success_count": 0,
    "write_failure_count": 0,
    "last_write_success_at": None,
    "last_write_error": None,
    "last_write_error_at": None,
}


def _clean_value(value: Any) -> str:
    """Strip surrounding whitespace and quotes from env/secret values."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value).strip().strip('"').strip("'")


def _read_streamlit_secret(key: str, section: Optional[str] = None) -> str:
    """Safely read a value from Streamlit `st.secrets` without raising outside Streamlit."""
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return ""
        try:
            if key in secrets:
                val = secrets[key]
                if not isinstance(val, Mapping):
                    cleaned = _clean_value(val)
                    if cleaned:
                        return cleaned
        except Exception:  # noqa: BLE001 - StreamlitSecretNotFoundError when no secrets.toml
            return ""

        if section:
            try:
                sec = secrets.get(section)
                if isinstance(sec, Mapping) and key in sec:
                    cleaned = _clean_value(sec[key])
                    if cleaned:
                        return cleaned
            except Exception:  # noqa: BLE001
                pass

        try:
            for section_val in secrets.values():
                if isinstance(section_val, Mapping) and key in section_val:
                    cleaned = _clean_value(section_val[key])
                    if cleaned:
                        return cleaned
        except Exception:  # noqa: BLE001
            return ""
    except Exception:  # noqa: BLE001
        return ""
    return ""


def _read_config(
    env_keys: Sequence[str],
    secret_section: Optional[str] = None,
    default: str = "",
) -> str:
    """Resolve configuration value from environment variables first, then `st.secrets`."""
    for env_key in env_keys:
        val = _clean_value(os.getenv(env_key))
        if val:
            return val
    for secret_key in env_keys:
        val = _read_streamlit_secret(secret_key, section=secret_section)
        if val:
            return val
    return default


def is_live_monitoring_enabled() -> bool:
    """
    Return True only when `ENABLE_LIVE_MONITORING` is explicitly enabled.

    Defaults to `False` so new monitoring stays strictly opt-in and never affects
    existing deployments unless intentionally enabled.
    """
    raw = _read_config(("ENABLE_LIVE_MONITORING",), secret_section="monitoring", default="false")
    return raw.strip().lower() in TRUTHY_VALUES


def resolve_supabase_config() -> Tuple[str, str, str]:
    """
    Resolve `(supabase_url, supabase_key, table_name)` securely from env or `st.secrets`.

    Prefers `SUPABASE_SERVICE_ROLE_KEY` for RLS-protected server-side access.
    """
    url = _read_config(("SUPABASE_URL",), secret_section="supabase").rstrip("/")
    if not url:
        nested_url = _read_streamlit_secret("url", section="supabase").rstrip("/")
        if nested_url:
            url = nested_url

    if url and not (url.startswith("https://") or url.startswith("http://")):
        logger.warning("Invalid SUPABASE_URL scheme detected; ignoring Supabase configuration.")
        url = ""

    key = _read_config(
        ("SUPABASE_SERVICE_ROLE_KEY", "SUPABASE_KEY"),
        secret_section="supabase",
    )
    if not key:
        nested_key = _read_streamlit_secret("service_role_key", section="supabase") or _read_streamlit_secret(
            "key", section="supabase"
        )
        if nested_key:
            key = nested_key

    table = _read_config(
        ("SUPABASE_TELEMETRY_TABLE",),
        secret_section="supabase",
        default=DEFAULT_TABLE_NAME,
    )
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", table):
        table = DEFAULT_TABLE_NAME

    return url, key, table


def resolve_monitoring_environment() -> str:
    """Resolve optional deployment environment label (`production`, `staging`, `local`)."""
    env = _read_config(("MONITORING_ENVIRONMENT",), secret_section="monitoring", default=DEFAULT_ENVIRONMENT)
    return env[:40] if env else DEFAULT_ENVIRONMENT


def resolve_admin_password() -> str:
    """Resolve admin password required to unlock the MLOps Monitoring Dashboard."""
    return _read_config(("MONITORING_ADMIN_PASSWORD",), secret_section="monitoring", default="")


def is_admin_authenticated(submitted_password: str) -> bool:
    """
    Verify dashboard admin password in constant time.

    Fails closed (`False`) if `MONITORING_ADMIN_PASSWORD` is not configured.
    """
    expected = resolve_admin_password()
    if not expected or not submitted_password:
        return False
    return hmac.compare_digest(submitted_password.encode("utf-8"), expected.encode("utf-8"))


def sanitize_error_message(error: Optional[Any], max_len: int = 300) -> Optional[str]:
    """Strip credentials, JWTs, emails, and long payloads from operational error text."""
    if error is None:
        return None
    raw = str(error).strip()
    if not raw:
        return None

    cleaned = _GEMINI_KEY_RE.sub("[REDACTED_API_KEY]", raw)
    cleaned = _JWT_RE.sub("[REDACTED_JWT]", cleaned)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1\2[REDACTED]", cleaned)
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _LONG_BLOB_RE.sub("[REDACTED_BLOB]", cleaned)
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned or None


def _safe_non_negative_int(value: Any) -> Optional[int]:
    """Coerce numeric value to non-negative int, returning None if unavailable/invalid."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
        return num if num >= 0 else None
    except (TypeError, ValueError):
        return None


def extract_token_usage(api_response: Any) -> Dict[str, Optional[int]]:
    """Extract optional token usage counts from a Google GenAI response object or mapping."""
    empty: Dict[str, Optional[int]] = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }
    if api_response is None:
        return empty

    usage = (
        api_response.get("usage_metadata")
        if isinstance(api_response, Mapping)
        else getattr(api_response, "usage_metadata", None)
    )
    if usage is None:
        return empty

    def _get(attr: str) -> Any:
        if isinstance(usage, Mapping):
            return usage.get(attr)
        return getattr(usage, attr, None)

    prompt_t = _safe_non_negative_int(_get("prompt_token_count") or _get("prompt_tokens"))
    completion_t = _safe_non_negative_int(
        _get("candidates_token_count") or _get("completion_token_count") or _get("completion_tokens")
    )
    total_t = _safe_non_negative_int(_get("total_token_count") or _get("total_tokens"))
    if total_t is None and prompt_t is not None and completion_t is not None:
        total_t = prompt_t + completion_t

    return {
        "prompt_tokens": prompt_t,
        "completion_tokens": completion_t,
        "total_tokens": total_t,
    }


def _sanitize_models_tried(models: Any) -> List[str]: # CHANGED
    """Return an ordered allowlisted list of sanitized model names.""" # CHANGED
    if not isinstance(models, Sequence) or isinstance(models, (str, bytes)): # CHANGED
        return [] # CHANGED
    cleaned: List[str] = [] # CHANGED
    for item in models[:16]: # CHANGED
        name = re.sub(r"[^A-Za-z0-9._\-:/]", "", str(item).strip())[:120] # CHANGED
        if name: # CHANGED
            cleaned.append(name) # CHANGED
    return cleaned # CHANGED


def _sanitize_attempt_details(attempts: Any) -> List[Dict[str, Any]]: # CHANGED
    """Allow only ordered attempt index, model name, outcome, and sanitized error code.""" # CHANGED
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes)): # CHANGED
        return [] # CHANGED
    allowed_outcomes = {"success", "fallback", "error"} # CHANGED
    cleaned: List[Dict[str, Any]] = [] # CHANGED
    for idx, item in enumerate(attempts[:16], start=1): # CHANGED
        if not isinstance(item, Mapping): # CHANGED
            continue # CHANGED
        model = re.sub(r"[^A-Za-z0-9._\-:/]", "", str(item.get("model") or "").strip())[:120] # CHANGED
        outcome = str(item.get("outcome") or "error").strip().lower() # CHANGED
        if outcome not in allowed_outcomes: # CHANGED
            outcome = "error" # CHANGED
        raw_code = item.get("error_code") # CHANGED
        error_code = ( # CHANGED
            re.sub(r"[^A-Za-z0-9_]", "", str(raw_code).strip())[:40] or None # CHANGED
            if raw_code is not None # CHANGED
            else None # CHANGED
        ) # CHANGED
        cleaned.append( # CHANGED
            { # CHANGED
                "attempt": _safe_non_negative_int(item.get("attempt")) or idx, # CHANGED
                "model": model or "unknown", # CHANGED
                "outcome": outcome, # CHANGED
                "error_code": error_code, # CHANGED
            } # CHANGED
        ) # CHANGED
    return cleaned # CHANGED


def build_supabase_payload(record: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Construct a strict allowlisted Supabase row dictionary from an inference record.

    Guarantees no raw prompts, images, image hashes, or conversation messages leak out.
    """
    req_id = str(record.get("request_id") or "").strip()
    try:
        uuid.UUID(req_id)
    except ValueError:
        req_id = str(uuid.uuid4())

    raw_ts = str(record.get("timestamp") or "").strip()
    ts = raw_ts if raw_ts else datetime.now(timezone.utc).isoformat()

    raw_input_type = str(record.get("input_type") or "RAG").strip()
    if raw_input_type not in {"image", "RAG", "chat", "tabular"}:
        alias = {"rag": "RAG", "text": "RAG", "vision": "image", "multimodal": "image", "greeting": "chat"}
        raw_input_type = alias.get(raw_input_type.lower(), "RAG")

    raw_status = str(record.get("status") or "error").strip().lower()
    if raw_status not in {"success", "error", "fallback"}:
        raw_status = "error"

    token_usage = record.get("token_usage") if isinstance(record.get("token_usage"), Mapping) else {}
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}

    mode_val = record.get("mode") or meta.get("mode")
    mode_str = str(mode_val)[:64] if mode_val else None

    primary_val = record.get("primary_model") or meta.get("primary_model")
    primary_str = str(primary_val)[:120] if primary_val else None

    rag_raw = record.get("rag_retrieval_count")
    if rag_raw is None:
        rag_raw = meta.get("kb_matches", 0)
    rag_count = _safe_non_negative_int(rag_raw) or 0

    try:
        latency_val = max(0.0, float(record.get("latency_ms", 0.0)))
        if not math.isfinite(latency_val):
            latency_val = 0.0
    except (TypeError, ValueError):
        latency_val = 0.0

    payload: Dict[str, Any] = {
        "request_id": req_id,
        "timestamp": ts,
        "model_used": str(record.get("model_used") or record.get("model_version") or "unknown")[:120],
        "primary_model": primary_str,
        "input_type": raw_input_type,
        "mode": mode_str,
        "api_attempt_count": _safe_non_negative_int(record.get("api_attempt_count")) or 0,
        "latency_ms": round(latency_val, 3),
        "retry_count": _safe_non_negative_int(record.get("retry_count")) or 0,
        "fallback_count": _safe_non_negative_int(record.get("fallback_count")) or 0,
        "status": raw_status,
        "error_sanitized": sanitize_error_message(record.get("error_sanitized") or record.get("error")),
        "prompt_tokens": _safe_non_negative_int(
            record.get("prompt_tokens") if "prompt_tokens" in record else token_usage.get("prompt_tokens")
        ),
        "completion_tokens": _safe_non_negative_int(
            record.get("completion_tokens")
            if "completion_tokens" in record
            else token_usage.get("completion_tokens")
        ),
        "total_tokens": _safe_non_negative_int(
            record.get("total_tokens") if "total_tokens" in record else token_usage.get("total_tokens")
        ),
        "rag_retrieval_count": rag_count,
        "models_tried": _sanitize_models_tried(record.get("models_tried")), # CHANGED
        "attempt_details": _sanitize_attempt_details(record.get("attempt_details")), # CHANGED
        "mlflow_run_id": str(record["run_id"])[:64] if record.get("run_id") else None,
        "environment": str(record.get("environment") or resolve_monitoring_environment())[:40],
    }

    return {k: payload[k] for k in SUPABASE_ALLOWED_COLUMNS}


def _record_write_success() -> None:
    with _HEALTH_LOCK:
        _HEALTH_STATE["write_success_count"] += 1
        _HEALTH_STATE["last_write_success_at"] = datetime.now(timezone.utc).isoformat()


def _record_write_failure(sanitized_err: str) -> None:
    with _HEALTH_LOCK:
        _HEALTH_STATE["write_failure_count"] += 1
        _HEALTH_STATE["last_write_error"] = sanitized_err
        _HEALTH_STATE["last_write_error_at"] = datetime.now(timezone.utc).isoformat()


def reset_monitoring_health() -> None:
    """Reset in-process health counters (used by unit tests)."""
    with _HEALTH_LOCK:
        _HEALTH_STATE["write_success_count"] = 0
        _HEALTH_STATE["write_failure_count"] = 0
        _HEALTH_STATE["last_write_success_at"] = None
        _HEALTH_STATE["last_write_error"] = None
        _HEALTH_STATE["last_write_error_at"] = None


def check_monitoring_health() -> Dict[str, Any]:
    """Return non-secret monitoring status & failure diagnostics for the admin dashboard."""
    url, key, table = resolve_supabase_config()
    host = urlparse(url).netloc if url else None
    with _HEALTH_LOCK:
        state_copy = dict(_HEALTH_STATE)
    return {
        "feature_flag_enabled": is_live_monitoring_enabled(),
        "credentials_configured": bool(url and key),
        "supabase_host": host,
        "table_name": table,
        "environment": resolve_monitoring_environment(),
        **state_copy,
    }


def _default_http_request(
    url: str,
    method: str,
    headers: Dict[str, str],
    body: Optional[bytes],
    timeout: float,
) -> Tuple[int, str]:
    """Perform a stateless, thread-safe HTTP request using stdlib `urllib.request`."""
    req = Request(url=url, data=body, headers=headers, method=method)
    with urlopen(req, timeout=timeout) as resp:  # noqa: S310
        status = int(getattr(resp, "status", 200))
        payload = resp.read().decode("utf-8", errors="replace")
        return status, payload


def insert_telemetry_record(
    record: Mapping[str, Any],
    timeout_seconds: float = DEFAULT_WRITE_TIMEOUT_SECONDS,
    http_client: Optional[Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, str]]] = None,
) -> Tuple[bool, Optional[str]]:
    """
    Persist a single sanitized telemetry row to Supabase PostgREST idempotently.

    Returns `(ok, sanitized_error)`. Never raises exceptions.
    """
    url, key, table = resolve_supabase_config()
    if not url or not key:
        err = "Supabase credentials not configured (SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY missing)."
        _record_write_failure(err)
        logger.debug(err)
        return False, err

    endpoint = f"{url}/rest/v1/{quote(table, safe='')}"
    payload = build_supabase_payload(record)
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal,resolution=ignore-duplicates",
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    requester = http_client or _default_http_request

    try:
        status_code, resp_text = requester(endpoint, "POST", headers, body, float(timeout_seconds))
        if 200 <= status_code < 300:
            _record_write_success()
            return True, None
        err = sanitize_error_message(f"Supabase insert failed (HTTP {status_code}): {resp_text}") or f"HTTP {status_code}"
        _record_write_failure(err)
        logger.warning("Supabase telemetry write failed: %s", err)
        return False, err
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
        err = sanitize_error_message(f"Supabase HTTP {exc.code}: {detail or exc.reason}") or f"HTTP {exc.code}"
        _record_write_failure(err)
        logger.warning("Supabase telemetry write HTTP error: %s", err)
        return False, err
    except (URLError, TimeoutError, OSError, ValueError) as exc:
        err = sanitize_error_message(f"{type(exc).__name__}: {exc}") or type(exc).__name__
        _record_write_failure(err)
        logger.warning("Supabase telemetry write unavailable: %s", err)
        return False, err
    except Exception as exc:  # noqa: BLE001 - guarantee zero chatbot crashes
        err = sanitize_error_message(f"{type(exc).__name__}: {exc}") or type(exc).__name__
        _record_write_failure(err)
        logger.warning("Supabase telemetry write unexpected error: %s", err)
        return False, err


def build_telemetry_query_params(
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
    models: Optional[Sequence[str]] = None,
    input_type: Optional[str] = None,
    limit: int = 5000,
) -> List[Tuple[str, str]]:
    """Build PostgREST query parameters for dashboard filtering."""
    params: List[Tuple[str, str]] = [
        ("select", ",".join(SUPABASE_ALLOWED_COLUMNS)),
        ("order", "timestamp.desc"),
        ("limit", str(max(1, min(int(limit), 10000)))),
    ]
    if start_iso:
        params.append(("timestamp", f"gte.{start_iso}"))
    if end_iso:
        params.append(("timestamp", f"lte.{end_iso}"))
    if models:
        safe_models = [
            re.sub(r"[^A-Za-z0-9._\-:/]", "", str(m).strip())
            for m in models
            if str(m).strip()
        ]
        if safe_models:
            params.append(("model_used", f"in.({','.join(safe_models)})"))
    if input_type and input_type in {"image", "RAG", "chat", "tabular"}:
        params.append(("input_type", f"eq.{input_type}"))
    return params


def fetch_telemetry_records(
    start_iso: Optional[str] = None,
    end_iso: Optional[str] = None,
    models: Optional[Sequence[str]] = None,
    input_type: Optional[str] = None,
    limit: int = 5000,
    timeout_seconds: float = DEFAULT_READ_TIMEOUT_SECONDS,
    http_client: Optional[Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, str]]] = None,
) -> Dict[str, Any]:
    """
    Fetch real inference telemetry rows from Supabase PostgREST.

    Never returns simulated or hardcoded fallback records.
    """
    url, key, table = resolve_supabase_config()
    if not url or not key:
        return {
            "ok": False,
            "records": [],
            "error": "Supabase credentials not configured (SUPABASE_URL / SUPABASE_SERVICE_ROLE_KEY missing).",
            "source": "supabase",
        }

    query_str = urlencode(
        build_telemetry_query_params(
            start_iso=start_iso,
            end_iso=end_iso,
            models=models,
            input_type=input_type,
            limit=limit,
        ),
        safe=",().:",
    )
    endpoint = f"{url}/rest/v1/{quote(table, safe='')}?{query_str}"
    headers = {
        "apikey": key,
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    }
    requester = http_client or _default_http_request

    try:
        status_code, resp_text = requester(endpoint, "GET", headers, None, float(timeout_seconds))
        if not (200 <= status_code < 300):
            err = sanitize_error_message(f"Supabase read failed (HTTP {status_code}): {resp_text}")
            return {"ok": False, "records": [], "error": err or f"HTTP {status_code}", "source": "supabase"}
        parsed = json.loads(resp_text) if resp_text.strip() else []
        if not isinstance(parsed, list):
            return {
                "ok": False,
                "records": [],
                "error": "Unexpected response format from Supabase telemetry table.",
                "source": "supabase",
            }
        return {"ok": True, "records": parsed, "error": None, "source": "supabase"}
    except HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
        err = sanitize_error_message(f"Supabase HTTP {exc.code}: {detail or exc.reason}")
        return {"ok": False, "records": [], "error": err or f"HTTP {exc.code}", "source": "supabase"}
    except Exception as exc:  # noqa: BLE001
        err = sanitize_error_message(f"{type(exc).__name__}: {exc}")
        return {"ok": False, "records": [], "error": err or type(exc).__name__, "source": "supabase"}


def _percentile(sorted_values: List[float], pct: float) -> float:
    """Compute percentile using linear interpolation on a non-empty sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return sorted_values[lower]
    frac = rank - lower
    return sorted_values[lower] + frac * (sorted_values[upper] - sorted_values[lower])


def compute_telemetry_metrics(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute real KPI aggregates directly from persisted telemetry records."""
    total_requests = len(records)
    if total_requests == 0:
        return {
            "total_requests": 0,
            "actual_api_calls": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "fallback_requests": 0,
            "success_rate": 0.0,
            "avg_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "total_retries": 0,
            "total_fallbacks": 0,
            "total_tokens": None,
            "token_records_count": 0,
            "total_rag_retrievals": 0,
        }

    latencies: List[float] = []
    actual_api_calls = 0
    successful = 0
    failed = 0
    fallbacks_status = 0
    total_retries = 0
    total_fallbacks = 0
    total_rag = 0
    token_sum = 0
    token_count = 0

    for row in records:
        status = str(row.get("status") or "").lower()
        if status == "success":
            successful += 1
        elif status == "error":
            failed += 1
        elif status == "fallback":
            fallbacks_status += 1

        actual_api_calls += _safe_non_negative_int(row.get("api_attempt_count")) or 0
        total_retries += _safe_non_negative_int(row.get("retry_count")) or 0
        total_fallbacks += _safe_non_negative_int(row.get("fallback_count")) or 0
        total_rag += _safe_non_negative_int(row.get("rag_retrieval_count")) or 0

        try:
            lat = float(row.get("latency_ms", 0.0))
            if math.isfinite(lat) and lat >= 0:
                latencies.append(lat)
        except (TypeError, ValueError):
            pass

        tok = _safe_non_negative_int(row.get("total_tokens"))
        if tok is not None:
            token_sum += tok
            token_count += 1

    latencies.sort()
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    p95_lat = _percentile(latencies, 95.0)

    return {
        "total_requests": total_requests,
        "actual_api_calls": actual_api_calls,
        "successful_requests": successful,
        "failed_requests": failed,
        "fallback_requests": fallbacks_status,
        "success_rate": round((successful / total_requests) * 100.0, 2),
        "avg_latency_ms": round(avg_lat, 2),
        "p95_latency_ms": round(p95_lat, 2),
        "total_retries": total_retries,
        "total_fallbacks": total_fallbacks,
        "total_tokens": token_sum if token_count > 0 else None,
        "token_records_count": token_count,
        "total_rag_retrievals": total_rag,
    }
