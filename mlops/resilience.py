"""
API Resilience, Timeout Enforcement, and Exponential Backoff Retry Wrapper.

Protects external API calls (Google GenAI SDK and weather telemetry APIs)
from transient network, timeout, rate-limit (429), and overload (503) errors
without altering the return schema expected by the Streamlit UI.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
import functools
import json
import logging
import time
from typing import Any, Callable, Dict, Optional, Tuple, Type, TypeVar
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

DEFAULT_MAX_RETRIES = 3
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_INITIAL_BACKOFF_SECONDS = 0.5
DEFAULT_BACKOFF_MULTIPLIER = 2.0

TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
TRANSIENT_MESSAGE_TOKENS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "TIMEOUT",
    "TIMED OUT",
    "TEMPORARILY UNAVAILABLE",
    "CONNECTION RESET",
)


def is_transient_api_error(exc: Exception) -> bool:
    """Return True if an exception represents a retryable transient API or network failure."""
    if isinstance(exc, (TimeoutError, ConnectionError, FuturesTimeoutError, URLError)):
        return True

    if isinstance(exc, HTTPError):
        return getattr(exc, "code", None) in TRANSIENT_HTTP_CODES

    try:
        from google.genai import errors as genai_errors

        if isinstance(exc, genai_errors.ServerError):
            return True
        if isinstance(exc, genai_errors.ClientError):
            code = getattr(exc, "code", None)
            if code in {408, 429}:
                return True
    except Exception:  # noqa: BLE001
        pass

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code in TRANSIENT_HTTP_CODES:
        return True

    upper_msg = str(exc).upper()
    return any(token in upper_msg for token in TRANSIENT_MESSAGE_TOKENS)


def run_with_timeout(
    func: Callable[..., Any],
    timeout_seconds: Optional[float],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """
    Execute `func(*args, **kwargs)` with a thread-safe wall-clock timeout.

    Uses a single-worker ThreadPoolExecutor instead of `signal.alarm` so timeouts
    work safely inside Streamlit worker threads and cross-platform CI runners.
    """
    if timeout_seconds is None or timeout_seconds <= 0:
        return func(*args, **kwargs)

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(func, *args, **kwargs)
    try:
        return future.result(timeout=timeout_seconds)
    except FuturesTimeoutError as exc:
        future.cancel()
        raise TimeoutError(
            f"External call exceeded timeout of {timeout_seconds:.2f}s"
        ) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def execute_with_resilience(
    func: Callable[..., Any],
    *args: Any,
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    initial_backoff: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
    backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER,
    retry_on: Optional[Tuple[Type[BaseException], ...]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    **kwargs: Any,
) -> Tuple[Any, int]:
    """
    Execute an external API call with timeout enforcement and exponential backoff.

    Performs up to `max_retries` retries after the initial attempt (max 3 retries
    by default) and returns `(result, retry_count)` without altering `result`.
    """
    retries_allowed = max(0, int(max_retries))
    sleeper = sleep_fn or time.sleep
    last_exc: Optional[Exception] = None

    for attempt in range(retries_allowed + 1):
        try:
            result = run_with_timeout(func, timeout_seconds, *args, **kwargs)
            return result, attempt
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            should_retry = (
                isinstance(exc, retry_on)
                if retry_on is not None
                else is_transient_api_error(exc)
            )
            if attempt >= retries_allowed or not should_retry:
                raise

            delay = max(0.0, float(initial_backoff)) * (float(backoff_multiplier) ** attempt)
            logger.warning(
                "Transient API error on attempt %d/%d (%s: %s); retrying in %.2fs.",
                attempt + 1,
                retries_allowed + 1,
                type(exc).__name__,
                exc,
                delay,
            )
            if delay > 0:
                sleeper(delay)

    assert last_exc is not None
    raise last_exc


def retry_with_backoff(
    max_retries: int = DEFAULT_MAX_RETRIES,
    timeout_seconds: Optional[float] = DEFAULT_TIMEOUT_SECONDS,
    initial_backoff: float = DEFAULT_INITIAL_BACKOFF_SECONDS,
    backoff_multiplier: float = DEFAULT_BACKOFF_MULTIPLIER,
    retry_on: Optional[Tuple[Type[BaseException], ...]] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
) -> Callable[[F], F]:
    """
    Decorator applying timeout enforcement and exponential backoff (max 3 retries).

    Preserves the wrapped function's exact return value and schema.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result, _ = execute_with_resilience(
                func,
                *args,
                max_retries=max_retries,
                timeout_seconds=timeout_seconds,
                initial_backoff=initial_backoff,
                backoff_multiplier=backoff_multiplier,
                retry_on=retry_on,
                sleep_fn=sleep_fn,
                **kwargs,
            )
            return result

        return wrapper  # type: ignore[return-value]

    return decorator


def fetch_weather_telemetry(
    latitude: float = 12.9716,
    longitude: float = 77.5946,
    timeout_seconds: float = 10.0,
    max_retries: int = DEFAULT_MAX_RETRIES,
    transport: Optional[Callable[[str, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Fetch current weather telemetry via Open-Meteo with retry/backoff resilience.

    Returns a normalized dictionary and degrades gracefully if the network or
    weather API is unreachable.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={float(latitude):.4f}&longitude={float(longitude):.4f}"
        "&current=temperature_2m,relative_humidity_2m,precipitation"
    )

    def _default_transport(target_url: str, timeout: float) -> Dict[str, Any]:
        with urlopen(target_url, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))

    fetcher = transport or _default_transport
    try:
        payload, retry_count = execute_with_resilience(
            fetcher,
            url,
            timeout_seconds,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
        )
        current = payload.get("current", {}) if isinstance(payload, dict) else {}
        return {
            "status": "ok",
            "source": "open-meteo",
            "temperature_c": current.get("temperature_2m"),
            "humidity_pct": current.get("relative_humidity_2m"),
            "precipitation_mm": current.get("precipitation"),
            "retry_count": retry_count,
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001 - fail-safe weather fallback
        logger.warning("Weather telemetry unavailable (%s: %s)", type(exc).__name__, exc)
        return {
            "status": "fallback",
            "source": "offline-default",
            "temperature_c": 26.0,
            "humidity_pct": 68.0,
            "precipitation_mm": 0.0,
            "retry_count": max_retries,
            "error": f"{type(exc).__name__}: {exc}",
        }
