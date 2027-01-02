"""
Targeted offline test suite for Supabase live MLOps monitoring & telemetry reliability.

Verifies:
1. Feature flag (`ENABLE_LIVE_MONITORING`) defaults to false and respects env overrides.
2. Error sanitization redacts API keys, JWTs, bearer tokens, emails, and truncates safely.
3. Strict payload allowlist excludes raw prompts, images, image hashes, and conversations.
4. Token usage extraction and idempotent Supabase HTTP ingestion with graceful degradation.
5. Monitoring health diagnostics expose write failures to the admin.
6. Exact attempt/retry/fallback/RAG counts across greetings, text, image, errors, and concurrency.
7. Real metric aggregation (`total_requests`, `actual_api_calls`, `p95_latency_ms`, etc.).
8. Fail-closed admin dashboard authentication and clean AST / zero-mock-data check.
9. Dual-mode preservation of MLflow alongside Supabase telemetry.
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import uuid

from google.genai import errors as genai_errors
from PIL import Image
import pytest

import mlops.supabase_telemetry as supa_mod
import mlops.tracker as tracker_mod
from src.orchestrator.router import CropRouter

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_tracking_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Isolate MLflow, JSONL, env vars, and in-process monitoring health for each test."""
    monkeypatch.setattr(tracker_mod, "DEFAULT_MLRUNS_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracker_mod, "DEFAULT_LOG_PATH", tmp_path / "logs" / "inference_log.jsonl")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("ENABLE_LIVE_MONITORING", raising=False)
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SERVICE_ROLE_KEY", raising=False)
    monkeypatch.delenv("SUPABASE_KEY", raising=False)
    monkeypatch.delenv("MONITORING_ADMIN_PASSWORD", raising=False)
    supa_mod.reset_monitoring_health()


def _sample_image() -> Image.Image:
    return Image.new("RGB", (64, 64), color=(40, 120, 50))


def test_feature_flag_defaults_false_and_reads_env(monkeypatch: pytest.MonkeyPatch):
    """ENABLE_LIVE_MONITORING must default to False and only enable on truthy values."""
    monkeypatch.setattr(supa_mod, "_read_streamlit_secret", lambda *_a, **_kw: "")
    assert supa_mod.is_live_monitoring_enabled() is False

    for val in ("false", "0", "no", ""):
        monkeypatch.setenv("ENABLE_LIVE_MONITORING", val)
        assert supa_mod.is_live_monitoring_enabled() is False

    for val in ("true", "TRUE", "1", "yes", "on"):
        monkeypatch.setenv("ENABLE_LIVE_MONITORING", val)
        assert supa_mod.is_live_monitoring_enabled() is True


def test_sanitize_error_message_redacts_secrets_and_pii():
    """Error summaries must strip API keys, JWTs, bearer tokens, emails, and long blobs."""
    fake_gemini = "AI" + "zaSyAbCdEfGhIjKlMnOpQrStUvWxYz123456"
    fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJyb2xlIjoic2VydmljZV9yb2xlIn0.signature123456"
    raw = (
        f"Auth failed for farmer@example.com with key={fake_gemini}, "
        f"Authorization: Bearer {fake_jwt}, token=supersecret123"
    )
    sanitized = supa_mod.sanitize_error_message(raw)
    assert sanitized is not None
    assert fake_gemini not in sanitized
    assert fake_jwt not in sanitized
    assert "farmer@example.com" not in sanitized
    assert "supersecret123" not in sanitized
    assert "[REDACTED" in sanitized

    # Long contiguous blob redaction check
    assert supa_mod.sanitize_error_message("x" * 600, max_len=120) == "[REDACTED_BLOB]"

    # Truncation check on normal multi-word error message
    long_msg = "error detail " * 50
    truncated = supa_mod.sanitize_error_message(long_msg, max_len=120) or ""
    assert len(truncated) <= 120 and truncated.endswith("...")


def test_extract_token_usage_handles_genai_object_and_missing():
    """Token extraction should read usage_metadata cleanly and degrade to Nones when absent."""
    resp = SimpleNamespace(
        text="ok",
        usage_metadata=SimpleNamespace(
            prompt_token_count=120,
            candidates_token_count=80,
            total_token_count=200,
        ),
    )
    assert supa_mod.extract_token_usage(resp) == {
        "prompt_tokens": 120,
        "completion_tokens": 80,
        "total_tokens": 200,
    }
    assert supa_mod.extract_token_usage(SimpleNamespace(text="ok")) == {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
    }


def test_supabase_payload_excludes_raw_content_and_image_data():
    """Supabase allowlist must drop raw prompts, images, image hashes, and metadata dicts."""
    payload = supa_mod.build_supabase_payload(
        {
            "request_id": str(uuid.uuid4()),
            "model_version": "gemini-3.5-flash-lite",
            "primary_model": "gemini-3.5-flash-lite",
            "input_type": "image",
            "api_attempt_count": 2,
            "latency_ms": 145.67,
            "retry_count": 1,
            "fallback_count": 1,
            "status": "success",
            "token_usage": {"prompt_tokens": 50, "completion_tokens": 100, "total_tokens": 150},
            "rag_retrieval_count": 3,
            "prompt": "SECRET FARMER PROMPT",
            "raw_image": b"PNG_BYTES",
            "metadata": {
                "mode": "multimodal_diagnosis",
                "image": {"bytes": 999, "sha256": "deadbeef"},
                "conversation": "private chat",
            },
        }
    )
    assert set(payload.keys()) == set(supa_mod.SUPABASE_ALLOWED_COLUMNS)
    assert payload["mode"] == "multimodal_diagnosis"
    assert payload["rag_retrieval_count"] == 3
    assert payload["total_tokens"] == 150
    serialized = json.dumps(payload)
    assert "SECRET FARMER PROMPT" not in serialized
    assert "deadbeef" not in serialized
    assert "private chat" not in serialized


def test_supabase_insert_idempotent_headers_and_failure_health(monkeypatch: pytest.MonkeyPatch):
    """Verify idempotent POST headers, missing-cred handling, and admin-visible health errors."""
    monkeypatch.setattr(supa_mod, "_read_streamlit_secret", lambda *_a, **_kw: "")

    # 1. Missing credentials must degrade gracefully and record failure in health state
    ok, err = supa_mod.insert_telemetry_record({"model_version": "gemini-3.5-flash-lite", "latency_ms": 10})
    assert ok is False
    assert err is not None
    health = supa_mod.check_monitoring_health()
    assert health["write_failure_count"] == 1
    assert health["last_write_error"] is not None

    # 2. Successful insert uses Prefer: resolution=ignore-duplicates & bearer auth
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "test-service-key")
    captured = {}

    def mock_http(url, method, headers, body, timeout):
        captured["url"] = url
        captured["method"] = method
        captured["headers"] = headers
        captured["body"] = json.loads(body.decode("utf-8"))
        return 201, ""

    ok2, err2 = supa_mod.insert_telemetry_record(
        {"request_id": str(uuid.uuid4()), "model_version": "gemini-3.5-flash-lite", "latency_ms": 25.4},
        http_client=mock_http,
    )
    assert ok2 is True and err2 is None
    assert captured["method"] == "POST"
    assert captured["url"] == "https://example.supabase.co/rest/v1/inference_telemetry"
    assert "resolution=ignore-duplicates" in captured["headers"]["Prefer"]
    assert captured["headers"]["apikey"] == "test-service-key"
    assert supa_mod.check_monitoring_health()["write_success_count"] == 1

    # 3. Network outage does NOT raise and increments failure counter
    def fail_http(*_args):
        raise TimeoutError("Simulated Supabase timeout")

    ok3, err3 = supa_mod.insert_telemetry_record({"model_version": "gemini-3.5-flash-lite"}, http_client=fail_http)
    assert ok3 is False
    assert "TimeoutError" in (err3 or "")
    health_after = supa_mod.check_monitoring_health()
    assert health_after["write_failure_count"] == 2
    assert "TimeoutError" in (health_after["last_write_error"] or "")


def test_exact_counts_for_greeting_rag_image_fallback_and_errors(monkeypatch: pytest.MonkeyPatch):
    """Verify exact logical request, API attempt, retry, fallback, token, and RAG counts."""
    recorded: list[dict] = []
    monkeypatch.setenv("ENABLE_LIVE_MONITORING", "true")
    monkeypatch.setattr(supa_mod, "insert_telemetry_record", lambda rec: (recorded.append(dict(rec)), (True, None))[1])

    err_503 = genai_errors.ServerError(
        503, {"error": {"code": 503, "message": "Overloaded", "status": "UNAVAILABLE"}}
    )
    err_429 = genai_errors.ClientError(
        429, {"error": {"code": 429, "message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}}
    )
    err_400 = genai_errors.ClientError(
        400, {"error": {"code": 400, "message": "Invalid argument", "status": "INVALID_ARGUMENT"}}
    )
    ok_diag = SimpleNamespace(
        text=(
            "1. **Diagnosis:** PlantVillage (Corn) — Gray Leaf Spot\n"
            "2. **Reason:** Cercospora zeae-maydis.\n"
            "3. **Chemical Solution:** Azoxystrobin.\n"
            "4. **Organic Solution:** Neem oil.\n"
            "5. **What to do next:** Scout weekly."
        ),
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=60,
            total_token_count=160,
        ),
    )

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        err_503,
        err_429,
        ok_diag,   # text diagnosis succeeds on 3rd model
        ok_diag,   # image diagnosis succeeds on 1st model
        err_400,   # non-retryable failure on 1st model
    ]

    router = CropRouter(
        client=mock_client,
        model_name="gemini-3.5-flash-lite",
        model_chain=["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"],
        backoff_seconds=0.0,
    )

    # 1. Local greeting -> 0 API calls
    router.route(query="Hello!")
    # 2. Text diagnosis -> 3 API attempts, 2 retries, 2 fallbacks, winning model gemini-3.6-flash
    router.route(query="Diagnose gray lesions on corn leaves")
    # 3. Image diagnosis -> recorded ONCE (not twice!), 1 API attempt, 0 retries, 0 fallbacks
    router.route(query="Diagnose this leaf", image=_sample_image())
    # 4. Non-retryable 400 error -> 1 API attempt, 0 retries, 1 offline fallback, status=error
    router.route(query="Diagnose apple scab spots")
    # 5. Corrupt image -> 0 API attempts, status=error
    router.route(query="Check this corrupt image", image=b"NOT_AN_IMAGE")

    assert len(recorded) == 5
    assert len({r["request_id"] for r in recorded}) == 5

    greet, text_ok, img_ok, err_row, corrupt_row = recorded

    assert greet["input_type"] == "chat"
    assert greet["api_attempt_count"] == 0
    assert greet["retry_count"] == 0
    assert greet["fallback_count"] == 0
    assert greet["model_version"] == "local-router"
    assert greet["status"] == "success"

    assert text_ok["input_type"] == "RAG"
    assert text_ok["model_version"] == "gemini-3.6-flash"
    assert text_ok["api_attempt_count"] == 3
    assert text_ok["retry_count"] == 2
    assert text_ok["fallback_count"] == 2
    assert text_ok["rag_retrieval_count"] >= 1
    assert text_ok["token_usage"]["total_tokens"] == 160
    assert text_ok["status"] == "success"

    assert img_ok["input_type"] == "image"
    assert img_ok["model_version"] == "gemini-3.5-flash-lite"
    assert img_ok["api_attempt_count"] == 1
    assert img_ok["retry_count"] == 0
    assert img_ok["fallback_count"] == 0
    assert img_ok["rag_retrieval_count"] >= 1
    assert img_ok["token_usage"]["total_tokens"] == 160
    assert img_ok["status"] == "success"

    assert err_row["api_attempt_count"] == 1
    assert err_row["retry_count"] == 0
    assert err_row["fallback_count"] == 1
    assert err_row["status"] == "error"

    assert corrupt_row["input_type"] == "image"
    assert corrupt_row["api_attempt_count"] == 0
    assert corrupt_row["status"] == "error"


def test_flag_disabled_does_not_call_supabase_while_preserving_mlflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """When ENABLE_LIVE_MONITORING=false, MLflow still records and Supabase is never called."""
    import mlflow

    supa_mock = MagicMock(return_value=(True, None))
    monkeypatch.setenv("ENABLE_LIVE_MONITORING", "false")
    monkeypatch.setattr(supa_mod, "insert_telemetry_record", supa_mock)

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="Direct farming advice.")
    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")
    res = router.route(query="Tell me about soil moisture")
    assert res["used_live_api"] is True

    supa_mock.assert_not_called()

    ml_client = mlflow.tracking.MlflowClient(tracking_uri=(tmp_path / "mlruns").resolve().as_uri())
    exp = ml_client.get_experiment_by_name(tracker_mod.DEFAULT_INFERENCE_EXPERIMENT_NAME)
    assert exp is not None
    runs = ml_client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1


def test_concurrent_requests_produce_unique_request_ids(monkeypatch: pytest.MonkeyPatch):
    """Concurrent requests must succeed safely and emit distinct unique request_id entries."""
    captured: list[dict] = []
    monkeypatch.setenv("ENABLE_LIVE_MONITORING", "true")
    monkeypatch.setattr(supa_mod, "insert_telemetry_record", lambda rec: (captured.append(dict(rec)), (True, None))[1])

    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="Agronomic guidance.")
    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")

    def _run_one(i: int):
        return router.route(query=f"How much urea for maize plot {i}?")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_one, range(10)))

    assert len(results) == 10
    assert len(captured) == 10
    assert len({r["request_id"] for r in captured}) == 10


def test_compute_telemetry_metrics_and_query_params():
    """Verify real metric calculations (including P95 latency and API calls vs total requests)."""
    rows = [
        {"status": "success", "api_attempt_count": 0, "latency_ms": 1.0, "retry_count": 0, "fallback_count": 0, "rag_retrieval_count": 0, "total_tokens": None},
        {"status": "success", "api_attempt_count": 1, "latency_ms": 100.0, "retry_count": 0, "fallback_count": 0, "rag_retrieval_count": 2, "total_tokens": 100},
        {"status": "success", "api_attempt_count": 2, "latency_ms": 200.0, "retry_count": 1, "fallback_count": 1, "rag_retrieval_count": 3, "total_tokens": 250},
        {"status": "error", "api_attempt_count": 3, "latency_ms": 500.0, "retry_count": 2, "fallback_count": 3, "rag_retrieval_count": 1, "total_tokens": None},
        {"status": "fallback", "api_attempt_count": 0, "latency_ms": 15.0, "retry_count": 0, "fallback_count": 1, "rag_retrieval_count": 2, "total_tokens": None},
    ]
    m = supa_mod.compute_telemetry_metrics(rows)
    assert m["total_requests"] == 5
    assert m["actual_api_calls"] == 6
    assert m["successful_requests"] == 3
    assert m["failed_requests"] == 1
    assert m["fallback_requests"] == 1
    assert m["success_rate"] == 60.0
    assert m["avg_latency_ms"] == 163.2
    assert m["p95_latency_ms"] == 440.0
    assert m["total_retries"] == 3
    assert m["total_fallbacks"] == 5
    assert m["total_tokens"] == 350
    assert m["token_records_count"] == 2
    assert m["total_rag_retrievals"] == 8

    params = supa_mod.build_telemetry_query_params(
        start_iso="2026-12-01T00:00:00+00:00",
        end_iso="2026-12-31T23:59:59+00:00",
        models=["gemini-3.5-flash-lite", "gemini-3.6-flash"],
        input_type="image",
        limit=250,
    )
    assert ("timestamp", "gte.2026-12-01T00:00:00+00:00") in params
    assert ("timestamp", "lte.2026-12-31T23:59:59+00:00") in params
    assert ("model_used", "in.(gemini-3.5-flash-lite,gemini-3.6-flash)") in params
    assert ("input_type", "eq.image") in params


def test_admin_auth_fail_closed_and_dashboard_structure(monkeypatch: pytest.MonkeyPatch):
    """Dashboard auth must fail closed when unset and file must parse cleanly with no mock data."""
    monkeypatch.setattr(supa_mod, "_read_streamlit_secret", lambda *_a, **_kw: "")
    assert supa_mod.is_admin_authenticated("anything") is False

    monkeypatch.setenv("MONITORING_ADMIN_PASSWORD", "strong-admin-pass-123")
    assert supa_mod.is_admin_authenticated("wrong-pass") is False
    assert supa_mod.is_admin_authenticated("strong-admin-pass-123") is True

    dashboard_path = ROOT_DIR / "interface" / "pages" / "1_MLOps_Monitoring.py"
    source = dashboard_path.read_text(encoding="utf-8")
    ast.parse(source)
    assert "fetch_telemetry_records" in source
    assert "compute_telemetry_metrics" in source
    assert "check_monitoring_health" in source
    assert "is_admin_authenticated" in source
    assert "Separate from native **MLflow**" in source
    for forbidden in ("np.random", "random.randint", "dummy", "simulated data", "dagshub"):
        assert forbidden not in source.lower()


def test_four_model_fallback_order_and_per_attempt_telemetry(monkeypatch: pytest.MonkeyPatch): # CHANGED
    """Preserve exact 4-model chain and persist every attempted model, outcome, and error code.""" # CHANGED
    from src.config import GEMINI_MODEL_CHAIN # CHANGED

    assert GEMINI_MODEL_CHAIN == [ # CHANGED
        "gemini-3.5-flash-lite", # CHANGED
        "gemini-3.1-flash-lite", # CHANGED
        "gemini-3.6-flash", # CHANGED
        "gemini-3.8-flash", # CHANGED
    ] # CHANGED

    recorded: list[dict] = [] # CHANGED
    monkeypatch.setenv("ENABLE_LIVE_MONITORING", "true") # CHANGED
    monkeypatch.setattr(supa_mod, "insert_telemetry_record", lambda rec: (recorded.append(dict(rec)), (True, None))[1]) # CHANGED

    fake_secret = "AI" + "zaSyPrivateKeyShouldNotLeak123456" # CHANGED
    err_503 = genai_errors.ServerError( # CHANGED
        503, {"error": {"code": 503, "message": f"Overloaded key={fake_secret}", "status": "UNAVAILABLE"}} # CHANGED
    ) # CHANGED
    err_429 = genai_errors.ClientError( # CHANGED
        429, {"error": {"code": 429, "message": "Rate limit exceeded", "status": "RESOURCE_EXHAUSTED"}} # CHANGED
    ) # CHANGED
    err_404 = genai_errors.ClientError( # CHANGED
        404, {"error": {"code": 404, "message": "Model not found", "status": "NOT_FOUND"}} # CHANGED
    ) # CHANGED
    ok_resp = SimpleNamespace( # CHANGED
        text=( # CHANGED
            "1. **Diagnosis:** FGVC8 (Apple) — Apple Scab\n" # CHANGED
            "2. **Reason:** Venturia inaequalis.\n" # CHANGED
            "3. **Chemical Solution:** Captan 50% WP.\n" # CHANGED
            "4. **Organic Solution:** Wettable sulfur.\n" # CHANGED
            "5. **What to do next:** Rake fallen leaves." # CHANGED
        ) # CHANGED
    ) # CHANGED

    mock_client = MagicMock() # CHANGED
    mock_client.models.generate_content.side_effect = [ # CHANGED
        err_503, err_429, err_404, ok_resp,          # succeeds on 4th model # CHANGED
        err_503, err_429, err_404, err_503,          # exhausts all 4 models # CHANGED
    ] # CHANGED
    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite", backoff_seconds=0.0) # CHANGED

    res_ok = router.route(query="Diagnose apple scab spots") # CHANGED
    assert res_ok["used_live_api"] is True # CHANGED
    assert res_ok["model"] == "gemini-3.8-flash" # CHANGED

    res_fail = router.route(query="Diagnose corn leaf lesions", image=_sample_image()) # CHANGED
    assert res_fail["used_live_api"] is False # CHANGED

    assert len(recorded) == 2 # CHANGED
    row_ok, row_fail = recorded # CHANGED

    assert row_ok["models_tried"] == GEMINI_MODEL_CHAIN # CHANGED
    assert row_ok["attempt_details"] == [ # CHANGED
        {"attempt": 1, "model": "gemini-3.5-flash-lite", "outcome": "fallback", "error_code": "503"}, # CHANGED
        {"attempt": 2, "model": "gemini-3.1-flash-lite", "outcome": "fallback", "error_code": "429"}, # CHANGED
        {"attempt": 3, "model": "gemini-3.6-flash", "outcome": "fallback", "error_code": "404"}, # CHANGED
        {"attempt": 4, "model": "gemini-3.8-flash", "outcome": "success", "error_code": None}, # CHANGED
    ] # CHANGED
    assert row_ok["api_attempt_count"] == 4 # CHANGED
    assert row_ok["retry_count"] == 3 # CHANGED
    assert row_ok["fallback_count"] == 3 # CHANGED
    assert row_ok["status"] == "success" # CHANGED

    assert row_fail["models_tried"] == GEMINI_MODEL_CHAIN # CHANGED
    assert row_fail["attempt_details"] == [ # CHANGED
        {"attempt": 1, "model": "gemini-3.5-flash-lite", "outcome": "fallback", "error_code": "503"}, # CHANGED
        {"attempt": 2, "model": "gemini-3.1-flash-lite", "outcome": "fallback", "error_code": "429"}, # CHANGED
        {"attempt": 3, "model": "gemini-3.6-flash", "outcome": "fallback", "error_code": "404"}, # CHANGED
        {"attempt": 4, "model": "gemini-3.8-flash", "outcome": "error", "error_code": "503"}, # CHANGED
    ] # CHANGED
    assert row_fail["api_attempt_count"] == 4 # CHANGED
    assert row_fail["retry_count"] == 3 # CHANGED
    assert row_fail["fallback_count"] == 4 # CHANGED
    assert row_fail["status"] == "error" # CHANGED

    payload = supa_mod.build_supabase_payload(row_ok) # CHANGED
    assert payload["models_tried"] == GEMINI_MODEL_CHAIN # CHANGED
    assert payload["attempt_details"] == row_ok["attempt_details"] # CHANGED
    serialized = json.dumps(payload) # CHANGED
    assert fake_secret not in serialized # CHANGED
    assert "Diagnose apple scab spots" not in serialized # CHANGED


def test_supabase_payload_sanitizes_attempt_details_and_blocks_leaks(): # CHANGED
    """Per-attempt sanitizer must strip unexpected keys, prompts, and secrets.""" # CHANGED
    payload = supa_mod.build_supabase_payload( # CHANGED
        { # CHANGED
            "model_version": "gemini-3.8-flash", # CHANGED
            "input_type": "RAG", # CHANGED
            "latency_ms": 120.0, # CHANGED
            "status": "success", # CHANGED
            "models_tried": ["gemini-3.5-flash-lite", "gemini-3.8-flash"], # CHANGED
            "attempt_details": [ # CHANGED
                { # CHANGED
                    "attempt": 1, # CHANGED
                    "model": "gemini-3.5-flash-lite", # CHANGED
                    "outcome": "fallback", # CHANGED
                    "error_code": "503", # CHANGED
                    "raw_prompt": "PRIVATE_FARMER_INPUT", # CHANGED
                    "error_message": "SECRET_KEY_VALUE", # CHANGED
                }, # CHANGED
                { # CHANGED
                    "attempt": 2, # CHANGED
                    "model": "gemini-3.8-flash", # CHANGED
                    "outcome": "unexpected_outcome", # CHANGED
                    "error_code": "429;DROP TABLE", # CHANGED
                }, # CHANGED
            ], # CHANGED
        } # CHANGED
    ) # CHANGED
    assert payload["attempt_details"] == [ # CHANGED
        {"attempt": 1, "model": "gemini-3.5-flash-lite", "outcome": "fallback", "error_code": "503"}, # CHANGED
        {"attempt": 2, "model": "gemini-3.8-flash", "outcome": "error", "error_code": "429DROPTABLE"}, # CHANGED
    ] # CHANGED
    serialized = json.dumps(payload) # CHANGED
    assert "PRIVATE_FARMER_INPUT" not in serialized # CHANGED
    assert "SECRET_KEY_VALUE" not in serialized # CHANGED


def test_repeated_sample_clicks_without_refresh(monkeypatch: pytest.MonkeyPatch): # CHANGED
    """Apple Scab and all other samples must remain clickable repeatedly across turns.""" # CHANGED
    from streamlit.testing.v1 import AppTest # CHANGED

    monkeypatch.setenv("ENABLE_LIVE_MONITORING", "false") # CHANGED
    monkeypatch.setenv("GEMINI_API_KEY", "") # CHANGED
    monkeypatch.setenv("GOOGLE_API_KEY", "") # CHANGED

    app_file = str(ROOT_DIR / "interface" / "app.py") # CHANGED
    at = AppTest.from_file(app_file, default_timeout=15).run() # CHANGED
    assert not at.exception # CHANGED

    click_sequence = [ # CHANGED
        "sample_btn_apple_scab", # CHANGED
        "sample_btn_corn_gls", # CHANGED
        "sample_btn_apple_scab", # CHANGED
        "sample_btn_apple_scab", # CHANGED
        "sample_btn_soil_npk", # CHANGED
    ] # CHANGED
    for expected_turns, btn_key in enumerate(click_sequence, start=1): # CHANGED
        at.button(key=btn_key).click().run() # CHANGED
        assert not at.exception, f"Exception after clicking {btn_key}: {at.exception}" # CHANGED
        messages = at.session_state["messages"] # CHANGED
        assert len(messages) == expected_turns * 2, f"Turn {expected_turns} missing after clicking {btn_key}" # CHANGED
        assert at.session_state["pending_prompt"] is None # CHANGED
        for k in ("sample_btn_corn_gls", "sample_btn_apple_scab", "sample_btn_soil_npk"): # CHANGED
            assert at.button(key=k) is not None # CHANGED


def test_responsive_layout_contrast_menu_and_chip_alignment_css(): # CHANGED
    """Verify UI CSS enforces contrast, visible menu icon, aligned chips, and safe chat padding.""" # CHANGED
    app_source = (ROOT_DIR / "interface" / "app.py").read_text(encoding="utf-8") # CHANGED
    for token in ( # CHANGED
        "color-scheme: light", # CHANGED
        "env(safe-area-inset-bottom", # CHANGED
        "scroll-padding-bottom", # CHANGED
        "cis-bottom-spacer", # CHANGED
        "padding: 4.5rem", # CHANGED
        "padding: 4.25rem", # CHANGED
        "min-width: 2.75rem", # CHANGED
        "div[data-testid=\"stPopover\"] > button svg", # CHANGED
        "[data-testid=\"stElementContainer\"]:has(.cis-chips-anchor)", # CHANGED
        "display: none !important", # CHANGED
        "align-items: stretch !important", # CHANGED
        "min-height: 2.9rem !important", # CHANGED
        "[data-testid=\"stExpander\"]", # CHANGED
        "[data-testid=\"stCode\"]", # CHANGED
        "SAMPLE_PROMPTS", # CHANGED
        "_queue_sample_prompt", # CHANGED
        "_consume_pending_prompt", # CHANGED
        "_reset_chat_state", # CHANGED
        "sample_btn_corn_gls", # CHANGED
        "sample_btn_apple_scab", # CHANGED
        "sample_btn_soil_npk", # CHANGED
        "@media (max-width: 1024px)", # CHANGED
        "@media (max-width: 768px)", # CHANGED
    ): # CHANGED
        assert token in app_source, f"Missing UI fix token: {token}" # CHANGED


def test_mlops_nav_npk_dark_light_contrast_and_neutral_branding(): # CHANGED
    """Verify MLOps/Home nav buttons, NPK light/dark contrast colors, and neutral farmer UI.""" # CHANGED
    app_source = (ROOT_DIR / "interface" / "app.py").read_text(encoding="utf-8") # CHANGED
    dash_source = (ROOT_DIR / "interface" / "pages" / "1_MLOps_Monitoring.py").read_text(encoding="utf-8") # CHANGED

    # 1. Navigation buttons
    assert "MLOps Monitoring" in app_source # CHANGED
    assert 'key="nav_mlops_monitoring"' in app_source # CHANGED
    assert 'st.switch_page("pages/1_MLOps_Monitoring.py")' in app_source # CHANGED
    assert "Back to Home" in dash_source # CHANGED
    assert 'st.switch_page("app.py")' in dash_source # CHANGED
    assert 'key="nav_back_to_home_locked"' in dash_source # CHANGED
    assert 'key="nav_back_to_home_login"' in dash_source # CHANGED
    assert 'key="nav_back_to_home"' in dash_source # CHANGED

    # 2. NPK light/dark mode contrast tokens
    for token in ( # CHANGED
        "#FEF3C7", # CHANGED
        "#78350F", # CHANGED
        "#422006", # CHANGED
        "#FDE68A", # CHANGED
        "@media (prefers-color-scheme: dark)", # CHANGED
        ":focus-visible", # CHANGED
        ":active", # CHANGED
    ): # CHANGED
        assert token in app_source, f"Missing NPK contrast token: {token}" # CHANGED

    # 3. Neutral farmer-facing branding (no Gemini strings in app.py UI/docstrings)
    assert "gemini" not in app_source.lower() # CHANGED
    assert "AI Crop Intelligence" in app_source # CHANGED
    assert "Analyzing your crop..." in app_source # CHANGED
    assert "AI Agricultural Assistant" in app_source # CHANGED

    # 4. Actual model tracking retained in admin dashboard
    assert "model_used" in dash_source # CHANGED
    assert "Actual Gemini API Calls" in dash_source # CHANGED


def test_mlflow_training_history_snapshot_matches_schema_and_renders(monkeypatch: pytest.MonkeyPatch, tmp_path: Path): # CHANGED
    """Verify exported historical MLflow snapshot is real, valid, and used when mlruns/ is absent.""" # CHANGED
    from streamlit.testing.v1 import AppTest # CHANGED

    snap_path = ROOT_DIR / "mlops" / "mlflow_training_history.json" # CHANGED
    assert snap_path.is_file() # CHANGED
    snapshot = json.loads(snap_path.read_text(encoding="utf-8")) # CHANGED
    assert snapshot["source"] == "exported_local_mlruns_snapshot" # CHANGED
    assert snapshot["experiment_name"] == "crop_intelligence_mlops" # CHANGED
    assert len(snapshot["runs"]) >= 2 # CHANGED
    latest = snapshot["runs"][0] # CHANGED
    assert latest["run_id"] == "54c12266751449bc911ca8ec50a4de69" # CHANGED
    assert latest["status"] == "FINISHED" # CHANGED
    assert latest["metrics"]["accuracy"] == pytest.approx(0.9667, abs=1e-4) # CHANGED

    # Simulate Streamlit Cloud where local mlruns/ is empty and Supabase returns legacy + new rows
    monkeypatch.setenv("MONITORING_ADMIN_PASSWORD", "test-pass") # CHANGED
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "empty_mlruns").resolve().as_uri()) # CHANGED
    sample_rows = [ # CHANGED
        { # CHANGED
            "request_id": "fb642cec-30d5-4ebf-bab4-c39befdc6a69", # CHANGED
            "timestamp": "2026-12-26T16:36:08+00:00", # CHANGED
            "model_used": "local-router", # CHANGED
            "primary_model": "gemini-3.5-flash-lite", # CHANGED
            "input_type": "chat", # CHANGED
            "mode": "greeting", # CHANGED
            "api_attempt_count": 0, # CHANGED
            "latency_ms": 0.4, # CHANGED
            "retry_count": 0, # CHANGED
            "fallback_count": 0, # CHANGED
            "status": "success", # CHANGED
            "error_sanitized": None, # CHANGED
            "prompt_tokens": None, # CHANGED
            "completion_tokens": None, # CHANGED
            "total_tokens": None, # CHANGED
            "rag_retrieval_count": 0, # CHANGED
            "models_tried": [], # CHANGED
            "attempt_details": [], # CHANGED
            "mlflow_run_id": None, # CHANGED
            "environment": "staging", # CHANGED
        }, # CHANGED
        { # CHANGED
            "request_id": "11111111-1111-1111-1111-111111111112", # CHANGED
            "timestamp": "2026-12-27T07:30:00+00:00", # CHANGED
            "model_used": "gemini-3.1-flash-lite", # CHANGED
            "primary_model": "gemini-3.5-flash-lite", # CHANGED
            "input_type": "RAG", # CHANGED
            "mode": "text_diagnosis", # CHANGED
            "api_attempt_count": 2, # CHANGED
            "latency_ms": 450.2, # CHANGED
            "retry_count": 1, # CHANGED
            "fallback_count": 1, # CHANGED
            "status": "success", # CHANGED
            "error_sanitized": None, # CHANGED
            "prompt_tokens": 110, # CHANGED
            "completion_tokens": 80, # CHANGED
            "total_tokens": 190, # CHANGED
            "rag_retrieval_count": 3, # CHANGED
            "models_tried": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"], # CHANGED
            "attempt_details": [ # CHANGED
                {"attempt": 1, "model": "gemini-3.5-flash-lite", "outcome": "fallback", "error_code": "503"}, # CHANGED
                {"attempt": 2, "model": "gemini-3.1-flash-lite", "outcome": "success", "error_code": None}, # CHANGED
            ], # CHANGED
            "mlflow_run_id": None, # CHANGED
            "environment": "staging", # CHANGED
        }, # CHANGED
    ] # CHANGED
    monkeypatch.setattr( # CHANGED
        supa_mod, # CHANGED
        "fetch_telemetry_records", # CHANGED
        lambda **_kw: {"ok": True, "records": sample_rows, "error": None, "source": "supabase"}, # CHANGED
    ) # CHANGED
    at = AppTest.from_file(str(ROOT_DIR / "interface" / "pages" / "1_MLOps_Monitoring.py"), default_timeout=15) # CHANGED
    at.session_state["mlops_admin_authenticated"] = True # CHANGED
    at.run() # CHANGED
    assert not at.exception, f"Dashboard exception: {at.exception}" # CHANGED
    assert len(at.dataframe) >= 2 # telemetry events + MLflow historical snapshot table # CHANGED
