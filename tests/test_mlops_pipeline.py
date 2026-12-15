"""
Offline MLOps Unit & Integration Test Suite for Self_Learning_Crop_Intelligence_System.

Validates:
1. Secret hygiene (no hardcoded Google/Gemini API keys in tracked source files).
2. Tabular crop recommendation input validation, preprocessing, MLflow tracking,
   and output prediction format.
3. API retry/exponential-backoff/timeout wrapper behavior on simulated transient
   errors and structured Gemini response schema validation (offline mocks).
4. Fail-safe MLflow & JSONL inference logger execution (including read-only disk
   graceful degradation without exceptions).
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors as genai_errors
from PIL import Image
import pandas as pd
import pytest

from mlops.resilience import (
    execute_with_resilience,
    fetch_weather_telemetry,
    retry_with_backoff,
    run_with_timeout,
)
from mlops.tabular_crop import (
    FEATURE_COLUMNS,
    TabularCropRecommender,
    generate_crop_recommendation_dataset,
    preprocess_crop_dataframe,
    validate_crop_features,
)
from mlops.tracker import (
    log_inference_event,
    log_tabular_experiment,
    read_inference_logs,
)
from src.modular_vision.pipeline import FivePointResponseFormatter
from src.orchestrator.router import CropRouter

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_mlops_tracking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Prevent test executions from writing mocked telemetry into production mlruns/ or logs/."""
    import mlops.tracker as tracker_mod

    monkeypatch.setattr(tracker_mod, "DEFAULT_MLRUNS_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracker_mod, "DEFAULT_LOG_PATH", tmp_path / "logs" / "inference_log.jsonl")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def _sample_image() -> Image.Image:
    """Create a small synthetic leaf-green RGB image for offline vision tests."""
    return Image.new("RGB", (128, 128), color=(48, 130, 64))


# ---------------------------------------------------------------------------
# 1. Secret Hygiene
# ---------------------------------------------------------------------------


def test_secret_hygiene_no_hardcoded_api_keys():
    """Ensure zero hardcoded Gemini API keys appear anywhere in tracked source files."""
    forbidden_prefix = "AI" + "za"
    excluded_dirs = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "mlruns", "logs"}
    checked_extensions = {".py", ".yml", ".yaml", ".md", ".txt", ".toml"}

    offenders: list[str] = []
    for path in ROOT_DIR.rglob("*"):
        if any(part in excluded_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue
        if path.name == ".env":
            continue
        if path.suffix in checked_extensions or path.name in {"Dockerfile", ".env.example"}:
            content = path.read_text(encoding="utf-8", errors="ignore")
            if forbidden_prefix in content:
                offenders.append(str(path.relative_to(ROOT_DIR)))

    assert offenders == [], f"Potential hardcoded API key prefix found in: {offenders}"


# ---------------------------------------------------------------------------
# 2. Tabular Crop Recommendation Pipeline (Validation, Preprocessing, Prediction)
# ---------------------------------------------------------------------------


def test_tabular_crop_input_validation_and_preprocessing():
    """Verify strict feature bounds/type validation and DataFrame preprocessing."""
    valid = validate_crop_features(
        {
            "N": 80,
            "P": 48,
            "K": 40,
            "temperature": 24.0,
            "humidity": 82.0,
            "ph": 6.4,
            "rainfall": 220.0,
        }
    )
    assert set(valid.keys()) == set(FEATURE_COLUMNS)
    assert valid["N"] == 80.0

    # Lowercase NPK keys should normalize cleanly
    valid_lower = validate_crop_features(
        {
            "n": "75",
            "p": 45,
            "k": 25,
            "temperature": 22.0,
            "humidity": 65.0,
            "ph": 6.2,
            "rainfall": 85.0,
        }
    )
    assert valid_lower["N"] == 75.0

    with pytest.raises(ValueError, match="Missing required feature"):
        validate_crop_features({"N": 80, "P": 40})

    with pytest.raises(ValueError, match="outside valid agronomic bounds"):
        validate_crop_features(
            {"N": 80, "P": 40, "K": 40, "temperature": 25, "humidity": 70, "ph": 19.0, "rainfall": 100}
        )

    with pytest.raises(ValueError, match="must be finite"):
        validate_crop_features(
            {"N": math.nan, "P": 40, "K": 40, "temperature": 25, "humidity": 70, "ph": 6.5, "rainfall": 100}
        )

    with pytest.raises(ValueError, match="must be numeric"):
        validate_crop_features(
            {"N": True, "P": 40, "K": 40, "temperature": 25, "humidity": 70, "ph": 6.5, "rainfall": 100}
        )

    df = generate_crop_recommendation_dataset(n_samples_per_crop=12, random_state=42)
    # Inject a malformed row to ensure preprocessing filters invalid records cleanly
    bad_row = pd.DataFrame([{"N": "bad", "P": 40, "K": 40, "temperature": 25, "humidity": 70, "ph": 6.5, "rainfall": 100, "label": "rice"}])
    X, y = preprocess_crop_dataframe(pd.concat([df, bad_row], ignore_index=True))
    assert list(X.columns) == list(FEATURE_COLUMNS)
    assert len(X) == len(df)
    assert len(y) == len(df)


def test_tabular_crop_training_mlflow_and_prediction_format(tmp_path: Path):
    """Verify tabular training logs metrics/artifacts to MLflow and returns structured predictions."""
    mlruns_dir = tmp_path / "mlruns"
    log_path = tmp_path / "logs" / "inference_log.jsonl"

    recommender = TabularCropRecommender(model_version="rf-crop-test-v1")
    train_summary = recommender.train(
        n_estimators=40,
        max_depth=8,
        random_state=42,
        log_to_mlflow=True,
        mlruns_dir=mlruns_dir,
    )

    assert train_summary["metrics"]["accuracy"] >= 0.85
    assert train_summary["metrics"]["f1_macro"] >= 0.85
    assert train_summary["dataset_info"]["n_features"] == 7
    assert train_summary["mlflow_run_id"]
    assert mlruns_dir.is_dir()
    assert any(mlruns_dir.rglob("meta.yaml"))

    prediction = recommender.predict(
        {
            "N": 82,
            "P": 47,
            "K": 40,
            "temperature": 23.5,
            "humidity": 82.0,
            "ph": 6.4,
            "rainfall": 235.0,
        },
        top_k=3,
        log_inference=True,
        log_to_mlflow=True,
        log_path=log_path,
        mlruns_dir=mlruns_dir,
    )

    assert isinstance(prediction["recommended_crop"], str) and prediction["recommended_crop"]
    assert 0.0 < prediction["confidence"] <= 1.0
    assert len(prediction["top_k_recommendations"]) == 3
    assert prediction["model_version"] == "rf-crop-test-v1"
    for item in prediction["top_k_recommendations"]:
        assert isinstance(item["crop"], str) and item["crop"]
        assert 0.0 <= item["confidence"] <= 1.0

    logs = read_inference_logs(log_path=log_path)
    assert len(logs) == 1
    assert logs[0]["input_type"] == "tabular"
    assert logs[0]["status"] == "success"


# ---------------------------------------------------------------------------
# 3. API Resilience & Retry/Backoff Wrapper
# ---------------------------------------------------------------------------


def test_resilience_exponential_backoff_retries_and_timeout():
    """Verify max 3 retries with exponential backoff, non-retryable pass-through, and timeouts."""
    sleeps: list[float] = []
    attempts = {"count": 0}

    @retry_with_backoff(
        max_retries=3,
        timeout_seconds=2.0,
        initial_backoff=0.5,
        backoff_multiplier=2.0,
        sleep_fn=sleeps.append,
    )
    def flaky_api_call() -> dict[str, str]:
        attempts["count"] += 1
        if attempts["count"] <= 3:
            raise genai_errors.ServerError(
                503,
                {"error": {"code": 503, "message": "Service unavailable", "status": "UNAVAILABLE"}},
            )
        return {"status": "ok", "crop": "maize"}

    result = flaky_api_call()
    assert result == {"status": "ok", "crop": "maize"}
    assert attempts["count"] == 4
    assert sleeps == [0.5, 1.0, 2.0]

    # Exhausting 3 retries raises the transient exception
    sleeps.clear()

    def always_429() -> None:
        raise genai_errors.ClientError(
            429,
            {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
        )

    with pytest.raises(genai_errors.ClientError):
        execute_with_resilience(
            always_429,
            max_retries=3,
            timeout_seconds=2.0,
            initial_backoff=0.25,
            backoff_multiplier=2.0,
            sleep_fn=sleeps.append,
        )
    assert sleeps == [0.25, 0.5, 1.0]

    # Non-transient error fails immediately without retry
    sleeps.clear()
    with pytest.raises(ValueError):
        execute_with_resilience(
            lambda: (_ for _ in ()).throw(ValueError("Invalid input")),
            max_retries=3,
            sleep_fn=sleeps.append,
        )
    assert sleeps == []

    # Timeout enforcement
    def slow_call() -> str:
        time.sleep(0.25)
        return "done"

    with pytest.raises(TimeoutError):
        run_with_timeout(slow_call, timeout_seconds=0.03)


def test_weather_telemetry_resilience_with_mock_transport():
    """Verify weather API wrapper retries transient failures and degrades gracefully offline."""
    calls = {"n": 0}

    def flaky_weather(_url: str, _timeout: float) -> dict[str, object]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("Weather API timed out")
        return {
            "current": {
                "temperature_2m": 27.4,
                "relative_humidity_2m": 71.0,
                "precipitation": 1.2,
            }
        }

    ok_weather = fetch_weather_telemetry(
        latitude=12.97,
        longitude=77.59,
        timeout_seconds=2.0,
        max_retries=2,
        transport=flaky_weather,
    )
    assert ok_weather["status"] == "ok"
    assert ok_weather["temperature_c"] == 27.4
    assert ok_weather["retry_count"] == 1

    # Always failing weather transport returns offline fallback without raising
    offline_weather = fetch_weather_telemetry(
        timeout_seconds=1.0,
        max_retries=1,
        transport=lambda _u, _t: (_ for _ in ()).throw(ConnectionError("Network down")),
    )
    assert offline_weather["status"] == "fallback"
    assert offline_weather["error"] is not None


def test_gemini_structured_response_schema_with_simulated_transient_error():
    """Verify CropRouter returns valid non-empty structured output across mocked transient errors."""
    err_503 = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "message": "Temporary overload", "status": "UNAVAILABLE"}},
    )
    ok_response = SimpleNamespace(
        text=(
            "1. **Diagnosis:** PlantVillage (Corn) — Northern Corn Leaf Blight\n"
            "2. **Reason:** Exserohilum turcicum fungal spores thriving in high humidity.\n"
            "3. **Chemical Solution:** Propiconazole 25% EC at 1 mL/L foliar spray.\n"
            "4. **Organic Solution:** Trichoderma viride foliar formulation and residue removal.\n"
            "5. **What to do next:** Scout lower leaves every 5 days and rotate crops."
        )
    )
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [err_503, ok_response]

    router = CropRouter(
        client=mock_client,
        model_name="gemini-2.5-flash",
        model_chain=["gemini-2.5-flash", "gemini-3.5-flash-lite"],
        backoff_seconds=0.0,
    )
    result = router.route(
        query="Diagnose cigar-shaped lesions on corn leaf",
        image=_sample_image(),
        soil_params={"n": 85, "p": 40, "k": 45, "ph": 6.4},
    )

    assert result["used_live_api"] is True
    assert result["mode"] == "multimodal_diagnosis"
    assert result["model"] == "gemini-3.5-flash-lite"
    assert result["response"].strip() != ""
    assert result["taxonomies"]
    assert result["soil_assessment"]["n_status"] == "Optimal"
    assert result["is_five_point"] is True
    assert FivePointResponseFormatter.validate_five_point_format(result["response"])


# ---------------------------------------------------------------------------
# 4. MLflow & JSONL Inference Logger + Fail-Safe Graceful Degradation
# ---------------------------------------------------------------------------


def test_inference_logger_records_mlflow_and_jsonl_without_errors(tmp_path: Path):
    """Verify inference logger records model version, input type, latency, retries, and status."""
    log_path = tmp_path / "logs" / "inference_log.jsonl"
    mlruns_dir = tmp_path / "mlruns"

    for input_type, model_ver, retries, status, err in (
        ("image", "gemini-2.5-flash", 0, "success", None),
        ("RAG", "gemini-2.5-flash", 1, "success", None),
        ("tabular", "rf-crop-recommender-v1", 0, "success", None),
    ):
        rec = log_inference_event(
            model_version=model_ver,
            input_type=input_type,
            latency_ms=42.5,
            retry_count=retries,
            status=status,
            error=err,
            log_to_mlflow=True,
            log_path=log_path,
            mlruns_dir=mlruns_dir,
        )
        assert rec["model_version"] == model_ver
        assert rec["input_type"] == input_type
        assert rec["latency_ms"] == 42.5
        assert rec["retry_count"] == retries
        assert rec["status"] == status
        assert rec["timestamp"]

    entries = read_inference_logs(log_path=log_path)
    assert len(entries) == 3
    assert [e["input_type"] for e in entries] == ["image", "RAG", "tabular"]
    assert any(mlruns_dir.rglob("inference_event.json"))


def test_mlflow_and_jsonl_fail_safe_on_readonly_filesystem(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Verify MLflow/disk errors never raise exceptions or crash the main application."""
    bad_dir = tmp_path / "readonly"

    def raise_readonly(*_args, **_kwargs):
        raise PermissionError("Simulated read-only Streamlit Cloud filesystem")

    monkeypatch.setattr(Path, "mkdir", raise_readonly)

    # Must NOT raise on inference logging
    rec = log_inference_event(
        model_version="gemini-2.5-flash",
        input_type="RAG",
        latency_ms=15.2,
        retry_count=2,
        status="fallback",
        error="Simulated failure",
        log_to_mlflow=True,
        log_path=bad_dir / "inference_log.jsonl",
        mlruns_dir=bad_dir / "mlruns",
    )
    assert rec["model_version"] == "gemini-2.5-flash"
    assert rec["input_type"] == "RAG"

    # Must NOT raise on tabular MLflow experiment logging
    run_id = log_tabular_experiment(
        model=None,
        params={"n_estimators": 10},
        metrics={"accuracy": 0.95},
        dataset_info={"n_samples": 100, "n_features": 7, "feature_names": list(FEATURE_COLUMNS)},
        mlruns_dir=bad_dir / "mlruns",
    )
    assert run_id is None


def test_mlflow_tracking_uri_consistency_and_restart_persistence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Verify MLFLOW_TRACKING_URI precedence, unique Run IDs, and persistence across client restart."""
    import mlflow
    import mlops.tracker as tracker_mod

    iso_mlruns = tmp_path / "mlruns"
    iso_logs = tmp_path / "logs" / "inference_log.jsonl"
    monkeypatch.setattr(tracker_mod, "DEFAULT_MLRUNS_DIR", iso_mlruns)
    monkeypatch.setattr(tracker_mod, "DEFAULT_LOG_PATH", iso_logs)

    expected_uri = iso_mlruns.resolve().as_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", expected_uri)
    assert tracker_mod.get_tracking_uri() == expected_uri

    run_ids: list[str] = []
    for inp_type, mode_name, err in (
        ("chat", "greeting", None),
        ("RAG", "text_diagnosis", None),
        ("image", "multimodal_diagnosis", "Simulated timeout"),
    ):
        rec = log_inference_event(
            model_version="gemini-3.5-flash-lite",
            input_type=inp_type,
            latency_ms=12.4,
            retry_count=1 if err else 0,
            status="error" if err else "success",
            error=err,
            metadata={
                "mode": mode_name,
                "kb_matches": 2 if inp_type == "RAG" else 0,
                "kb_datasets": "PlantVillage (Corn)" if inp_type == "RAG" else "",
                "response_chars": 180,
                "image": {"bytes": 512} if inp_type == "image" else None,
            },
            log_to_mlflow=True,
        )
        assert rec["run_id"]
        run_ids.append(rec["run_id"])

    # Every run must receive a unique Run ID
    assert len(set(run_ids)) == 3

    # Simulate restarting MLflow client against the same tracking URI
    restarted_client = mlflow.tracking.MlflowClient(tracking_uri=expected_uri)
    exp = restarted_client.get_experiment_by_name(tracker_mod.DEFAULT_INFERENCE_EXPERIMENT_NAME)
    assert exp is not None
    persisted = restarted_client.search_runs(experiment_ids=[exp.experiment_id])
    persisted_ids = {r.info.run_id for r in persisted}
    assert set(run_ids).issubset(persisted_ids)

    for r in persisted:
        assert r.info.status == "FINISHED"
        assert "latency_ms" in r.data.metrics
        assert "model_version" in r.data.params
        assert "has_error" in r.data.params
        artifacts = restarted_client.list_artifacts(r.info.run_id)
        assert any(a.path == "inference_event.json" for a in artifacts)


def test_router_tracks_chat_rag_and_image_operations_in_mlflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    """Verify CropRouter creates distinct MLflow runs for greeting/chat, RAG, and image queries."""
    import mlflow
    import mlops.tracker as tracker_mod

    iso_mlruns = tmp_path / "mlruns"
    iso_logs = tmp_path / "logs" / "inference_log.jsonl"
    monkeypatch.setattr(tracker_mod, "DEFAULT_MLRUNS_DIR", iso_mlruns)
    monkeypatch.setattr(tracker_mod, "DEFAULT_LOG_PATH", iso_logs)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text="Water crops early morning to minimize evaporation."),
        SimpleNamespace(
            text=(
                "1. **Diagnosis:** PlantVillage (Corn) — Common Rust\n"
                "2. **Reason:** Puccinia sorghi spores.\n"
                "3. **Chemical Solution:** Mancozeb 2.5 g/L.\n"
                "4. **Organic Solution:** Wettable sulfur 2 g/L.\n"
                "5. **What to do next:** Scout weekly."
            )
        ),
        SimpleNamespace(
            text=(
                "1. **Diagnosis:** FGVC8 (Apple) — Apple Scab\n"
                "2. **Reason:** Venturia inaequalis.\n"
                "3. **Chemical Solution:** Captan 2 g/L.\n"
                "4. **Organic Solution:** Wettable sulfur.\n"
                "5. **What to do next:** Rake fallen leaves."
            )
        ),
    ]

    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")
    router.route(query="Hello")
    router.route(query="Tell me a short farming tip")
    router.route(query="Diagnose rust pustules on corn leaves")
    router.route(query="Check this apple leaf", image=_sample_image())

    client = mlflow.tracking.MlflowClient(tracking_uri=iso_mlruns.resolve().as_uri())
    exp = client.get_experiment_by_name(tracker_mod.DEFAULT_INFERENCE_EXPERIMENT_NAME)
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 4
    assert len({r.info.run_id for r in runs}) == 4
    assert sorted(r.data.params["input_type"] for r in runs) == ["RAG", "chat", "chat", "image"]
