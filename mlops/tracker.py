"""
Fail-Safe MLflow Experiment & Inference Tracking Utilities.

Provides:
1. MLflow experiment tracking for the tabular crop recommendation pipeline
   (hyperparameters, dataset metadata, accuracy/F1 metrics, and sklearn model artifacts
   persisted locally under `mlruns/`).
2. Structured inference logging for Gemini (`image` / `RAG`) and `tabular`
   predictions — recording timestamp, exact model version, input type, latency (ms),
   retry count, and success/error status to both `mlruns/` and `logs/inference_log.jsonl`.

All disk and MLflow operations are wrapped in `try...except` blocks so read-only
environments (such as Streamlit Cloud) or tracking failures NEVER crash the main app.
"""
from __future__ import annotations

from datetime import datetime, timezone
import inspect
import json
import logging
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence # CHANGED
import uuid # CHANGED

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MLRUNS_DIR = ROOT_DIR / "mlruns"
DEFAULT_LOG_PATH = ROOT_DIR / "logs" / "inference_log.jsonl"
DEFAULT_EXPERIMENT_NAME = "crop_intelligence_mlops"
DEFAULT_INFERENCE_EXPERIMENT_NAME = "crop_intelligence_inference"

INPUT_TYPE_ALIASES: Dict[str, str] = {
    "image": "image",
    "multimodal": "image",
    "vision": "image",
    "rag": "RAG",
    "text": "RAG",
    "tabular": "tabular",
    "chat": "chat",
    "greeting": "chat",
    "conversational_chat": "chat",
}


def _normalize_input_type(input_type: str) -> str:
    """Normalize input type labels to canonical ('image', 'RAG', 'tabular', 'chat')."""
    cleaned = (input_type or "RAG").strip()
    return INPUT_TYPE_ALIASES.get(cleaned.lower(), cleaned)


def get_tracking_uri(
    mlruns_dir: Optional[Path] = None,
    tracking_uri: Optional[str] = None,
) -> str:
    """
    Resolve MLflow tracking URI consistently for backend and MLflow UI.

    Precedence:
    1. Explicit `tracking_uri` argument.
    2. Explicit `mlruns_dir` argument (used by isolated tests).
    3. `MLFLOW_TRACKING_URI` environment variable.
    4. Local project store `file://<repo_root>/mlruns`.
    """
    if tracking_uri and str(tracking_uri).strip():
        return str(tracking_uri).strip()
    if mlruns_dir is not None:
        target_dir = Path(mlruns_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir.resolve().as_uri()
    env_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if env_uri:
        return env_uri
    DEFAULT_MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    return DEFAULT_MLRUNS_DIR.resolve().as_uri()


def _import_mlflow(tracking_uri: Optional[str] = None) -> Any:
    """Lazily import mlflow with file-store enabled for local `file://` URIs."""
    if not tracking_uri or tracking_uri.startswith("file://"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow  # type: ignore import-untyped

    return mlflow


def _ensure_clean_active_run(mlflow_mod: Any) -> None:
    """Close any leaked active run from an unrelated caller before starting a fresh run."""
    try:
        if mlflow_mod.active_run() is not None:
            mlflow_mod.end_run()
    except Exception:  # noqa: BLE001
        pass


def _truncate_param(value: Any, max_len: int = 240) -> str:
    """Safely format and bound MLflow parameter values."""
    text = str(value)
    if len(text) > max_len:
        return text[: max_len - 3] + "..."
    return text


def _log_sklearn_model_artifact(mlflow_mod: Any, model: Any, artifact_name: str) -> None:
    """Log a scikit-learn model to the active MLflow run with version-safe fallback."""
    try:
        import mlflow.sklearn  # type: ignore import-untyped

        sig = inspect.signature(mlflow.sklearn.log_model)
        if "name" in sig.parameters:
            mlflow.sklearn.log_model(sk_model=model, name=artifact_name)
        else:
            mlflow.sklearn.log_model(sk_model=model, artifact_path=artifact_name)
        return
    except Exception as exc:  # noqa: BLE001
        logger.debug("mlflow.sklearn.log_model fallback to pickle artifact: %s", exc)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_file = Path(tmpdir) / f"{artifact_name}.pkl"
        with model_file.open("wb") as fh:
            pickle.dump(model, fh)
        mlflow_mod.log_artifact(str(model_file), artifact_path=artifact_name)


def log_tabular_experiment(
    model: Any,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    dataset_info: Mapping[str, Any],
    mlruns_dir: Optional[Path] = None,
    tracking_uri: Optional[str] = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    run_name: str = "tabular_crop_recommender",
) -> Optional[str]:
    """
    Log tabular crop recommendation training run, metrics, and model artifact to MLflow.

    Returns the MLflow `run_id` on success, or `None` on graceful degradation.
    """
    try:
        uri = get_tracking_uri(mlruns_dir=mlruns_dir, tracking_uri=tracking_uri)
        mlflow = _import_mlflow(uri)
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name)

        _ensure_clean_active_run(mlflow)
        with mlflow.start_run(run_name=run_name) as run:
            flat_params: Dict[str, Any] = {
                str(k): (
                    _truncate_param(", ".join(str(x) for x in v))
                    if isinstance(v, (list, tuple))
                    else _truncate_param(v)
                )
                for k, v in params.items()
            }
            for ds_key in ("n_samples", "n_features", "n_classes"):
                if ds_key in dataset_info:
                    flat_params[f"dataset_{ds_key}"] = dataset_info[ds_key]
            if "feature_names" in dataset_info:
                flat_params["dataset_features"] = ", ".join(
                    str(f) for f in dataset_info["feature_names"]
                )

            if flat_params:
                mlflow.log_params(flat_params)

            numeric_metrics = {
                str(k): float(v)
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            }
            if numeric_metrics:
                mlflow.log_metrics(numeric_metrics)

            mlflow.log_dict(dict(dataset_info), "dataset_metadata.json")
            if model is not None:
                _log_sklearn_model_artifact(mlflow, model, "crop_recommender_model")

            return str(run.info.run_id)
    except Exception as exc:  # noqa: BLE001 - never crash app on tracking error
        logger.warning("MLflow tabular experiment logging skipped (%s: %s)", type(exc).__name__, exc)
        return None


def log_inference_event(
    model_version: str,
    input_type: str,
    latency_ms: float,
    retry_count: int = 0,
    status: str = "success",
    error: Optional[str] = None,
    metadata: Optional[Mapping[str, Any]] = None,
    log_to_mlflow: bool = True,
    log_path: Optional[Path] = None,
    mlruns_dir: Optional[Path] = None,
    tracking_uri: Optional[str] = None,
    experiment_name: str = DEFAULT_INFERENCE_EXPERIMENT_NAME,
    request_id: Optional[str] = None, # CHANGED
    api_attempt_count: Optional[int] = None, # CHANGED
    fallback_count: Optional[int] = None, # CHANGED
    token_usage: Optional[Mapping[str, Optional[int]]] = None, # CHANGED
    rag_retrieval_count: Optional[int] = None, # CHANGED
    primary_model: Optional[str] = None, # CHANGED
    models_tried: Optional[Sequence[str]] = None, # CHANGED
    attempt_details: Optional[Sequence[Mapping[str, Any]]] = None, # CHANGED
    log_to_supabase: Optional[bool] = None, # CHANGED
) -> Dict[str, Any]:
    """
    Record an API or model inference event to `logs/inference_log.jsonl`, MLflow, # CHANGED
    and (when `ENABLE_LIVE_MONITORING=true`) Supabase persistent telemetry. # CHANGED

    Wrapped in fail-safe `try...except` blocks so read-only filesystems or
    tracking issues never disrupt user-facing inference responses.
    """
    canonical_input_type = _normalize_input_type(input_type)
    meta_dict = dict(metadata) if metadata else {}
    resolved_request_id = str(request_id).strip() if request_id else str(uuid.uuid4()) # CHANGED
    resolved_api_attempts = max(0, int(api_attempt_count)) if api_attempt_count is not None else 0 # CHANGED
    resolved_fallback_count = max(0, int(fallback_count)) if fallback_count is not None else 0 # CHANGED
    resolved_rag_count = ( # CHANGED
        max(0, int(rag_retrieval_count)) # CHANGED
        if rag_retrieval_count is not None # CHANGED
        else max(0, int(meta_dict.get("kb_matches") or 0)) # CHANGED
    ) # CHANGED
    resolved_tokens = dict(token_usage) if isinstance(token_usage, Mapping) else {} # CHANGED
    resolved_models_tried = [str(m) for m in models_tried] if models_tried else [] # CHANGED
    resolved_attempt_details = [dict(a) for a in attempt_details if isinstance(a, Mapping)] if attempt_details else [] # CHANGED
    record: Dict[str, Any] = {
        "request_id": resolved_request_id, # CHANGED
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": None,
        "model_version": str(model_version or "unknown"),
        "primary_model": str(primary_model) if primary_model else None, # CHANGED
        "models_tried": resolved_models_tried, # CHANGED
        "attempt_details": resolved_attempt_details, # CHANGED
        "input_type": canonical_input_type,
        "api_attempt_count": resolved_api_attempts, # CHANGED
        "latency_ms": round(max(0.0, float(latency_ms)), 3),
        "retry_count": max(0, int(retry_count)),
        "fallback_count": resolved_fallback_count, # CHANGED
        "status": str(status or "unknown"),
        "error": str(error) if error else None,
        "token_usage": resolved_tokens, # CHANGED
        "rag_retrieval_count": resolved_rag_count, # CHANGED
        "metadata": meta_dict,
    }

    # 1. Persist telemetry metrics, parameters, and JSON event artifact to MLflow
    if log_to_mlflow:
        try:
            uri = get_tracking_uri(mlruns_dir=mlruns_dir, tracking_uri=tracking_uri)
            mlflow = _import_mlflow(uri)
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment_name)

            _ensure_clean_active_run(mlflow)
            run_name = f"inference_{canonical_input_type.lower()}"
            with mlflow.start_run(run_name=run_name) as run:
                record["run_id"] = str(run.info.run_id)
                params_payload: Dict[str, str] = {
                    "model_version": _truncate_param(record["model_version"]),
                    "input_type": _truncate_param(record["input_type"]),
                    "status": _truncate_param(record["status"]),
                    "has_error": "true" if record["error"] else "false",
                }
                if meta_dict.get("mode"):
                    params_payload["mode"] = _truncate_param(meta_dict["mode"])
                if meta_dict.get("kb_datasets"):
                    params_payload["kb_datasets"] = _truncate_param(meta_dict["kb_datasets"])
                if resolved_models_tried: # CHANGED
                    params_payload["models_tried"] = _truncate_param(" -> ".join(resolved_models_tried)) # CHANGED
                if record["error"]:
                    params_payload["error_summary"] = _truncate_param(record["error"])

                metrics_payload: Dict[str, float] = {
                    "latency_ms": float(record["latency_ms"]),
                    "retry_count": float(record["retry_count"]),
                    "api_attempt_count": float(record["api_attempt_count"]), # CHANGED
                    "fallback_count": float(record["fallback_count"]), # CHANGED
                    "rag_retrieval_count": float(record["rag_retrieval_count"]), # CHANGED
                    "success": 1.0 if record["status"] == "success" else 0.0,
                }
                if isinstance(resolved_tokens.get("total_tokens"), (int, float)): # CHANGED
                    metrics_payload["total_tokens"] = float(resolved_tokens["total_tokens"]) # CHANGED
                if isinstance(meta_dict.get("kb_matches"), (int, float)):
                    metrics_payload["kb_match_count"] = float(meta_dict["kb_matches"])
                if isinstance(meta_dict.get("response_chars"), (int, float)):
                    metrics_payload["response_chars"] = float(meta_dict["response_chars"])
                img_meta = meta_dict.get("image")
                if isinstance(img_meta, Mapping) and isinstance(img_meta.get("bytes"), (int, float)):
                    metrics_payload["image_bytes"] = float(img_meta["bytes"])

                mlflow.log_params(params_payload)
                mlflow.log_metrics(metrics_payload)
                mlflow.log_dict(record, "inference_event.json")
        except Exception as exc:  # noqa: BLE001 - fail-safe on MLflow error
            logger.warning("MLflow inference logging skipped (%s: %s)", type(exc).__name__, exc)

    # 2. Persist lightweight structured JSONL audit log (includes run_id when tracked)
    try:
        target_log = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        target_log.parent.mkdir(parents=True, exist_ok=True)
        with target_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001 - fail-safe on read-only disk
        logger.warning("JSONL inference logging skipped (%s: %s)", type(exc).__name__, exc)

    # 3. Persist sanitized operational telemetry to Supabase (feature-flag gated, fail-safe) # CHANGED
    try: # CHANGED
        from mlops.supabase_telemetry import ( # CHANGED
            insert_telemetry_record, # CHANGED
            is_live_monitoring_enabled, # CHANGED
        ) # CHANGED

        should_send = is_live_monitoring_enabled() if log_to_supabase is None else bool(log_to_supabase) # CHANGED
        if should_send: # CHANGED
            insert_telemetry_record(record) # CHANGED
    except Exception as exc:  # noqa: BLE001 - never crash app on monitoring error # CHANGED
        logger.warning("Supabase telemetry dispatch skipped (%s: %s)", type(exc).__name__, exc) # CHANGED

    return record


def read_inference_logs(
    log_path: Optional[Path] = None,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Safely read structured inference events from `logs/inference_log.jsonl`."""
    try:
        target_log = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        if not target_log.is_file():
            return []
        entries: List[Dict[str, Any]] = []
        with target_log.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    entries.append(json.loads(stripped))
                except json.JSONDecodeError:
                    continue
        if limit is not None and limit > 0:
            return entries[-limit:]
        return entries
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read inference logs (%s: %s)", type(exc).__name__, exc)
        return []
