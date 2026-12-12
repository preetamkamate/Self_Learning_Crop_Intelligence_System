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
from typing import Any, Dict, List, Mapping, Optional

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
}


def _normalize_input_type(input_type: str) -> str:
    """Normalize input type labels to canonical ('image', 'RAG', 'tabular')."""
    cleaned = (input_type or "RAG").strip()
    return INPUT_TYPE_ALIASES.get(cleaned.lower(), cleaned)


def get_tracking_uri(mlruns_dir: Optional[Path] = None) -> str:
    """Resolve local file URI for MLflow `mlruns/` storage."""
    target_dir = Path(mlruns_dir) if mlruns_dir is not None else DEFAULT_MLRUNS_DIR
    return target_dir.resolve().as_uri()


def _import_mlflow() -> Any:
    """Lazily import mlflow with file-store enabled and agent hint silenced."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow  # type: ignore import-untyped

    return mlflow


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
        target_dir = Path(mlruns_dir) if mlruns_dir is not None else DEFAULT_MLRUNS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        uri = tracking_uri or get_tracking_uri(target_dir)

        mlflow = _import_mlflow()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name)

        active_run = mlflow.active_run()
        with mlflow.start_run(run_name=run_name, nested=active_run is not None) as run:
            flat_params: Dict[str, Any] = {
                str(k): (
                    ", ".join(str(x) for x in v)
                    if isinstance(v, (list, tuple))
                    else str(v)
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
) -> Dict[str, Any]:
    """
    Record an API or model inference event to `logs/inference_log.jsonl` and MLflow.

    Wrapped in fail-safe `try...except` blocks so read-only filesystems or
    tracking issues never disrupt user-facing inference responses.
    """
    canonical_input_type = _normalize_input_type(input_type)
    record: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": str(model_version or "unknown"),
        "input_type": canonical_input_type,
        "latency_ms": round(max(0.0, float(latency_ms)), 3),
        "retry_count": max(0, int(retry_count)),
        "status": str(status or "unknown"),
        "error": str(error) if error else None,
        "metadata": dict(metadata) if metadata else {},
    }

    # 1. Persist lightweight structured JSONL audit log
    try:
        target_log = Path(log_path) if log_path is not None else DEFAULT_LOG_PATH
        target_log.parent.mkdir(parents=True, exist_ok=True)
        with target_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001 - fail-safe on read-only disk
        logger.warning("JSONL inference logging skipped (%s: %s)", type(exc).__name__, exc)

    # 2. Persist telemetry metrics and JSON event artifact to MLflow
    if log_to_mlflow:
        try:
            target_mlruns = Path(mlruns_dir) if mlruns_dir is not None else DEFAULT_MLRUNS_DIR
            target_mlruns.mkdir(parents=True, exist_ok=True)
            uri = tracking_uri or get_tracking_uri(target_mlruns)

            mlflow = _import_mlflow()
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment_name)

            active_run = mlflow.active_run()
            run_name = f"inference_{canonical_input_type.lower()}"
            with mlflow.start_run(run_name=run_name, nested=active_run is not None):
                mlflow.log_params(
                    {
                        "model_version": record["model_version"],
                        "input_type": record["input_type"],
                        "status": record["status"],
                    }
                )
                mlflow.log_metrics(
                    {
                        "latency_ms": float(record["latency_ms"]),
                        "retry_count": float(record["retry_count"]),
                        "success": 1.0 if record["status"] == "success" else 0.0,
                    }
                )
                mlflow.log_dict(record, "inference_event.json")
        except Exception as exc:  # noqa: BLE001 - fail-safe on MLflow error
            logger.warning("MLflow inference logging skipped (%s: %s)", type(exc).__name__, exc)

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
