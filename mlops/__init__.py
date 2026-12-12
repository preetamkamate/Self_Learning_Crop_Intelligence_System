"""
MLOps Package for Self-Learning Crop Intelligence System.

Provides fail-safe MLflow experiment & inference tracking, API resilience
(timeout + exponential backoff retries), and tabular crop recommendation.
"""
from __future__ import annotations

from mlops.resilience import (
    DEFAULT_BACKOFF_MULTIPLIER,
    DEFAULT_INITIAL_BACKOFF_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_TIMEOUT_SECONDS,
    execute_with_resilience,
    fetch_weather_telemetry,
    is_transient_api_error,
    retry_with_backoff,
    run_with_timeout,
)
from mlops.tabular_crop import (
    FEATURE_COLUMNS,
    FEATURE_RANGES,
    TabularCropRecommender,
    generate_crop_recommendation_dataset,
    preprocess_crop_dataframe,
    validate_crop_features,
)
from mlops.tracker import (
    DEFAULT_EXPERIMENT_NAME,
    DEFAULT_LOG_PATH,
    DEFAULT_MLRUNS_DIR,
    log_inference_event,
    log_tabular_experiment,
    read_inference_logs,
)

__all__ = [
    "DEFAULT_BACKOFF_MULTIPLIER",
    "DEFAULT_EXPERIMENT_NAME",
    "DEFAULT_INITIAL_BACKOFF_SECONDS",
    "DEFAULT_LOG_PATH",
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MLRUNS_DIR",
    "DEFAULT_TIMEOUT_SECONDS",
    "FEATURE_COLUMNS",
    "FEATURE_RANGES",
    "TabularCropRecommender",
    "execute_with_resilience",
    "fetch_weather_telemetry",
    "generate_crop_recommendation_dataset",
    "is_transient_api_error",
    "log_inference_event",
    "log_tabular_experiment",
    "preprocess_crop_dataframe",
    "read_inference_logs",
    "retry_with_backoff",
    "run_with_timeout",
    "validate_crop_features",
]
