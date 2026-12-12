"""
Tabular Crop Recommendation Pipeline with Input Validation, Preprocessing & MLflow Tracking.

Complements the Gemini multimodal vision and ICAR/IIHR RAG layers by predicting
suitable crops from soil NPK, pH, and weather telemetry (`N`, `P`, `K`,
`temperature`, `humidity`, `ph`, `rainfall`) using scikit-learn, with automatic
MLflow experiment tracking under `mlruns/`.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlops.tracker import log_inference_event, log_tabular_experiment

logger = logging.getLogger(__name__)

FEATURE_COLUMNS: Tuple[str, ...] = (
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
)

FEATURE_RANGES: Dict[str, Tuple[float, float]] = {
    "N": (0.0, 300.0),
    "P": (0.0, 300.0),
    "K": (0.0, 300.0),
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "ph": (0.0, 14.0),
    "rainfall": (0.0, 1000.0),
}

# Reference agronomic profiles (mean, std) per crop aligned with ICAR/IIHR crops
CROP_PROFILES: Dict[str, Dict[str, Tuple[float, float]]] = {
    "rice": {
        "N": (80.0, 12.0), "P": (48.0, 8.0), "K": (40.0, 6.0),
        "temperature": (23.7, 2.0), "humidity": (82.0, 4.0), "ph": (6.4, 0.4), "rainfall": (236.0, 25.0),
    },
    "maize": {
        "N": (78.0, 10.0), "P": (48.0, 7.0), "K": (20.0, 4.0),
        "temperature": (22.4, 2.5), "humidity": (65.0, 6.0), "ph": (6.2, 0.4), "rainfall": (85.0, 15.0),
    },
    "apple": {
        "N": (20.0, 6.0), "P": (134.0, 12.0), "K": (200.0, 15.0),
        "temperature": (22.6, 2.2), "humidity": (92.0, 3.0), "ph": (5.9, 0.3), "rainfall": (112.0, 15.0),
    },
    "cassava": {
        "N": (45.0, 8.0), "P": (35.0, 6.0), "K": (75.0, 10.0),
        "temperature": (28.0, 2.0), "humidity": (72.0, 5.0), "ph": (5.8, 0.4), "rainfall": (140.0, 20.0),
    },
    "tomato": {
        "N": (105.0, 12.0), "P": (55.0, 8.0), "K": (60.0, 8.0),
        "temperature": (24.5, 2.0), "humidity": (68.0, 5.0), "ph": (6.5, 0.3), "rainfall": (70.0, 12.0),
    },
    "chilli": {
        "N": (95.0, 10.0), "P": (50.0, 7.0), "K": (50.0, 7.0),
        "temperature": (26.5, 2.0), "humidity": (62.0, 5.0), "ph": (6.3, 0.3), "rainfall": (65.0, 10.0),
    },
    "mango": {
        "N": (20.0, 6.0), "P": (27.0, 6.0), "K": (30.0, 6.0),
        "temperature": (31.2, 2.5), "humidity": (50.0, 6.0), "ph": (5.8, 0.4), "rainfall": (95.0, 12.0),
    },
    "banana": {
        "N": (100.0, 12.0), "P": (82.0, 10.0), "K": (50.0, 8.0),
        "temperature": (27.4, 2.0), "humidity": (80.0, 4.0), "ph": (6.0, 0.3), "rainfall": (105.0, 15.0),
    },
    "chickpea": {
        "N": (40.0, 8.0), "P": (68.0, 8.0), "K": (80.0, 8.0),
        "temperature": (18.9, 2.0), "humidity": (17.0, 4.0), "ph": (7.3, 0.4), "rainfall": (80.0, 12.0),
    },
    "cotton": {
        "N": (118.0, 12.0), "P": (46.0, 7.0), "K": (20.0, 5.0),
        "temperature": (24.0, 2.0), "humidity": (79.0, 5.0), "ph": (6.9, 0.4), "rainfall": (80.0, 12.0),
    },
}


def validate_crop_features(features: Mapping[str, Any]) -> Dict[str, float]:
    """
    Validate and normalize tabular crop recommendation input features.

    Accepts canonical feature names (`N`, `P`, `K`, `temperature`, `humidity`,
    `ph`, `rainfall`) as well as lowercase equivalents (`n`, `p`, `k`).
    Raises `ValueError` on missing, non-numeric, NaN/Inf, or out-of-range inputs.
    """
    if not isinstance(features, Mapping):
        raise ValueError(f"Expected mapping of soil/weather features, got {type(features).__name__}.")

    lowered_map = {str(k).strip().lower(): v for k, v in features.items()}
    validated: Dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        raw_val = features.get(col) if col in features else lowered_map.get(col.lower())
        if raw_val is None or raw_val == "":
            raise ValueError(f"Missing required feature '{col}'.")
        if isinstance(raw_val, bool):
            raise ValueError(f"Feature '{col}' must be numeric, got bool.")

        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric, got {raw_val!r}.") from exc

        if not math.isfinite(num_val):
            raise ValueError(f"Feature '{col}' must be finite, got {raw_val!r}.")

        low, high = FEATURE_RANGES[col]
        if num_val < low or num_val > high:
            raise ValueError(
                f"Feature '{col}' value {num_val} is outside valid agronomic bounds [{low}, {high}]."
            )
        validated[col] = num_val

    return validated


def generate_crop_recommendation_dataset(
    n_samples_per_crop: int = 30,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic, ICAR/FAO-grounded tabular crop recommendation DataFrame."""
    rng = np.random.default_rng(random_state)
    rows: List[Dict[str, Any]] = []

    for crop_name, specs in CROP_PROFILES.items():
        for _ in range(max(5, int(n_samples_per_crop))):
            row: Dict[str, Any] = {}
            for col in FEATURE_COLUMNS:
                mean, std = specs[col]
                low, high = FEATURE_RANGES[col]
                val = float(np.clip(rng.normal(mean, std), low, high))
                row[col] = round(val, 2)
            row["label"] = crop_name
            rows.append(row)

    return pd.DataFrame(rows)


def preprocess_crop_dataframe(
    df: pd.DataFrame,
    target_column: str = "label",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate and preprocess a crop recommendation DataFrame into `(X, y)`."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input crop dataset must be a non-empty pandas DataFrame.")

    missing = [col for col in (*FEATURE_COLUMNS, target_column) if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    cleaned = df.copy()
    for col in FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned[target_column] = cleaned[target_column].astype(str).str.strip().str.lower()
    cleaned = cleaned.dropna(subset=list(FEATURE_COLUMNS) + [target_column])
    cleaned = cleaned[cleaned[target_column] != ""]

    if cleaned.empty:
        raise ValueError("No valid rows remain after preprocessing crop dataset.")

    X = cleaned[list(FEATURE_COLUMNS)].astype(float)
    y = cleaned[target_column]
    return X, y


class TabularCropRecommender:
    """Scikit-learn crop recommendation pipeline with MLflow experiment & inference tracking."""

    def __init__(self, model_version: str = "rf-crop-recommender-v1"):
        self.model_version = model_version
        self.pipeline: Optional[Pipeline] = None
        self.classes_: List[str] = []
        self.last_metrics: Dict[str, float] = {}
        self.last_run_id: Optional[str] = None

    def train(
        self,
        df: Optional[pd.DataFrame] = None,
        n_estimators: int = 80,
        max_depth: Optional[int] = 10,
        test_size: float = 0.2,
        random_state: int = 42,
        log_to_mlflow: bool = True,
        mlruns_dir: Optional[Path] = None,
        tracking_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Train the RandomForest crop recommender and log metrics/artifacts to MLflow."""
        raw_df = df if df is not None else generate_crop_recommendation_dataset(random_state=random_state)
        X, y = preprocess_crop_dataframe(raw_df)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        metrics = {
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "f1_macro": round(float(f1_score(y_test, preds, average="macro")), 4),
            "f1_weighted": round(float(f1_score(y_test, preds, average="weighted")), 4),
        }

        self.pipeline = pipeline
        self.classes_ = list(pipeline.classes_)
        self.last_metrics = metrics

        dataset_info = {
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "n_classes": int(y.nunique()),
            "feature_names": list(FEATURE_COLUMNS),
            "classes": self.classes_,
            "train_samples": int(X_train.shape[0]),
            "test_samples": int(X_test.shape[0]),
        }
        hyperparams = {
            "model_version": self.model_version,
            "algorithm": "RandomForestClassifier",
            "scaler": "StandardScaler",
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": test_size,
            "random_state": random_state,
        }

        run_id: Optional[str] = None
        if log_to_mlflow:
            run_id = log_tabular_experiment(
                model=pipeline,
                params=hyperparams,
                metrics=metrics,
                dataset_info=dataset_info,
                mlruns_dir=mlruns_dir,
                tracking_uri=tracking_uri,
            )
        self.last_run_id = run_id

        return {
            "model_version": self.model_version,
            "metrics": metrics,
            "dataset_info": dataset_info,
            "hyperparameters": hyperparams,
            "mlflow_run_id": run_id,
        }

    def predict(
        self,
        features: Mapping[str, Any],
        top_k: int = 3,
        log_inference: bool = True,
        log_to_mlflow: bool = False,
        log_path: Optional[Path] = None,
        mlruns_dir: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Validate input features, predict optimal crop + confidence, and log inference."""
        start_ts = time.perf_counter()
        validated = validate_crop_features(features)

        if self.pipeline is None:
            self.train(log_to_mlflow=False)

        assert self.pipeline is not None
        input_df = pd.DataFrame([validated], columns=list(FEATURE_COLUMNS))
        probs = self.pipeline.predict_proba(input_df)[0]
        classes = list(self.pipeline.classes_)

        ranked = sorted(
            zip(classes, probs),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        top_crop, top_prob = ranked[0]
        k = max(1, min(int(top_k), len(ranked)))

        output = {
            "recommended_crop": str(top_crop),
            "confidence": round(float(top_prob), 4),
            "top_k_recommendations": [
                {"crop": str(crop), "confidence": round(float(prob), 4)}
                for crop, prob in ranked[:k]
            ],
            "validated_features": validated,
            "model_version": self.model_version,
        }

        if log_inference:
            latency_ms = (time.perf_counter() - start_ts) * 1000.0
            log_inference_event(
                model_version=self.model_version,
                input_type="tabular",
                latency_ms=latency_ms,
                retry_count=0,
                status="success",
                metadata={"recommended_crop": output["recommended_crop"]},
                log_to_mlflow=log_to_mlflow,
                log_path=log_path,
                mlruns_dir=mlruns_dir,
            )

        return output
