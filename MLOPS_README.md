# MLOps Architecture & Operations Guide (`Self_Learning_Crop_Intelligence_System`)

This project implements a **Type C Hybrid MLOps Architecture** combining:
1. **Managed Multimodal Foundation API (Google GenAI SDK):** Live crop leaf vision diagnostics and agronomic chat with automatic multi-model failover (`src/config.py`, `src/modular_vision/pipeline.py`, `src/orchestrator/router.py`).
2. **Grounded Agronomic RAG Layer:** Knowledge retrieval across PlantVillage (Corn), FGVC8 (Apple), Cassava Leaf Disease, ICAR Research, and IIHR Advisory (`src/rag/kb_retriever.py`).
3. **Tabular Crop Recommendation Pipeline (scikit-learn + MLflow):** Input-validated `StandardScaler` + `RandomForestClassifier` predicting optimal crops from soil NPK, pH, and weather telemetry (`mlops/tabular_crop.py`).
4. **Fail-Safe Observability & API Resilience (`mlops/`):**
   - `mlops/tracker.py`: Local MLflow experiment/artifact tracking (`mlruns/`) + structured JSONL inference logging (`logs/inference_log.jsonl`) wrapped in `try...except` blocks for graceful degradation on read-only environments (e.g., Streamlit Cloud).
   - `mlops/resilience.py`: Thread-safe timeout enforcement and exponential backoff retry wrapper (max 3 retries) for external GenAI and weather telemetry APIs.

---

## Architecture Flow

```text
Streamlit UI (interface/app.py)
   │
   ├──► CropRouter (src/orchestrator/router.py)
   │       ├──► ModularVisionPipeline (image) ──► Google GenAI + timeout/fallback
   │       ├──► KnowledgeBaseRetriever (RAG)   ──► ICAR/IIHR/Benchmark Grounding
   │       └──► log_inference_event()          ──► logs/inference_log.jsonl + mlruns/
   │
   ├──► TabularCropRecommender (mlops/tabular_crop.py)
   │       ├──► validate_crop_features() & preprocess_crop_dataframe()
   │       └──► log_tabular_experiment()       ──► mlruns/ (params, metrics, model artifact)
   │
   └──► Resilience Wrapper (mlops/resilience.py)
           └──► retry_with_backoff() / execute_with_resilience() / fetch_weather_telemetry()
```

---

## Local Development Commands

### 1. Run the Streamlit App Locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"   # or configure .env / .streamlit/secrets.toml
streamlit run interface/app.py
```

### 2. Run the Tabular Crop Pipeline & MLflow Tracking
```bash
python3 -c "from mlops.tabular_crop import TabularCropRecommender; r = TabularCropRecommender(); print(r.train())"
```

### 3. Launch MLflow Tracking UI
```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns --port 5000
```
Then open `http://127.0.0.1:5000` in your browser to inspect:
- `crop_intelligence_mlops` (tabular crop hyperparameters, dataset metadata, accuracy/F1 metrics, and sklearn model artifacts)
- `crop_intelligence_inference` (Gemini multimodal/RAG and tabular inference latency, retry counts, and status metrics)

### 4. Run Automated Tests (`pytest`)
```bash
pytest -v
```

### 5. Build & Run with Docker
```bash
docker build -t crop-intelligence-mlops .
docker run --rm -p 8501:8501 -e GEMINI_API_KEY="$GEMINI_API_KEY" crop-intelligence-mlops
```
Then open `http://localhost:8501`.

---

## CI/CD Verification (`.github/workflows/ci.yml`)
Every `push` and `pull_request` automatically runs:
1. Python 3.10 setup and dependency installation from `requirements.txt` + `pytest`.
2. Secret-leak scan across tracked files (hardcoded Google/Gemini API key pattern check).
3. Offline `pytest -v` test suite (all external Gemini/weather calls mocked).

---

## Safety & Git Rollback Instructions

A safety tag `v1.0-pre-mlops` was created on `main` before introducing the MLOps pipeline on branch `feat/mlops-pipeline`.

- **Switch back to the exact pre-MLOps snapshot (detached HEAD / inspect):**
  ```bash
  git checkout v1.0-pre-mlops
  ```

- **Return to `main` cleanly without MLOps changes:**
  ```bash
  git checkout main
  ```

- **Hard-reset current branch back to `v1.0-pre-mlops` (discards MLOps commits on current branch):**
  ```bash
  git reset --hard v1.0-pre-mlops
  ```
