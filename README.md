<div align="center">

# 🌱 Self-Learning Crop Intelligence System

**A cloud-native, multimodal agricultural decision-support platform uniting Computer Vision, Retrieval-Augmented Generation (RAG), contextual reasoning, resilient API orchestration, and production-grade MLOps engineering.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-10B981?style=for-the-badge&logo=streamlit&logoColor=white)](https://preetamtraking123.streamlit.app)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](interface/app.py)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](mlops/tabular_crop.py)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](mlops/tracker.py)
[![Supabase](https://img.shields.io/badge/PostgreSQL%20%2F%20RLS-Opt--In%20Telemetry-3FCF8E?style=for-the-badge&logo=postgresql&logoColor=white)](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/supabase_schema.sql)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](Dockerfile)
[![CI](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

*Zero local model weight bottlenecks · Five grounded agronomic taxonomies · Fail-safe multi-tier fallback · Opt-in RLS-protected telemetry*

</div>

<p align="center">
  <img src="docs/assets/social_preview.png" alt="Self-Learning Crop Intelligence System overview banner" width="100%" />
</p>

<p align="center">
  <a href="https://preetamtraking123.streamlit.app"><strong>Launch Live Application</strong></a>
  &nbsp;·&nbsp;
  <a href="#application-screenshots">View Screenshots</a>
  &nbsp;·&nbsp;
  <a href="#system-architecture">Architecture</a>
  &nbsp;·&nbsp;
  <a href="#installation-and-environment-setup">Quick Start</a>
</p>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Application Screenshots](#application-screenshots)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [End-to-End Workflow](#end-to-end-workflow)
- [Multimodal Intelligence Pipeline](#multimodal-intelligence-pipeline)
- [Agricultural Knowledge Retrieval and RAG](#agricultural-knowledge-retrieval-and-rag)
- [Intelligent Orchestration and Contextual Reasoning](#intelligent-orchestration-and-contextual-reasoning)
- [Multilingual Farmer Assistance](#multilingual-farmer-assistance)
- [Machine Learning and Crop Recommendation](#machine-learning-and-crop-recommendation)
- [MLOps Architecture](#mlops-architecture)
- [Experiment Tracking and Inference Monitoring](#experiment-tracking-and-inference-monitoring)
- [API Resilience and Fallback Mechanisms](#api-resilience-and-fallback-mechanisms)
- [Technology Stack and Development Tools](#technology-stack-and-development-tools)
- [Repository Directory Structure](#repository-directory-structure)
- [Installation and Environment Setup](#installation-and-environment-setup)
- [Application Execution Instructions](#application-execution-instructions)
- [Testing and Validation](#testing-and-validation)
- [Deployment](#deployment)
- [Security and Configuration Management](#security-and-configuration-management)
- [Real-World Applications](#real-world-applications)
- [Future Development Roadmap](#future-development-roadmap)
- [Contributors and Acknowledgments](#contributors-and-acknowledgments)
- [License](#license)

---

## Project Overview

The **Self-Learning Crop Intelligence System** is an end-to-end, multimodal agricultural decision-support platform engineered for practical field advisory and observable AI operations. Rather than bundling brittle, heavyweight local neural-network checkpoints (`.pt` / `.pth`) that constrain deployment on modest hardware, the platform adopts a **zero-checkpoint, cloud-native hybrid architecture**:

- **Multimodal Diagnostic Intelligence:** Processes crop foliage, fruit, and stem imagery alongside free-form agronomic queries using managed **Vision-Language Models (VLMs)** and **Large Language Models (LLMs)** accessed behind a fault-tolerant, multi-tier fallback router.
- **Grounded Agricultural Knowledge Retrieval (RAG):** Anchors model reasoning against structured disease taxonomies, pathogen etiology, chemical and organic interventions, and soil health benchmarks across five agricultural reference sources (PlantVillage Corn, FGVC8 Apple, Cassava Leaf Disease, ICAR Research, and IIHR Advisory).
- **Context-Aware Reasoning:** Incorporates multi-turn conversation history, active soil telemetry (`N`, `P`, `K` in kg/ha and soil `pH`), and optional target-crop hints into every diagnostic and advisory turn.
- **Hybrid MLOps Engineering:** Pairs a standalone supervised **Machine Learning Pipeline** for tabular crop recommendation with **MLflow experiment tracking**, structured local JSONL audit logs, opt-in **Row Level Security (RLS)**-protected PostgreSQL telemetry, and an access-controlled **Inference Monitoring Dashboard**.

> **Note on Project Naming & Current Scope:** Although the repository is named *Self-Learning Crop Intelligence System*, the **current implemented release** does **not** perform autonomous online self-learning, continuous weight updates, or automated model retraining. Training of the tabular crop recommender is invoked on demand, and operational feedback loops, drift detection, and scheduled retraining are explicitly tracked under the [Future Development Roadmap](#future-development-roadmap).

### Branch & Feature Status

| Branch | Status | Scope Included | Tests |
| :--- | :--- | :--- | :---: |
| **`main`** | Default / Stable | Zero-checkpoint multimodal vision pipeline, 5-point diagnostic formatter, 5-taxonomy lexical RAG & soil NPK/pH rules, 4-tier fallback router, responsive Streamlit UI with parallax hero stage, standalone `TabularCropRecommender`, `mlops/resilience.py`, local MLflow & JSONL tracking, Docker, Dev Container, and CI | `26` |
| [`feature/live-mlops-monitoring`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/tree/feature/live-mlops-monitoring) | Feature Branch *(not merged into `main`)* | Everything in `main`, plus opt-in Supabase PostgreSQL live telemetry (`mlops/supabase_telemetry.py`, `mlops/supabase_schema.sql`), password-gated Admin Monitoring Dashboard (`interface/pages/1_MLOps_Monitoring.py`), read-only MLflow snapshot (`mlops/mlflow_training_history.json`), `.streamlit/secrets.toml.example`, per-attempt fallback telemetry (`models_tried`, `attempt_details`), header navigation button, and dark/light NPK contrast updates | `42` (`+16`) |
| **Roadmap** | Planned *(not yet built)* | UI wiring for tabular ML & weather telemetry, dense vector RAG, full UI localization & voice/ASR, real-world field datasets, closed-loop feedback/drift detection/auto-retraining, distributed caching/alerting | — |

---

## Application Screenshots

> Captured directly from the running `Self-Learning Crop Intelligence System` application (`feature/live-mlops-monitoring` UI) with **zero live credentials, zero simulated telemetry rows, and no personal data**. Live cloud access is available at [preetamtraking123.streamlit.app](https://preetamtraking123.streamlit.app) *(free-tier hosting may briefly enter sleep mode after inactivity)*.

### Farmer Advisory Interface & 5-Point Crop Diagnosis

| Home Interface (Header, NPK Badges & Animated Hero) | Conversational 5-Point Diagnosis (Grounded KB Fallback) |
| :---: | :---: |
| ![Home interface showing Crop Intelligence System header, NPK badges, MLOps Monitoring button, animated farm hero, and bottom chat bar](docs/screenshots/home_interface.png) | ![Conversational crop diagnosis showing strict 5-point format, PlantVillage Corn source attribution, and expandable fallback details](docs/screenshots/crop_analysis_chat.png) |

### Soil Telemetry Controls & Admin MLOps Monitoring *(`feature/live-mlops-monitoring`)*

| Soil NPK / pH Configuration Popover | Fail-Closed Admin Monitoring Login Gate |
| :---: | :---: |
| ![Soil and NPK configuration popover displaying Nitrogen, Phosphorus, Potassium inputs, pH slider, and status badges](docs/screenshots/soil_npk_popover.png) | ![Restricted MLOps Live Monitoring Dashboard authentication screen](docs/screenshots/mlops_monitoring_auth.png) |

<p align="center">
  <img src="docs/screenshots/mlops_monitoring_dashboard.png" alt="Live MLOps Monitoring Dashboard displaying sidebar filters, honest unconfigured telemetry state, and verified read-only MLflow training history snapshot" width="100%" />
  <br />
  <sub><em>Unlocked MLOps Monitoring Dashboard showing telemetry filters, honest unconfigured remote-database state (zero fabricated rows), and the verified read-only local MLflow training snapshot (2 runs, 0.9667 synthetic hold-out Accuracy/F1).</em></sub>
</p>

---

## Problem Statement

Growers, extension workers, and rural agronomists face persistent operational barriers when diagnosing crop stress and translating soil measurements into timely field action:

1. **Fragmented Diagnostic Context:** Standalone image classifiers predict a single label without explaining pathogen causes, integrating soil NPK/pH conditions, or differentiating chemical versus organic treatment pathways.
2. **Unreliable or Unstructured AI Responses:** Generic conversational tools can hallucinate dosages, ignore prior conversation context (such as crop growth stage), or return inconsistent formatting under high-stakes field queries.
3. **Heavy Deployment Footprints:** Shipping multi-hundred-megabyte local deep-learning checkpoints inflates container sizes, slows cold starts, and complicates hosting on resource-constrained cloud tiers.
4. **API Fragility & Single-Point Failures:** Production cloud inference faces transient HTTP `429` rate limits, `503` service overloads, timeouts, and network outages that break farmer-facing tools lacking ordered fallback and offline grounding.
5. **Lack of MLOps Observability & Data Privacy:** Many agricultural AI prototypes offer zero latency tracking, no retry/fallback visibility, no experiment reproducibility, and no strict sanitization preventing farmer prompts, images, or credentials from leaking into logs.

---

## Project Objectives

| Objective | Architectural Approach | Status |
| :--- | :--- | :--- |
| Deliver actionable multimodal crop diagnostics | In-memory image normalization piped to managed VLMs with strict 5-point output enforcement | Implemented |
| Ground AI advice in authoritative agronomy | Structured **Agricultural Knowledge Retrieval** across 5 taxonomies (18 curated entries) plus soil NPK/pH rules | Implemented |
| Preserve conversational continuity across field turns | Multi-turn context window (up to 6 turns) carrying active crop, stage, symptoms, and prior recommendations | Implemented |
| Eliminate local checkpoint bottlenecks | Zero `.pt`/`.pth` files and zero heavyweight deep-learning runtime dependencies in `src/` or `interface/` | Implemented |
| Guarantee graceful degradation under API faults | 4-tier ordered model fallback chain, thread-safe timeouts, exponential backoff, and offline KB fallback | Implemented |
| Provide auditable MLOps & privacy-safe telemetry | Local MLflow experiment tracking & JSONL audit logs (`main`); opt-in RLS-protected PostgreSQL telemetry & admin dashboard (`feature/live-mlops-monitoring`) | Implemented *(split across branches)* |
| Complement vision with tabular ML recommendation | Input-validated `StandardScaler` + `RandomForestClassifier` pipeline with MLflow artifact logging | Implemented (standalone module) |
| Close the loop with continuous field learning | Expert feedback curation, drift monitoring, and automated retraining pipelines | Planned (Roadmap) |

---

## Key Features

### Implemented Capabilities

- **Zero-Checkpoint Multimodal Vision Pipeline:** Normalizes uploaded `PNG`, `JPG`, `JPEG`, and `WEBP` plant photos entirely in memory (EXIF auto-orientation, RGB conversion, `1024×1024` max Lanczos resize, optimized JPEG quality `85`).
- **Strict 5-Point Diagnostic Contract:** Enforces consistent, ordered diagnostic structure for every image and symptom query:
  1. **Diagnosis**
  2. **Reason**
  3. **Chemical Solution**
  4. **Organic Solution**
  5. **What to do next**
- **5-Taxonomy Agricultural Knowledge Base:** Structured retrieval spanning **PlantVillage (Corn)**, **FGVC8 (Apple)**, **Cassava Leaf Disease**, **ICAR Research**, and **IIHR Advisory** (`18` curated entries total).
- **Dynamic Soil Health Telemetry Controls:** Interactive top-right `⋮` popover for live Nitrogen (`N`), Phosphorus (`P`), Potassium (`K`), soil `pH`, and optional target-crop hints with real-time ICAR-aligned status badges (`Low` / `Optimal` / `High`, `Acidic` / `Neutral / Optimal` / `Alkaline`).
- **Intelligent Request Orchestration:** Routes each input dynamically across `greeting`, `multimodal_diagnosis`, `text_diagnosis`, `agronomic_chat`, and `conversational_chat` paths—avoiding unnecessary API calls on casual greetings and preventing irrelevant disease templates on non-symptom messages.
- **Fault-Tolerant 4-Tier Fallback Architecture:** Automatically fails over across four ordered managed model tiers on retryable errors (`404`, `429`, `5xx`, timeouts, connection failures) with `0.5s` backoff before degrading cleanly to the grounded local knowledge base.
- **Responsive, High-Contrast Web Interface:** Mobile-, tablet-, and desktop-responsive UI featuring high-contrast message cards, fixed bottom chat bar with embedded attachment and drag-and-drop upload, light/dark media-query support for interactive controls, repeatable quick-example chips, and an encapsulated multi-layer parallax hero stage respecting `prefers-reduced-motion`.
- **Hybrid MLOps & Observability Suite:**
  - Standalone scikit-learn tabular crop recommender (`10` crops, `7` soil/weather features) tracked in **MLflow**.
  - Thread-safe retry/backoff and timeout wrapper (`mlops/resilience.py`) with a fault-tolerant weather telemetry helper.
  - Structured local JSONL inference audit log (`logs/inference_log.jsonl`) and local MLflow run persistence (`mlruns/`).
  - Opt-in live operational telemetry stored in **Supabase PostgreSQL** with strict column allowlisting, secret/PII redaction, idempotent ingestion, and Row Level Security *(branch: `feature/live-mlops-monitoring`)*.
  - Password-gated **Admin MLOps Monitoring Dashboard** ([`interface/pages/1_MLOps_Monitoring.py`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/interface/pages/1_MLOps_Monitoring.py)) featuring 8 KPIs, 5 interactive Altair charts, write-health diagnostics, and a verified read-only historical MLflow snapshot viewer when `mlruns/` is absent *(branch: `feature/live-mlops-monitoring`)*.
- **Offline CI Verification & Containerization:** GitHub Actions CI pipeline with automated API-key leak scanning and offline unit/integration test suites (`26` tests on `main`, `42` tests on `feature/live-mlops-monitoring`), plus `Dockerfile` (with healthcheck) and `.devcontainer` support.

### Planned / Not Yet Integrated Into the Main UI

- Dedicated Streamlit UI form invoking `TabularCropRecommender` and live weather telemetry directly inside `interface/app.py`.
- Full localized UI, language selector, regional-language RAG keyword index, and voice/ASR pipelines.
- Vector-embedding semantic retrieval over expanded agronomy corpora.
- Human-in-the-loop feedback collection, data-drift detection, and automated retraining pipelines.

---

## System Architecture

The platform follows a **layered, cloud-native hybrid architecture** separating the farmer-facing presentation layer, intelligent routing and knowledge retrieval core, managed multimodal inference boundary, resilience utilities, and dual-track MLOps observability plane.

```mermaid
flowchart TB
    subgraph UI["Presentation Layer (Streamlit)"]
        A["Farmer Advisory UI - interface/app.py"]
        M["Parallax Motion Layer - interface/motion_layer.py"]
        D["Admin Monitoring Dashboard - pages/1_MLOps_Monitoring.py"]
    end

    subgraph CORE["Intelligent Orchestration and RAG Core (src/)"]
        R["CropRouter - src/orchestrator/router.py"]
        V["ModularVisionPipeline - src/modular_vision/pipeline.py"]
        F["FivePointResponseFormatter and Validator"]
        K["KnowledgeBaseRetriever - src/rag/kb_retriever.py"]
        C["Central Config and Fallback Chain - src/config.py"]
    end

    subgraph AI["Managed AI Inference Boundary"]
        L["Ordered 4-Tier Cloud VLM / LLM Service"]
    end

    subgraph MLOPS["MLOps and Resilience Layer (mlops/)"]
        RES["Timeout and Backoff Wrapper - mlops/resilience.py"]
        W["Weather Telemetry Client - Open-Meteo (standalone)"]
        TAB["TabularCropRecommender - mlops/tabular_crop.py (standalone)"]
        TRK["Fail-Safe Tracker - mlops/tracker.py"]
        SUP["Sanitized Telemetry Client - mlops/supabase_telemetry.py"]
    end

    subgraph STORE["Persistence and Observability Stores"]
        J["Local JSONL Audit Log - logs/inference_log.jsonl"]
        ML["Local MLflow Store - mlruns/"]
        SN["Read-Only MLflow Snapshot - mlflow_training_history.json"]
        PG["PostgreSQL with RLS - inference_telemetry (Opt-in)"]
    end

    M -.-> A
    A --> R
    A -.->|"Switch Page"| D
    R --> K
    R --> V
    R --> C
    V --> C
    V --> F
    R --> F
    C -->|"run_with_timeout"| RES
    C --> L
    R --> TRK
    V --> TRK
    TRK --> J
    TRK --> ML
    TRK -->|"ENABLE_LIVE_MONITORING=true"| SUP
    SUP --> PG
    D -->|"RLS service_role Read"| PG
    D -.->|"Live or Snapshot"| ML
    D -.-> SN
    TAB --> TRK
    W --> RES
```

**Architectural Design Principles:**
- **Graceful Degradation by Default:** Neither missing cloud credentials, transient `429`/`5xx` API faults, read-only filesystems, nor Supabase outages crash user-facing interactions.
- **Strict Separation of Concerns:** Training experiments (`crop_intelligence_mlops`) remain cleanly decoupled from live inference observability (`crop_intelligence_inference` and `inference_telemetry`).
- **Zero-PII Telemetry Boundary:** Operational monitoring receives only allowlisted metadata—never raw leaf images, image hashes, farmer prompts, or conversation transcripts.

---

## End-to-End Workflow

The sequence below traces a single diagnostic or advisory turn from user submission through context enrichment, resilient model routing, output validation, and fail-safe telemetry recording.

```mermaid
sequenceDiagram
    actor User as Farmer / Reviewer
    participant UI as Streamlit UI (app.py)
    participant Router as CropRouter
    participant KB as KnowledgeBaseRetriever
    participant Vision as ModularVisionPipeline
    participant Chain as 4-Tier Fallback Chain
    participant FMT as 5-Point Formatter
    participant Log as Tracker / Telemetry

    User->>UI: Submit text query, optional leaf image, active NPK/pH
    UI->>Router: route(query, image, soil_params, crop_hint, history[-12:])
    Router->>Router: Assign UUID request_id & normalize last 6 turns
    Router->>KB: get_soil_advisory(N, P, K, pH)

    alt Casual greeting or app-help query (no image)
        Router->>Log: log_inference_event(input_type="chat", api_attempt_count=0)
        Router-->>UI: Structured onboarding guidance
    else Image attached (multimodal_diagnosis)
        Router->>KB: retrieve(query / crop_hint / recent context, top_k=3)
        KB-->>Router: Top-3 grounded agronomic entries
        Router->>Vision: analyze(image, prompt, kb_context, soil, history)
        Vision->>Vision: EXIF orient, RGB convert, resize <=1024px, JPEG Q85
        Vision->>Chain: Invoke primary -> fallback tiers (timeout=30s, backoff=0.5s)
        alt Live inference succeeds
            Chain-->>Vision: Raw response + winning tier + attempt telemetry
            Vision->>FMT: Strip emojis & enforce strict 5-point format
        else All tiers unavailable or image invalid
            Vision->>FMT: Populate grounded KB fallback in 5-point format
        end
        Vision->>Log: log_inference_event(input_type="image", attempt_details)
        Vision-->>Router: Structured payload
    else Text diagnosis or agronomic / conversational query
        Router->>KB: retrieve(...) when agronomic or diagnostic
        Router->>Chain: Invoke multi-turn prompt (timeout=30s, backoff=0.5s)
        alt Live inference succeeds
            Chain-->>Router: Response + winning tier + attempt telemetry
            Router->>FMT: Enforce 5-point format if diagnostic query
        else Offline or all tiers exhausted
            Router->>Router: _offline_text_fallback() from KB & soil profile
        end
        Router->>Log: log_inference_event(input_type="RAG" | "chat", attempt_details)
    end

    Router-->>UI: Response, sources, mode, metadata
    UI-->>User: High-contrast advisory card & optional fallback details
```

---

## Multimodal Intelligence Pipeline

Implemented in [`src/modular_vision/pipeline.py`](src/modular_vision/pipeline.py), the **Computer Vision** and **Vision-Language Model** pipeline processes uploaded plant imagery without local model checkpoints or disk persistence.

```mermaid
flowchart LR
    A["Raw Upload (PNG / JPG / JPEG / WEBP)"] --> B["Pillow Decode and EXIF Transpose"]
    B --> C["RGB Color Normalization"]
    C --> D["Lanczos Resize (Max 1024 x 1024)"]
    D --> E["Optimized JPEG (Quality = 85)"]
    E --> F["In-Memory Payload and Metadata"]
    F --> G["Prompt Assembly (Image + NPK/pH + RAG + History)"]
    G --> H["Managed VLM 4-Tier Chain (temp = 0.2)"]
    H --> I["Emoji Stripper and 5-Point Enforcer"]
    I --> J["Order Validator (validate_five_point_format)"]
```

| Stage | Component | Implementation Details |
| :--- | :--- | :--- |
| Decoding & Orientation | `MultimodalImageEncoder.encode` | Accepts `PIL.Image`, `bytes`, `BytesIO`, file paths, or stream objects; applies `ImageOps.exif_transpose` |
| Color & Geometry | `MultimodalImageEncoder.encode` | Converts non-RGB modes (e.g., RGBA) to RGB; downscales proportionally only when `max(w, h) > 1024` |
| Compression & Digest | `EncodedImage` | Re-encodes as optimized JPEG (`quality=85`); computes SHA-256 (truncated to 12 hex chars locally, excluded from remote telemetry) |
| Corrupt-Input Guard | `ModularVisionPipeline.analyze` | Catches decode errors safely, logs `status="error"` with `api_attempt_count=0`, and returns a valid 5-point guidance message |
| Output Contract | `FivePointResponseFormatter` | Parses structured JSON or free-form Markdown headings using alias matching, fills missing sections from KB fallback, and verifies strict numbered order `1`–`5` |

### Enforced 5-Point Diagnostic Format

Every visual diagnosis and text-based symptom diagnosis is validated against this exact canonical schema:

1. **Diagnosis:** Crop identification, matched taxonomy (when applicable), and observed condition (or clear non-plant rejection prompt).
2. **Reason:** Underlying pathogen, pest vector, nutrient imbalance, or environmental stress driver.
3. **Chemical Solution:** Targeted synthetic management guidance with safe formulation/dosage cues.
4. **Organic Solution:** Biological control agents, botanical sprays, and cultural sanitation practices.
5. **What to do next:** Field scouting cadence, isolation/sanitation steps, and preventive follow-up.

---

## Agricultural Knowledge Retrieval and RAG

Implemented in [`src/rag/kb_retriever.py`](src/rag/kb_retriever.py), the **Retrieval-Augmented Generation (RAG)** grounding layer structures agronomic domain knowledge across **5 reference taxonomies** and **18 curated `KnowledgeEntry` records**.

| Taxonomy / Dataset | Entries | Representative Conditions & Scope | Grounding Source Attribution |
| :--- | :---: | :--- | :--- |
| **PlantVillage (Corn)** | 4 | Cercospora Gray Leaf Spot, Common Rust, Northern Corn Leaf Blight, Healthy Corn Foliage | PlantVillage Corn Taxonomy & ICAR-IIMR Guidelines |
| **FGVC8 (Apple)** | 4 | Apple Scab, Black Rot / Frogeye Leaf Spot, Cedar Apple Rust, Powdery Mildew / Complex Stress | FGVC8 Pathology Taxonomy & ICAR-CITH |
| **Cassava Leaf Disease** | 4 | Cassava Mosaic Disease (CMD), Cassava Bacterial Blight (CBB), Brown Streak (CBSD), Green Mottle / Mite (CGM) | Cassava Leaf Disease Taxonomy & ICAR-CTCRI |
| **ICAR Research** | 3 | Rice Blast & Bacterial Leaf Blight, Fall Armyworm (*Spodoptera frugiperda*), Soil NPK/pH Fertility | ICAR-NRRI / IIRR / NBAIR / Soil Health Card |
| **IIHR Advisory** | 3 | Tomato Early/Late Blight & Leaf Curl, Chilli Thrips/Mites/Anthracnose, Mango Anthracnose & Banana Sigatoka | ICAR-IIHR Bengaluru Horticultural Advisory |

### Retrieval Mechanism (Implemented)

> **Accuracy Note:** Retrieval currently uses deterministic **lexical keyword and token-overlap scoring** over in-memory structured Python records—not dense vector embeddings or an external vector database. This keeps latency near zero and guarantees deterministic offline grounding.

- Exact multi-word keyword match: `+3.0` points
- Single-word keyword match: `+2.0` points
- Searchable token match (`len >= 3` across dataset, crop, condition, symptoms, and cause): `+1.0` point
- Explicit `crop_hint` match inside entry crop label: `+4.0` points
- Optional balanced fallback (`allow_default_fallback=True`) for generic diagnosis queries returns core ICAR Soil NPK, IIHR Tomato, and PlantVillage Corn entries.

### Soil Health Benchmark Classification (`get_soil_advisory`)

| Parameter | Low / Acidic | Optimal / Neutral | High / Alkaline | Corrective Advisory Trigger |
| :--- | :---: | :---: | :---: | :--- |
| **Nitrogen (N)** | `< 50` kg/ha | `50 – 140` kg/ha | `> 140` kg/ha | Split urea / biofertilizer (Low); avoid excess urea (High) |
| **Phosphorus (P)** | `< 25` kg/ha | `25 – 60` kg/ha | `> 60` kg/ha | Basal DAP/SSP with Phosphate Solubilizing Bacteria (Low) |
| **Potassium (K)** | `< 30` kg/ha | `30 – 80` kg/ha | `> 80` kg/ha | MOP or potash-rich organic amendment (Low) |
| **Soil pH** | `< 5.5` (Acidic) | `5.5 – 7.5` | `> 7.5` (Alkaline) | Agricultural lime (Acidic); gypsum & compost (Alkaline) |

---

## Intelligent Orchestration and Contextual Reasoning

Implemented in [`src/orchestrator/router.py`](src/orchestrator/router.py) and [`src/config.py`](src/config.py), `CropRouter` provides deterministic intent classification, **Context-Aware Response Generation**, and multi-turn conversation management prior to calling any external language service.

| Routing Mode | Trigger Condition | KB Retrieval | 5-Point Enforcement | External AI Call | Telemetry `input_type` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `multimodal_diagnosis` | Image payload attached | Yes (`top_k=3`, default fallback enabled) | Always | Yes (when key present) | `image` |
| `greeting` | Greeting / app-usage query without symptom keywords | No | No | Never (`0` calls) | `chat` |
| `text_diagnosis` | Text matches `DIAGNOSIS_KEYWORDS_RE` | Yes (`top_k=3`, default fallback enabled) | Always | Yes (when key present) | `RAG` |
| `agronomic_chat` | Text (or recent user history) matches `AGRONOMIC_KEYWORDS_RE` | Yes (`top_k=3`, no default fallback) | No | Yes (when key present) | `RAG` |
| `conversational_chat` | General non-symptom, non-agronomic message | No | No | Yes (when key present) | `chat` |

**Context Window & Prompt Hygiene:**
- Retains up to **6 recent conversation turns** (`12` messages), truncating each message at `1,500` characters (`normalize_conversation_history`).
- Concatenates the trailing `600` characters of recent user turns into follow-up retrieval queries so phrases like *"what nutrition do I apply now?"* retain active crop and growth-stage context.
- System instructions explicitly prohibit repetitive greeting filler and raw Unicode emojis; `strip_emojis()` strips stray glyph symbols before rendering.
- Uses `temperature=0.2` for vision diagnosis and `temperature=0.25` for text/agronomic advisory to favor factual consistency.

---

## Multilingual Farmer Assistance

This section clearly separates what is **implemented today** from what is **planned for future expansion**:

| Capability | Current Status | Details |
| :--- | :--- | :--- |
| Multilingual greeting recognition | Implemented | `GREETING_PHRASE_RE` in [`src/orchestrator/router.py`](src/orchestrator/router.py) recognizes regional and international greetings (`namaste`, `namaskara`, `vanakkam`, `hola`, plus English variants) without invoking external API calls |
| Free-form multilingual text conversation | Indirectly supported via LLM/VLM layer | Underlying managed language models can interpret and respond in major regional languages when prompted, though no explicit language-locking prompt or translation wrapper is enforced |
| Language selector UI & localized interface | Planned | Streamlit UI labels, quick-example chips, and error states are currently English-only |
| Multilingual RAG keyword index | Planned | `src/rag/kb_retriever.py` currently indexes English tokens and keywords only |
| Speech-to-text / voice advisory | Planned | Not currently implemented |

---

## Machine Learning and Crop Recommendation

Implemented in [`mlops/tabular_crop.py`](mlops/tabular_crop.py), the repository includes a standalone **Machine Learning Pipeline** that complements visual pathology diagnostics with tabular crop suitability prediction.

> **Integration & Data Transparency:** `TabularCropRecommender` is fully implemented, unit-tested, and tracked in MLflow, **but is not currently wired into an interactive form inside `interface/app.py`**. Its default training dataset is **deterministically generated** from 10 agronomic reference mean/std profiles (`30` samples per crop = `300` rows), not collected from external field-trial CSVs.

### Pipeline Specification

| Attribute | Configuration |
| :--- | :--- |
| Preprocessing | `StandardScaler` inside a `scikit-learn` `Pipeline` |
| Estimator | `RandomForestClassifier` (`n_estimators=80`, `max_depth=10`, `random_state=42`) |
| Split Strategy | Stratified 80 / 20 train-test split (`240` train / `60` test rows) |
| Input Features (`7`) | `N` (`0–300`), `P` (`0–300`), `K` (`0–300`), `temperature` (`-10–60°C`), `humidity` (`0–100%`), `ph` (`0–14`), `rainfall` (`0–1000 mm`) |
| Supported Classes (`10`) | `rice`, `maize`, `apple`, `cassava`, `tomato`, `chilli`, `mango`, `banana`, `chickpea`, `cotton` |
| Input Validation | `validate_crop_features()` rejects missing fields, booleans, non-numeric values, `NaN`/`Inf`, and out-of-range inputs; normalizes lowercase `n`/`p`/`k` keys |
| Output Schema | `recommended_crop`, `confidence`, `top_k_recommendations` (default `top_k=3`), `validated_features`, `model_version` |

### Verified Local MLflow Training Snapshot *(`feature/live-mlops-monitoring`)*

Values below are read verbatim from the committed read-only snapshot [`mlops/mlflow_training_history.json`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/mlflow_training_history.json) (exported `2026-12-27T07:35:21Z`, experiment `crop_intelligence_mlops`, latest Run ID `54c12266751449bc911ca8ec50a4de69`):

| Metric | Value (60-Sample Synthetic Hold-Out) | Logged Artifacts |
| :--- | :---: | :--- |
| Accuracy | `0.9667` | `crop_recommender_model`, `dataset_metadata.json` |
| Macro F1 | `0.9667` | `crop_recommender_model`, `dataset_metadata.json` |
| Weighted F1 | `0.9667` | `crop_recommender_model`, `dataset_metadata.json` |

*Disclaimer: These metrics reflect classification performance on the synthetic agronomic-profile dataset and must **not** be interpreted as real-world farm accuracy or agronomic yield outcomes.*

---

## MLOps Architecture

The repository implements a **Type C Hybrid MLOps Architecture** bridging managed cloud foundation APIs, local reproducible ML experiment tracking, and opt-in persistent cloud telemetry. For additional operations and git rollback instructions, see the preserved companion guide [`MLOPS_README.md`](MLOPS_README.md).

```mermaid
flowchart TB
    subgraph TRACK_A["Track A: Tabular ML Experiment Pipeline"]
        T1["generate_crop_recommendation_dataset() or Custom DataFrame"]
        T2["preprocess_crop_dataframe() and validate_crop_features()"]
        T3["StandardScaler + RandomForestClassifier"]
        T4["log_tabular_experiment() (params, metrics, metadata, model)"]
        T1 --> T2 --> T3 --> T4
    end

    subgraph TRACK_B["Track B: Live Inference Observability Pipeline"]
        I1["CropRouter / ModularVisionPipeline / TabularCropRecommender"]
        I2["log_inference_event() (fail-safe try/except boundary)"]
        S1["Local JSONL Audit Log (logs/inference_log.jsonl)"]
        S2["Local MLflow Experiment (crop_intelligence_inference)"]
        S3["Opt-In Supabase Client (ENABLE_LIVE_MONITORING=true)"]
        I1 --> I2
        I2 --> S1
        I2 --> S2
        I2 --> S3
    end

    subgraph STORES["Storage and Visualization"]
        MLR["mlruns/ (gitignored) + Read-Only Snapshot JSON"]
        DB["Supabase PostgreSQL public.inference_telemetry (RLS)"]
        UI1["MLflow Tracking UI (localhost:5000)"]
        UI2["Admin Monitoring Dashboard (pages/1_MLOps_Monitoring.py)"]
    end

    T4 --> MLR
    S2 --> MLR
    MLR --> UI1
    S3 -->|"PostgREST HTTPS (idempotent UUID PK)"| DB
    DB --> UI2
    MLR -.->|"Fallback snapshot on cloud hosts"| UI2
```

---

## Experiment Tracking and Inference Monitoring

### Tracking Experiments & Storage Separation

| Store / Experiment | Purpose | Environment | Persistence |
| :--- | :--- | :--- | :--- |
| `crop_intelligence_mlops` (MLflow) | Tabular recommender hyperparameters, dataset metadata, accuracy/F1 metrics, and serialized `scikit-learn` artifacts | Local (`mlruns/`, `main`) | Gitignored; latest 2 runs exported in [`mlops/mlflow_training_history.json`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/mlflow_training_history.json) *(`feature/live-mlops-monitoring`)* |
| `crop_intelligence_inference` (MLflow) | Per-request latency, retry/attempt/fallback counts, RAG matches, response length, image byte size, status, and `inference_event.json` | Local (`mlruns/`, `main`) | Gitignored; `80` historical runs noted in snapshot metadata |
| `logs/inference_log.jsonl` | Lightweight append-only structured audit log including MLflow `run_id` when available | Local (`main`) | Gitignored; gracefully skipped on read-only filesystems |
| `public.inference_telemetry` (Supabase) | Persistent, sanitized live inference telemetry across cloud restarts | Opt-in cloud *(`feature/live-mlops-monitoring`)* | PostgreSQL with RLS; defined in [`mlops/supabase_schema.sql`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/supabase_schema.sql) |

### Admin Live Monitoring Dashboard *(`feature/live-mlops-monitoring`)*

Implemented at [`interface/pages/1_MLOps_Monitoring.py`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/interface/pages/1_MLOps_Monitoring.py) (not yet merged into `main`) and accessible from the branch's header **MLOps Monitoring** button behind a **fail-closed password gate**:

- **KPI Summary Strip:** Total Requests, Actual External API Calls, Successful Requests, Failed Requests (with fallback delta), Success Rate, Average Latency, P95 Latency (linear interpolation), and Retries / Fallbacks.
- **Secondary Telemetry Counters:** Total Token Usage (when reported by the inference service) and Total RAG Retrievals.
- **5 Interactive Altair Visualizations:**
  1. API Requests Over Time (logical requests vs. actual external API attempts)
  2. Response Latency Over Time (scatter colored by `success` / `fallback` / `error`)
  3. Success vs. Failure Breakdown (donut chart)
  4. Model Usage Distribution (horizontal bar chart)
  5. Retry and Fallback Trends (grouped bar chart)
- **Sidebar Filters:** UTC Date Range, Input Type (`All`, `image`, `RAG`, `chat`, `tabular`), Model Filter multiselect, and toggle to exclude local zero-API-call greetings.
- **Sanitized Event Table:** Displays up to 200 recent events with JSON-formatted `models_tried` and `attempt_details` arrays.
- **Health Diagnostics Expander:** Tracks feature-flag state, credential presence, target host/table, environment tag, in-process write success/failure counters, and the latest sanitized write error.
- **MLflow Status Panel:** Reads live local `mlruns/` when available and transparently falls back to the verified read-only snapshot JSON on ephemeral cloud hosts.

---

## API Resilience and Fallback Mechanisms

Fault tolerance is built into both the **managed inference router** ([`src/config.py`](src/config.py)) and the **general resilience wrapper** ([`mlops/resilience.py`](mlops/resilience.py)).

```mermaid
flowchart LR
    REQ["Outgoing Request"] --> T1["Primary Inference Tier (timeout = 30.0s)"]
    T1 -->|"Success + non-empty text"| OK["Return Response + Per-Attempt Telemetry"]
    T1 -->|"Retryable (404 / 429 / 5xx / Timeout / ConnErr)"| B1["Backoff 0.5s"]
    B1 --> T2["Fallback Tier 2"]
    T2 -->|"Retryable Fault"| B2["Backoff 0.5s"]
    B2 --> T3["Fallback Tier 3"]
    T3 -->|"Retryable Fault"| B3["Backoff 0.5s"]
    B3 --> T4["Fallback Tier 4"]
    T2 -->|"Success"| OK
    T3 -->|"Success"| OK
    T4 -->|"Success"| OK
    T1 -->|"Non-Retryable Error"| KB["Grounded Local KB Fallback"]
    T4 -->|"Exhausted"| KB
```

| Resilience Mechanism | Module | Behavior & Defaults |
| :--- | :--- | :--- |
| **4-Tier Model Fallback Chain** | `src/config.py` | Deduplicated ordered chain starting with configured primary tier; switches on `404`, `429`, `5xx`, `TimeoutError`, `ConnectionError`, and transient overload tokens; `0.5s` delay between switches |
| **Per-Attempt Telemetry** *(`feature/live-mlops-monitoring`)* | `src/config.py` | Tracks exact `api_attempt_count`, `retry_count`, `fallback_count`, ordered `models_tried`, and sanitized `attempt_details` (`attempt`, `model`, `outcome`, `error_code`)—never leaking raw prompts or keys |
| **Thread-Safe Wall-Clock Timeout** | `mlops/resilience.py` | `run_with_timeout()` uses `ThreadPoolExecutor(max_workers=1)` rather than `signal.alarm`, ensuring safe execution inside Streamlit worker threads and cross-platform CI runners (`30.0s` default) |
| **Exponential Backoff Wrapper** | `mlops/resilience.py` | `execute_with_resilience()` / `@retry_with_backoff` performs up to `3` retries (`0.5s → 1.0s → 2.0s`, multiplier `2.0`) on HTTP `{408, 429, 500, 502, 503, 504}` and transient network errors; passes non-transient errors through immediately |
| **Weather Telemetry Fallback** | `mlops/resilience.py` | `fetch_weather_telemetry()` queries Open-Meteo (`10.0s` timeout) with retries and degrades to offline defaults (`26.0°C`, `68.0%` humidity, `0.0 mm` precipitation) when unreachable |
| **Zero-Exception Logging** | `mlops/tracker.py`, `mlops/supabase_telemetry.py` | All filesystem, MLflow, and PostgREST calls are wrapped in `try...except`; Supabase writes time out after `3.0s` and use `Prefer: return=minimal,resolution=ignore-duplicates` |

---

## Technology Stack and Development Tools

| Category | Technologies & Libraries | Role in Repository |
| :--- | :--- | :--- |
| **Core Runtime** | Python `3.10` / `3.11` | Primary application, orchestration, and MLOps runtime |
| **Frontend & Visualization** | Streamlit `>=1.42.0`, Altair, HTML/CSS/JS | Responsive conversational UI, multipage monitoring dashboard, parallax motion layer |
| **Multimodal AI Integration** | Cloud multimodal inference SDK (`requirements.txt`), Pillow `>=10.0.0` | Managed VLM/LLM invocation and in-memory image normalization |
| **Knowledge Retrieval & Data** | pandas `>=2.0.0`, Python `re` / `dataclasses` | Structured 5-taxonomy knowledge base and tabular telemetry aggregation |
| **Machine Learning** | scikit-learn `>=1.3.0`, NumPy | `StandardScaler` + `RandomForestClassifier` tabular crop recommender |
| **Experiment Tracking** | MLflow `>=2.16.0,<4.0.0` | Local experiment runs, metric logging, and model artifact persistence |
| **Live Telemetry Database** | Supabase (PostgreSQL / PostgREST), Python stdlib `urllib.request` | Zero-extra-dependency, RLS-protected operational telemetry ingestion and querying |
| **Weather Telemetry (Standalone)** | Open-Meteo REST API | Optional weather retrieval wrapped in exponential backoff resilience |
| **Configuration Management** | `python-dotenv >=1.0.0`, environment variables, Streamlit secrets | Layered, gitignored secret resolution across local, Docker, and cloud hosts |
| **Testing & Quality** | `pytest >=8.0.0`, `unittest.mock`, Streamlit `AppTest` | Offline unit, integration, AST hygiene, UI contrast, and telemetry verification |
| **CI/CD & DevOps** | GitHub Actions, Docker (`python:3.10-slim`), Dev Containers | Automated secret-leak scan, offline test execution, and reproducible containerization |

---

## Repository Directory Structure

```text
crop_intelligence_system/
├── .devcontainer/
│   └── devcontainer.json                  # Preconfigured Python 3.11 dev container (port 8501)
├── .github/
│   └── workflows/
│       └── ci.yml                         # GitHub Actions CI: secret scan & offline pytest
├── .streamlit/
│   └── secrets.toml.example               # [feature branch] Cloud secrets template (never commit secrets.toml)
├── docs/
│   ├── assets/
│   │   └── social_preview.png             # 1280x640 repository social preview banner
│   └── screenshots/
│       ├── crop_analysis_chat.png         # 5-point conversational crop diagnosis view
│       ├── home_interface.png             # Header, NPK badges, animated hero & chat input
│       ├── mlops_monitoring_auth.png      # Fail-closed admin authentication gate
│       ├── mlops_monitoring_dashboard.png # Unlocked dashboard with MLflow snapshot
│       └── soil_npk_popover.png           # Soil NPK/pH configuration popover
├── interface/
│   ├── app.py                             # Farmer-facing responsive Streamlit UI
│   ├── motion_layer.py                    # Encapsulated parallax backdrop & hero animations
│   ├── assets/
│   │   └── farm_landscape.jpg             # 1024x558 farm landscape hero visual asset
│   └── pages/
│       └── 1_MLOps_Monitoring.py          # [feature branch] Password-gated live monitoring & MLflow dashboard
├── mlops/
│   ├── __init__.py
│   ├── mlflow_training_history.json       # [feature branch] Verified read-only snapshot of local mlruns/
│   ├── resilience.py                      # Thread-safe timeouts, retries & weather wrapper
│   ├── supabase_schema.sql                # [feature branch] PostgreSQL DDL, indexes, RLS & service_role policies
│   ├── supabase_telemetry.py              # [feature branch] Zero-dep PostgREST client, redaction & KPI math
│   ├── tabular_crop.py                    # Validated RandomForest crop recommender pipeline
│   └── tracker.py                         # Fail-safe MLflow + JSONL (+ opt-in Supabase on feature branch)
├── src/
│   ├── __init__.py
│   ├── config.py                          # Env/secret resolution, history builder & 4-tier chain
│   ├── modular_vision/
│   │   ├── __init__.py
│   │   └── pipeline.py                    # Multimodal image encoder & 5-point formatter
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   └── router.py                      # Intent classifier, RAG grounding & routing engine
│   └── rag/
│       ├── __init__.py
│       └── kb_retriever.py                # 5-taxonomy KB (18 entries) & soil NPK/pH rules
├── tests/
│   ├── test_live_monitoring.py            # [feature branch] Telemetry, RLS allowlist, UI & fallback tests (16)
│   ├── test_mlops_pipeline.py             # Secret scan, tabular ML, resilience & MLflow (10)
│   └── test_system.py                     # Core routing, vision, KB, UI & motion tests (16)
├── .dockerignore                          # Excludes secrets, mlruns/, logs/ & caches from image
├── .env.example                           # Local environment variable template
├── .gitignore                             # Blocks .env, secrets.toml, weights, mlruns/ & logs/
├── Dockerfile                             # Slim Python 3.10 image with healthcheck on :8501
├── LICENSE                                # MIT License
├── MLOPS_README.md                        # Preserved MLOps operations & rollback guide
├── README.md                              # Primary platform documentation
└── requirements.txt                       # Python dependency specification
```

*Files marked `[feature branch]` reside on [`feature/live-mlops-monitoring`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/tree/feature/live-mlops-monitoring) and are not yet merged into `main`. Runtime-generated directories (`mlruns/`, `logs/`) and local secret files (`.env`, `.streamlit/secrets.toml`) are excluded from version control via [`.gitignore`](.gitignore).*

---

## Installation and Environment Setup

### Prerequisites

- **Python `3.10` or `3.11`**
- **`pip`** (or any virtual environment manager)
- **Git**
- *(Optional)* **Docker** for containerized deployment
- *(Optional)* A **cloud multimodal inference API key** for live AI diagnostics (without one, the app runs seamlessly in grounded local KB fallback mode)
- *(Optional)* A **Supabase PostgreSQL project** if enabling persistent live telemetry monitoring

### 1. Clone the Repository

```bash
git clone https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System.git
cd Self_Learning_Crop_Intelligence_System
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy the template and populate only the settings required for your environment:

```bash
cp .env.example .env
```

Review [`.env.example`](.env.example) for exact variable names:
- **Inference API Key & Optional Model Override (`main` & feature branch):** Required for live multimodal VLM/LLM responses; leave blank to exercise offline grounded KB fallback mode.
- **Optional Live Monitoring Variables (`feature/live-mlops-monitoring` only):**
  - `ENABLE_LIVE_MONITORING` — Defaults to `false` (strictly opt-in).
  - `MONITORING_ENVIRONMENT` — Label such as `production`, `staging`, or `local`.
  - `MONITORING_ADMIN_PASSWORD` — Required to unlock `pages/1_MLOps_Monitoring.py` (fails closed when unset).
  - `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_TELEMETRY_TABLE` — Required only when `ENABLE_LIVE_MONITORING=true`.

> **Database Setup (Opt-In Live Monitoring, `feature/live-mlops-monitoring`):** If enabling persistent telemetry, execute [`mlops/supabase_schema.sql`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/supabase_schema.sql) in your PostgreSQL SQL editor to create `public.inference_telemetry`, performance indexes, Row Level Security rules, and `service_role`-only policies.

---

## Application Execution Instructions

### 1. Launch the Main Web Interface

```bash
streamlit run interface/app.py
```

Open `http://localhost:8501` in your browser.
- Use the **`+`** attachment button (or drag-and-drop) to upload a crop leaf image (`PNG`, `JPG`, `JPEG`, `WEBP`).
- Open the top-right **`⋮`** menu to customize soil `N`, `P`, `K`, `pH`, and optional target-crop hints.
- Click **`MLOps Monitoring`** in the header *(available on `feature/live-mlops-monitoring`)* to open the password-gated observability dashboard.

### 2. Run the Standalone Tabular Crop Recommender

```bash
python3 -c "from mlops.tabular_crop import TabularCropRecommender; r = TabularCropRecommender(); print(r.train())"
```

This trains the `StandardScaler` + `RandomForestClassifier` pipeline on the deterministic 300-row agronomic dataset, evaluates on the stratified hold-out split, and logs parameters, metrics, `dataset_metadata.json`, and the model artifact under `mlruns/`.

### 3. Launch the Local MLflow Tracking UI

```bash
MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns --port 5000
```

Visit `http://127.0.0.1:5000` to explore both experiments:
- `crop_intelligence_mlops` — Tabular training runs, metrics, and serialized model artifacts.
- `crop_intelligence_inference` — Multimodal vision, RAG, chat, and tabular inference telemetry.

### 4. Build & Run Locally with Docker

```bash
docker build -t crop-intelligence-system .
docker run --rm -p 8501:8501 --env-file .env crop-intelligence-system
```

Open `http://localhost:8501`. Pass `--env-file .env` (rather than inline key strings) to avoid recording secrets in shell history.

---

## Testing and Validation

The repository includes automated offline tests across three pytest suites (**26 tests on `main`**, **+16 additional tests on `feature/live-mlops-monitoring` = 42 total**). All external VLM/LLM, weather, and telemetry HTTP calls are mocked, and tracking writes are isolated to temporary directories via autouse fixtures:

| Test Suite | Branch | Tests | Coverage Focus |
| :--- | :--- | :---: | :--- |
| [`tests/test_system.py`](tests/test_system.py) | `main` | 16 | Zero `.pt`/`.pth` & deep-learning import check, 5-dataset KB coverage, soil advisory thresholds, image encoder resizing/RGB conversion, strict 5-point formatting, greeting/conversational routing, multi-turn history, emoji stripping, fallback-chain failover, corrupt image handling, UI structure, and motion-layer encapsulation |
| [`tests/test_mlops_pipeline.py`](tests/test_mlops_pipeline.py) | `main` | 10 | Tracked-file secret hygiene scan, tabular feature validation/preprocessing, MLflow experiment tracking and prediction schema, exponential backoff/timeout wrapper, weather telemetry resilience, structured response validation, JSONL/MLflow logging, read-only filesystem graceful degradation, tracking URI persistence, and end-to-end router event logging |
| [`tests/test_live_monitoring.py`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/tests/test_live_monitoring.py) | `feature/live-mlops-monitoring` | 16 | Opt-in feature flag default, secret/PII redaction, token extraction, payload allowlist enforcement, idempotent POST headers & health counters, exact attempt/retry/fallback/RAG counting, flag-disabled MLflow preservation, concurrent UUID uniqueness, KPI/P95 calculations, fail-closed admin auth, 4-tier per-attempt telemetry, repeated sample button clicks (`AppTest`), responsive contrast CSS, navigation buttons, and historical MLflow snapshot rendering |

### Run the Test Suite

```bash
PYTHONPATH=. python -m pytest -v
```

### Continuous Integration (`.github/workflows/ci.yml`)

Every `push` to `main` or `feat/*` (plus `feature/*` on `feature/live-mlops-monitoring`) and every `pull_request` to `main` automatically executes:
1. Python `3.10` setup with cached pip dependencies (`requirements.txt` + `pytest`).
2. Tracked-file secret-leak scan checking for hardcoded API key patterns.
3. Full offline `python -m pytest -v` suite with `PYTHONPATH=.` and local file-store MLflow enabled.

---

## Deployment

### Option 1: Docker Container

The [`Dockerfile`](Dockerfile) builds on `python:3.10-slim`, installs minimal build/`curl` tooling, pre-creates `logs/` and `mlruns/`, exposes port `8501`, and defines a native `HEALTHCHECK` against `http://localhost:8501/_stcore/health` (30s interval, 5s timeout, 15s start period, 3 retries).

```bash
docker build -t crop-intelligence-system .
docker run -d --name crop-intel -p 8501:8501 --env-file .env crop-intelligence-system
```

### Option 2: Managed Streamlit Cloud Hosting

1. Connect the GitHub repository and set the entrypoint to `interface/app.py`.
2. Populate secrets in **App Settings → Secrets** using [`.streamlit/secrets.toml.example`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/.streamlit/secrets.toml.example) *(`feature/live-mlops-monitoring`)* as the template.
3. Leave `ENABLE_LIVE_MONITORING = "false"` for stateless operation, or set it to `"true"` with your PostgreSQL telemetry settings and `MONITORING_ADMIN_PASSWORD` to activate live monitoring *(when deploying `feature/live-mlops-monitoring`)*.
4. Because `mlruns/` is gitignored and ephemeral on cloud hosts, the admin dashboard on `feature/live-mlops-monitoring` automatically displays the verified read-only training snapshot from [`mlops/mlflow_training_history.json`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/mlflow_training_history.json) when no local MLflow store exists.

### Option 3: GitHub Codespaces / VS Code Dev Containers

Open the repository in a Dev Container using [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json). It uses `python:1-3.11-bookworm`, automatically installs `requirements.txt`, forwards port `8501`, and launches the Streamlit server on attach.

---

## Security and Configuration Management

### Credential Precedence & Secret Hygiene

Configuration resolution in [`src/config.py`](src/config.py) and [`mlops/supabase_telemetry.py`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/supabase_telemetry.py) *(`feature/live-mlops-monitoring`)* checks **environment variables / `.env` first**, then **Streamlit `st.secrets`** (supporting both top-level and one-level nested sections), stripping surrounding quotes and whitespace cleanly.

- **Never commit secrets:** `.env`, `.env.local`, and `.streamlit/secrets.toml` are explicitly excluded by [`.gitignore`](.gitignore) and [`.dockerignore`](.dockerignore).
- **Automated CI leak detection:** GitHub Actions fails builds if tracked files match hardcoded API key patterns; an equivalent check runs inside `tests/test_mlops_pipeline.py`.
- **Fail-closed admin authentication (`feature/live-mlops-monitoring`):** `pages/1_MLOps_Monitoring.py` locks out all access when `MONITORING_ADMIN_PASSWORD` is unset and verifies submitted passwords in constant time using `hmac.compare_digest()`.

### Data Privacy & Database Security *(`feature/live-mlops-monitoring`)*

- **Strict Allowlist (`SUPABASE_ALLOWED_COLUMNS`):** Only 20 sanitized operational fields are transmitted to PostgreSQL (`request_id`, `timestamp`, `model_used`, `primary_model`, `input_type`, `mode`, `api_attempt_count`, `latency_ms`, `retry_count`, `fallback_count`, `status`, `error_sanitized`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `rag_retrieval_count`, `models_tried`, `attempt_details`, `mlflow_run_id`, `environment`).
- **Excluded Content:** Raw farmer prompts, uploaded images, image hashes, private conversations, and user emails are **never** sent to Supabase.
- **Regex Redaction & Truncation:** `sanitize_error_message()` strips API keys, JWTs, bearer tokens, key-value credentials, email addresses, and opaque blobs (`>= 80` chars), capping output to `300` characters (enforced at `<= 500` characters in PostgreSQL).
- **Row Level Security (RLS):** [`mlops/supabase_schema.sql`](https://github.com/preetamkamate/Self_Learning_Crop_Intelligence_System/blob/feature/live-mlops-monitoring/mlops/supabase_schema.sql) enables RLS on `public.inference_telemetry`, revokes all privileges from `PUBLIC`, `anon`, and `authenticated`, and grants `SELECT` and `INSERT` strictly to the server-side `service_role`.
- **Server-Side Only:** `SUPABASE_SERVICE_ROLE_KEY` must **never** be exposed in browser/client code.

---

## Real-World Applications

- **Smallholder & Field Advisory Support:** Fast photographic leaf triage paired with soil-aware NPK/pH context and clear chemical vs. organic options.
- **Agricultural Extension Workflows:** Standardized 5-point diagnostic summaries help extension officers document consistent recommendations across Corn, Apple, Cassava, Rice, Tomato, Chilli, Mango, and Banana crops.
- **Agritech Platform Reference Architecture:** Demonstrates how to pair cloud multimodal inference with grounded domain taxonomies, fault-tolerant fallback routing, and privacy-safe observability without GPU hosting costs.
- **MLOps Engineering & Teaching Benchmark:** Illustrates clean separation between offline experiment tracking (MLflow), opt-in cloud telemetry (PostgreSQL + RLS), resilience wrappers, and automated secret-hygiene CI pipelines.

---

## Future Development Roadmap

All items below are **planned enhancements** not yet implemented in the current codebase:

- [ ] **UI Integration for Tabular ML & Weather Telemetry:** Wire `TabularCropRecommender` and `fetch_weather_telemetry()` into a dedicated interactive crop-planning tab inside `interface/app.py`.
- [ ] **Expanded Agricultural Knowledge Base & Hybrid RAG:** Augment lexical retrieval with dense vector embeddings and a broader corpus covering regional crops, pest thresholds, and micronutrient disorders.
- [ ] **Full Multilingual Localization & Voice Interface:** Add explicit UI language selection, localized advisory rendering, regional-language KB keyword indexing, and speech-to-text / text-to-speech support for low-literacy field accessibility.
- [ ] **Real-World Field Dataset Integration:** Replace the deterministic synthetic crop-profile generator with validated soil-health and meteorological field datasets and publish benchmark evaluations.
- [ ] **Closed-Loop Feedback & Self-Learning Pipeline:** Implement consented agronomist/farmer verification labels, data-drift monitoring, automated retraining workflows, and shadow model evaluation before promotion.
- [ ] **Distributed Rate Limiting & Caching:** Add shared response caching for identical KB/soil advisories and external telemetry alerting (e.g., latency spikes or elevated fallback rates).
- [ ] **Live Supabase Telemetry Screenshots:** Add production monitoring chart captures once a live database instance is populated with operational traffic.

---

## Contributors and Acknowledgments

- **Author & Maintainer:** Preetam Kamate ([`@preetamkamate`](https://github.com/preetamkamate))
- **Agronomic Reference Frameworks:** Structured taxonomy mappings and management guidelines conceptually reference PlantVillage (Corn), FGVC8 Plant Pathology (Apple), Cassava Leaf Disease benchmarks, Indian Council of Agricultural Research (ICAR) guidelines (IIMR, CITH, CTCRI, NRRI, IIRR, NBAIR, Soil Health Card), and Indian Institute of Horticultural Research (IIHR) advisory frameworks.
- **Weather Data Integration:** Optional weather telemetry helper interfaces with the public Open-Meteo API.
- **Open-Source Ecosystem:** Built with Python, Streamlit, scikit-learn, MLflow, pandas, NumPy, Altair, Pillow, and pytest.

Contributions, issue reports, and technical reviews are welcome via pull requests against `main` (please ensure CI secret-hygiene checks and offline pytest suites pass).

---

## License

This project is licensed under the **MIT License** — see the [`LICENSE`](LICENSE) file for details.

```text
Copyright (c) 2026 Preetam Kamate
```
