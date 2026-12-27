-- ============================================================================
-- Self-Learning Crop Intelligence System — Live MLOps Inference Telemetry Schema
-- Target: Supabase (PostgreSQL) — Free Tier Compatible
--
-- PRIVACY & SECURITY DESIGN:
--   * Stores ONLY sanitized operational telemetry (model, latency, counts,
--     status, redacted error summary, optional token counts, RAG count).
--   * NEVER stores farmer PII, raw prompts, raw images, image hashes,
--     API keys, or private conversations.
--   * Row Level Security (RLS) is ENABLED with NO anonymous access.
--     Server-side writes/reads from Streamlit Cloud use SUPABASE_SERVICE_ROLE_KEY
--     stored exclusively in Streamlit Cloud Secrets.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS public.inference_telemetry (
    request_id          UUID PRIMARY KEY,
    timestamp           TIMESTAMPTZ NOT NULL DEFAULT timezone('utc', now()),
    model_used          TEXT NOT NULL,
    primary_model       TEXT,
    input_type          TEXT NOT NULL CHECK (input_type IN ('image', 'RAG', 'chat', 'tabular')),
    mode                TEXT,
    api_attempt_count   INTEGER NOT NULL DEFAULT 0 CHECK (api_attempt_count >= 0),
    latency_ms          DOUBLE PRECISION NOT NULL CHECK (latency_ms >= 0),
    retry_count         INTEGER NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
    fallback_count      INTEGER NOT NULL DEFAULT 0 CHECK (fallback_count >= 0),
    status              TEXT NOT NULL CHECK (status IN ('success', 'error', 'fallback')),
    error_sanitized     TEXT CHECK (error_sanitized IS NULL OR char_length(error_sanitized) <= 500),
    prompt_tokens       INTEGER CHECK (prompt_tokens IS NULL OR prompt_tokens >= 0),
    completion_tokens   INTEGER CHECK (completion_tokens IS NULL OR completion_tokens >= 0),
    total_tokens        INTEGER CHECK (total_tokens IS NULL OR total_tokens >= 0),
    rag_retrieval_count INTEGER NOT NULL DEFAULT 0 CHECK (rag_retrieval_count >= 0),
    models_tried        JSONB NOT NULL DEFAULT '[]'::jsonb, -- CHANGED
    attempt_details     JSONB NOT NULL DEFAULT '[]'::jsonb, -- CHANGED
    mlflow_run_id       TEXT,
    environment         TEXT NOT NULL DEFAULT 'production',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT timezone('utc', now())
);

-- Indexes for fast dashboard filtering & time-series aggregation
CREATE INDEX IF NOT EXISTS idx_inference_telemetry_timestamp
    ON public.inference_telemetry (timestamp DESC);

CREATE INDEX IF NOT EXISTS idx_inference_telemetry_model_used
    ON public.inference_telemetry (model_used);

CREATE INDEX IF NOT EXISTS idx_inference_telemetry_status
    ON public.inference_telemetry (status);

CREATE INDEX IF NOT EXISTS idx_inference_telemetry_input_type
    ON public.inference_telemetry (input_type);

-- Enable Row Level Security (default-deny for anon and authenticated browser roles)
ALTER TABLE public.inference_telemetry ENABLE ROW LEVEL SECURITY;

-- Lock down privileges explicitly: revoke public/anon access, allow service_role only
REVOKE ALL ON TABLE public.inference_telemetry FROM PUBLIC;
REVOKE ALL ON TABLE public.inference_telemetry FROM anon;
REVOKE ALL ON TABLE public.inference_telemetry FROM authenticated;
GRANT SELECT, INSERT ON TABLE public.inference_telemetry TO service_role;

-- Explicit server-side policies for service_role (defense in depth)
DROP POLICY IF EXISTS "service_role_insert_telemetry" ON public.inference_telemetry;
CREATE POLICY "service_role_insert_telemetry"
    ON public.inference_telemetry
    FOR INSERT
    TO service_role
    WITH CHECK (true);

DROP POLICY IF EXISTS "service_role_select_telemetry" ON public.inference_telemetry;
CREATE POLICY "service_role_select_telemetry"
    ON public.inference_telemetry
    FOR SELECT
    TO service_role
    USING (true);

COMMENT ON TABLE public.inference_telemetry IS
    'Sanitized live inference telemetry for Crop Intelligence System. Separate from native MLflow training tracking in mlruns/.';
COMMENT ON COLUMN public.inference_telemetry.request_id IS
    'Unique UUID per logical request (ensures idempotent ingestion).';
COMMENT ON COLUMN public.inference_telemetry.api_attempt_count IS
    'Exact number of external Gemini API calls made (0 for local greetings or offline pre-call errors).';
COMMENT ON COLUMN public.inference_telemetry.fallback_count IS
    'Count of model-to-model failovers plus offline KB fallback transitions.';
COMMENT ON COLUMN public.inference_telemetry.error_sanitized IS
    'Redacted and truncated operational error summary with secrets/PII stripped.';
COMMENT ON COLUMN public.inference_telemetry.models_tried IS -- CHANGED
    'Ordered JSON array of model IDs attempted for this logical request.'; -- CHANGED
COMMENT ON COLUMN public.inference_telemetry.attempt_details IS -- CHANGED
    'Ordered JSON array of sanitized per-attempt objects: {attempt, model, outcome, error_code}.'; -- CHANGED

-- Idempotent additive upgrade for existing deployments (run only after approval) -- CHANGED
ALTER TABLE public.inference_telemetry -- CHANGED
    ADD COLUMN IF NOT EXISTS models_tried JSONB NOT NULL DEFAULT '[]'::jsonb, -- CHANGED
    ADD COLUMN IF NOT EXISTS attempt_details JSONB NOT NULL DEFAULT '[]'::jsonb; -- CHANGED
