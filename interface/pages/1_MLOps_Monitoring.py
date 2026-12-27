"""
Access-Controlled Live MLOps Monitoring Dashboard (Supabase Telemetry + Local MLflow Status).

Retrieves real sanitized inference telemetry from Supabase PostgreSQL and keeps
native MLflow Random Forest training experiment tracking clearly separated.
Never uses hardcoded or simulated production data.
"""
from __future__ import annotations

from datetime import date, datetime, time as dt_time, timedelta, timezone
import json # CHANGED
from pathlib import Path
import sys
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mlops.supabase_telemetry import (
    check_monitoring_health,
    compute_telemetry_metrics,
    fetch_telemetry_records,
    is_admin_authenticated,
    resolve_admin_password,
)
from mlops.tracker import DEFAULT_EXPERIMENT_NAME, get_tracking_uri

st.set_page_config(
    page_title="MLOps Monitoring — Crop Intelligence System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_auth_gate() -> bool:
    """Enforce fail-closed admin authentication before displaying monitoring data."""
    if not resolve_admin_password():
        top_left, top_right = st.columns([0.82, 0.18], vertical_alignment="center") # CHANGED
        with top_left: # CHANGED
            st.title("MLOps Live Monitoring Dashboard")
        with top_right: # CHANGED
            if st.button("Back to Home", key="nav_back_to_home_locked", use_container_width=True): # CHANGED
                st.switch_page("app.py") # CHANGED
        st.warning(
            "Access control is locked because `MONITORING_ADMIN_PASSWORD` is not configured. "
            "Set `MONITORING_ADMIN_PASSWORD` in Streamlit Cloud Secrets or environment variables to unlock."
        )
        return False

    if st.session_state.get("mlops_admin_authenticated"):
        return True

    top_left, top_right = st.columns([0.82, 0.18], vertical_alignment="center") # CHANGED
    with top_left: # CHANGED
        st.title("MLOps Live Monitoring Dashboard")
    with top_right: # CHANGED
        if st.button("Back to Home", key="nav_back_to_home_login", use_container_width=True): # CHANGED
            st.switch_page("app.py") # CHANGED
    st.caption("Restricted admin view — operational telemetry only (no farmer PII, raw images, or prompts).")

    with st.form("mlops_admin_login", clear_on_submit=True):
        password = st.text_input("Admin Password", type="password", placeholder="Enter MONITORING_ADMIN_PASSWORD")
        submitted = st.form_submit_button("Sign In", type="primary")
        if submitted:
            if is_admin_authenticated(password):
                st.session_state["mlops_admin_authenticated"] = True
                st.rerun()
            else:
                st.error("Invalid password.")
    return False


def _render_health_panel(health: Dict[str, Any]) -> None:
    """Expose monitoring pipeline health and write failures transparently to the admin."""
    with st.expander("Monitoring Pipeline Health & Diagnostics", expanded=bool(health.get("last_write_error"))):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Feature Flag", "Enabled" if health["feature_flag_enabled"] else "Disabled")
        c2.metric("Supabase Credentials", "Configured" if health["credentials_configured"] else "Missing")
        c3.metric("Successful Writes (session)", int(health.get("write_success_count", 0)))
        c4.metric("Failed Writes (session)", int(health.get("write_failure_count", 0)))

        st.caption(
            f"Host: `{health.get('supabase_host') or 'not configured'}` · "
            f"Table: `{health.get('table_name')}` · "
            f"Environment: `{health.get('environment')}`"
        )
        if health.get("last_write_success_at"):
            st.caption(f"Last successful telemetry write: `{health['last_write_success_at']}`")
        if health.get("last_write_error"):
            st.error(
                f"Latest monitoring write failure ({health.get('last_write_error_at') or 'unknown time'}): "
                f"{health['last_write_error']}"
            )
        if not health["feature_flag_enabled"]:
            st.info(
                "Live telemetry ingestion is currently OFF (`ENABLE_LIVE_MONITORING=false`). "
                "Existing app inference continues normally without writing to Supabase."
            )


MLFLOW_HISTORY_SNAPSHOT_PATH = ROOT_DIR / "mlops" / "mlflow_training_history.json" # CHANGED


def _load_mlflow_history_snapshot( # CHANGED
    snapshot_path: Path = MLFLOW_HISTORY_SNAPSHOT_PATH, # CHANGED
) -> Dict[str, Any]: # CHANGED
    """Load the verified read-only historical export of local MLflow training runs.""" # CHANGED
    try: # CHANGED
        if not snapshot_path.is_file(): # CHANGED
            return {} # CHANGED
        data = json.loads(snapshot_path.read_text(encoding="utf-8")) # CHANGED
        return data if isinstance(data, dict) else {} # CHANGED
    except Exception as exc:  # noqa: BLE001 # CHANGED
        st.warning(f"Historical MLflow snapshot could not be parsed ({type(exc).__name__}: {exc}).") # CHANGED
        return {} # CHANGED


def _render_mlflow_snapshot(snapshot: Dict[str, Any]) -> None: # CHANGED
    """Display the exported real local `mlruns/` training metrics transparently.""" # CHANGED
    runs = snapshot.get("runs") if isinstance(snapshot.get("runs"), list) else [] # CHANGED
    if not runs: # CHANGED
        st.info("No historical MLflow training runs available in the exported snapshot.") # CHANGED
        return # CHANGED
    st.info( # CHANGED
        "Showing a **read-only exported snapshot** of the real local `mlruns/` store " # CHANGED
        "(`mlops/mlflow_training_history.json`), because `mlruns/` is gitignored and absent " # CHANGED
        "on Streamlit Cloud. This is separate from live Supabase inference monitoring." # CHANGED
    ) # CHANGED
    latest = runs[0] # CHANGED
    latest_metrics = latest.get("metrics") or {} # CHANGED
    m1, m2, m3, m4 = st.columns(4) # CHANGED
    m1.metric("RF Training Runs (Snapshot)", len(runs)) # CHANGED
    m2.metric("Latest Accuracy", f"{float(latest_metrics.get('accuracy', 0.0)):.4f}") # CHANGED
    m3.metric("Latest F1 Macro", f"{float(latest_metrics.get('f1_macro', 0.0)):.4f}") # CHANGED
    m4.metric("Latest F1 Weighted", f"{float(latest_metrics.get('f1_weighted', 0.0)):.4f}") # CHANGED
    st.caption( # CHANGED
        f"Experiment: `{snapshot.get('experiment_name', DEFAULT_EXPERIMENT_NAME)}` · " # CHANGED
        f"Latest Run ID: `{latest.get('run_id', 'unknown')}` · " # CHANGED
        f"Exported: `{snapshot.get('exported_at_utc', 'unknown')}` · " # CHANGED
        f"Historical inference runs in local `mlruns/`: `{snapshot.get('historical_inference_run_count', 'n/a')}`" # CHANGED
    ) # CHANGED
    summary_rows = [ # CHANGED
        { # CHANGED
            "run_id": r.get("run_id"), # CHANGED
            "start_time_utc": r.get("start_time_utc"), # CHANGED
            "status": r.get("status"), # CHANGED
            "model_version": (r.get("params") or {}).get("model_version"), # CHANGED
            "accuracy": (r.get("metrics") or {}).get("accuracy"), # CHANGED
            "f1_macro": (r.get("metrics") or {}).get("f1_macro"), # CHANGED
            "f1_weighted": (r.get("metrics") or {}).get("f1_weighted"), # CHANGED
            "n_estimators": (r.get("params") or {}).get("n_estimators"), # CHANGED
            "max_depth": (r.get("params") or {}).get("max_depth"), # CHANGED
            "dataset_n_samples": (r.get("params") or {}).get("dataset_n_samples"), # CHANGED
        } # CHANGED
        for r in runs # CHANGED
    ] # CHANGED
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True) # CHANGED


def _render_mlflow_status_section() -> None:
    """Show native MLflow training runs when present, else the verified exported snapshot.""" # CHANGED
    st.divider()
    st.subheader("Preserved Native MLflow Experiment Tracking (`mlruns/`)")
    st.caption(
        "Training experiments for the Random Forest crop recommendation model remain tracked natively "
        "in MLflow and are intentionally separate from Supabase live inference monitoring."
    )
    try:
        import os

        tracking_uri = get_tracking_uri()
        if tracking_uri.startswith("file://"):
            os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        import mlflow  # type: ignore import-untyped

        client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
        exp = client.get_experiment_by_name(DEFAULT_EXPERIMENT_NAME)
        if exp is None:
            snapshot = _load_mlflow_history_snapshot() # CHANGED
            if snapshot.get("runs"): # CHANGED
                _render_mlflow_snapshot(snapshot) # CHANGED
                return # CHANGED
            st.info(
                f"No `{DEFAULT_EXPERIMENT_NAME}` experiment found at the current tracking URI "
                f"(`{tracking_uri}`). Historical `mlruns/` remain intact in the repository."
            )
            return

        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=20,
        )
        if not runs:
            snapshot = _load_mlflow_history_snapshot() # CHANGED
            if snapshot.get("runs"): # CHANGED
                _render_mlflow_snapshot(snapshot) # CHANGED
                return # CHANGED
            st.info(f"Experiment `{DEFAULT_EXPERIMENT_NAME}` exists with 0 recorded training runs.")
            return

        latest = runs[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("RF Training Runs Found", len(runs))
        m2.metric("Latest Accuracy", f"{latest.data.metrics.get('accuracy', 0.0):.4f}")
        m3.metric("Latest F1 Macro", f"{latest.data.metrics.get('f1_macro', 0.0):.4f}")
        m4.metric("Latest F1 Weighted", f"{latest.data.metrics.get('f1_weighted', 0.0):.4f}")
        st.caption(f"Tracking URI: `{tracking_uri}` · Latest Run ID: `{latest.info.run_id}`")
    except Exception as exc:  # noqa: BLE001
        snapshot = _load_mlflow_history_snapshot() # CHANGED
        if snapshot.get("runs"): # CHANGED
            st.warning(f"Native MLflow store unavailable ({type(exc).__name__}); falling back to exported snapshot.") # CHANGED
            _render_mlflow_snapshot(snapshot) # CHANGED
            return # CHANGED
        st.warning(f"Local MLflow store could not be read in this environment ({type(exc).__name__}: {exc}).")


def _to_dataframe(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert raw Supabase telemetry rows into a typed DataFrame for charts."""
    df = pd.DataFrame(records)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    for col in ("api_attempt_count", "retry_count", "fallback_count", "rag_retrieval_count"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0
    df["latency_ms"] = pd.to_numeric(df.get("latency_ms", 0.0), errors="coerce").fillna(0.0)
    if "total_tokens" in df.columns:
        df["total_tokens"] = pd.to_numeric(df["total_tokens"], errors="coerce")
    df["bucket"] = df["timestamp"].dt.floor("h") if (
        (df["timestamp"].max() - df["timestamp"].min()) <= timedelta(days=3)
    ) else df["timestamp"].dt.floor("D")
    return df


def _render_charts(df: pd.DataFrame) -> None:
    """Render the 5 interactive Altair charts from real Supabase telemetry."""
    if df.empty:
        return

    # 1. API Requests Over Time (logical requests vs actual Gemini API attempts)
    ts_counts = (
        df.groupby("bucket", as_index=False)
        .agg(
            logical_requests=("request_id", "count"),
            api_calls=("api_attempt_count", "sum"),
        )
    )
    ts_long = ts_counts.melt(
        id_vars="bucket",
        value_vars=["logical_requests", "api_calls"],
        var_name="series",
        value_name="count",
    )
    ts_long["series"] = ts_long["series"].map(
        {"logical_requests": "Logical Requests", "api_calls": "Actual Gemini API Calls"}
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### API Requests Over Time")
        req_chart = (
            alt.Chart(ts_long)
            .mark_line(point=True)
            .encode(
                x=alt.X("bucket:T", title="Time (UTC)"),
                y=alt.Y("count:Q", title="Count"),
                color=alt.Color("series:N", title="Metric"),
                tooltip=["bucket:T", "series:N", "count:Q"],
            )
            .properties(height=300)
            .interactive()
        )
        st.altair_chart(req_chart, use_container_width=True)

    # 2. Response Latency Over Time
    with col_b:
        st.markdown("#### Response Latency Over Time (ms)")
        lat_chart = (
            alt.Chart(df)
            .mark_circle(size=65, opacity=0.8)
            .encode(
                x=alt.X("timestamp:T", title="Time (UTC)"),
                y=alt.Y("latency_ms:Q", title="Latency (ms)"),
                color=alt.Color(
                    "status:N",
                    title="Status",
                    scale=alt.Scale(
                        domain=["success", "fallback", "error"],
                        range=["#10B981", "#F59E0B", "#EF4444"],
                    ),
                ),
                tooltip=[
                    "timestamp:T",
                    "model_used:N",
                    "input_type:N",
                    "status:N",
                    alt.Tooltip("latency_ms:Q", format=".2f"),
                    "api_attempt_count:Q",
                ],
            )
            .properties(height=300)
            .interactive()
        )
        st.altair_chart(lat_chart, use_container_width=True)

    col_c, col_d = st.columns(2)
    # 3. Success vs Failure Breakdown
    with col_c:
        st.markdown("#### Success vs Failure")
        status_df = df.groupby("status", as_index=False).size().rename(columns={"size": "count"})
        status_chart = (
            alt.Chart(status_df)
            .mark_arc(innerRadius=55)
            .encode(
                theta=alt.Theta("count:Q"),
                color=alt.Color(
                    "status:N",
                    title="Status",
                    scale=alt.Scale(
                        domain=["success", "fallback", "error"],
                        range=["#10B981", "#F59E0B", "#EF4444"],
                    ),
                ),
                tooltip=["status:N", "count:Q"],
            )
            .properties(height=280)
        )
        st.altair_chart(status_chart, use_container_width=True)

    # 4. Model Usage Distribution
    with col_d:
        st.markdown("#### Model Usage Distribution")
        model_df = (
            df.groupby("model_used", as_index=False)
            .agg(requests=("request_id", "count"), api_calls=("api_attempt_count", "sum"))
            .sort_values("requests", ascending=False)
        )
        model_chart = (
            alt.Chart(model_df)
            .mark_bar(cornerRadiusEnd=4, color="#0D9488")
            .encode(
                x=alt.X("requests:Q", title="Logical Requests"),
                y=alt.Y("model_used:N", sort="-x", title="Actual Model Used"),
                tooltip=["model_used:N", "requests:Q", "api_calls:Q"],
            )
            .properties(height=280)
            .interactive()
        )
        st.altair_chart(model_chart, use_container_width=True)

    # 5. Retry and Fallback Trends
    st.markdown("#### Retry and Fallback Trends")
    rf_df = (
        df.groupby("bucket", as_index=False)
        .agg(retries=("retry_count", "sum"), fallbacks=("fallback_count", "sum"))
    )
    rf_long = rf_df.melt(
        id_vars="bucket",
        value_vars=["retries", "fallbacks"],
        var_name="event_type",
        value_name="count",
    )
    rf_long["event_type"] = rf_long["event_type"].map({"retries": "Retries", "fallbacks": "Fallbacks"})
    rf_chart = (
        alt.Chart(rf_long)
        .mark_bar()
        .encode(
            x=alt.X("bucket:T", title="Time (UTC)"),
            y=alt.Y("count:Q", title="Count"),
            color=alt.Color(
                "event_type:N",
                title="Event Type",
                scale=alt.Scale(domain=["Retries", "Fallbacks"], range=["#F59E0B", "#EF4444"]),
            ),
            xOffset="event_type:N",
            tooltip=["bucket:T", "event_type:N", "count:Q"],
        )
        .properties(height=280)
        .interactive()
    )
    st.altair_chart(rf_chart, use_container_width=True)


def main() -> None:
    """Render the access-controlled Supabase live MLOps monitoring dashboard."""
    if not _render_auth_gate():
        st.stop()

    header_left, header_home, header_right = st.columns([0.66, 0.17, 0.17], vertical_alignment="center") # CHANGED
    with header_left:
        st.title("Live MLOps Monitoring Dashboard")
        st.caption(
            "Live inference telemetry backed by **Supabase (PostgreSQL)**. "
            "Separate from native **MLflow** training experiment tracking (`mlruns/`)."
        )
    with header_home: # CHANGED
        if st.button("Back to Home", key="nav_back_to_home", use_container_width=True): # CHANGED
            st.switch_page("app.py") # CHANGED
    with header_right:
        if st.button("Sign Out", use_container_width=True):
            st.session_state["mlops_admin_authenticated"] = False
            st.rerun()

    health = check_monitoring_health()
    _render_health_panel(health)

    # Sidebar Filters
    with st.sidebar:
        st.header("Telemetry Filters")
        today_utc = datetime.now(timezone.utc).date()
        default_start = today_utc - timedelta(days=30)
        date_selection = st.date_input(
            "Date Range (UTC)",
            value=(default_start, today_utc),
            max_value=today_utc + timedelta(days=1),
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            start_date, end_date = date_selection
        elif isinstance(date_selection, date):
            start_date = end_date = date_selection
        else:
            start_date, end_date = default_start, today_utc

        input_type_filter = st.selectbox(
            "Input Type",
            options=["All", "image", "RAG", "chat", "tabular"],
            index=0,
        )
        include_local_greetings = st.checkbox("Include local greetings (0 API calls)", value=True)
        refresh_clicked = st.button("Refresh Live Data", type="primary", use_container_width=True)
        if refresh_clicked:
            st.rerun()

    start_iso = datetime.combine(start_date, dt_time.min, tzinfo=timezone.utc).isoformat()
    end_iso = datetime.combine(end_date, dt_time.max, tzinfo=timezone.utc).isoformat()

    fetch_result = fetch_telemetry_records(
        start_iso=start_iso,
        end_iso=end_iso,
        input_type=None if input_type_filter == "All" else input_type_filter,
        limit=5000,
    )

    if not fetch_result["ok"]:
        st.error(f"Could not retrieve live telemetry from Supabase: {fetch_result['error']}")
        _render_mlflow_status_section()
        return

    records: List[Dict[str, Any]] = list(fetch_result["records"])
    all_models = sorted({str(r.get("model_used") or "unknown") for r in records})

    with st.sidebar:
        selected_models = st.multiselect(
            "Model Filter",
            options=all_models,
            default=all_models,
        )

    if selected_models:
        records = [r for r in records if str(r.get("model_used") or "unknown") in selected_models]
    elif all_models:
        records = []

    if not include_local_greetings:
        records = [r for r in records if str(r.get("mode") or "") != "greeting"]

    metrics = compute_telemetry_metrics(records)

    # KPI Row 1
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Requests", metrics["total_requests"])
    k2.metric("Actual Gemini API Calls", metrics["actual_api_calls"])
    k3.metric("Successful Requests", metrics["successful_requests"])
    k4.metric("Failed Requests", metrics["failed_requests"], delta=f"{metrics['fallback_requests']} fallbacks", delta_color="off")

    # KPI Row 2
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Success Rate", f"{metrics['success_rate']:.2f}%")
    k6.metric("Avg Latency", f"{metrics['avg_latency_ms']:.1f} ms")
    k7.metric("P95 Latency", f"{metrics['p95_latency_ms']:.1f} ms")
    k8.metric("Retries / Fallbacks", f"{metrics['total_retries']} / {metrics['total_fallbacks']}")

    # Optional secondary telemetry counts
    s1, s2 = st.columns(2)
    token_label = (
        f"{metrics['total_tokens']:,} ({metrics['token_records_count']} calls)"
        if metrics["total_tokens"] is not None
        else "Unavailable"
    )
    s1.caption(f"**Token Usage (when reported by Gemini):** {token_label}")
    s2.caption(f"**Total RAG Retrievals:** {metrics['total_rag_retrievals']:,}")

    if not records:
        st.info("No live telemetry records found in Supabase for the selected date range and filters.")
        _render_mlflow_status_section()
        return

    df = _to_dataframe(records)
    st.divider()
    _render_charts(df)

    st.divider()
    st.subheader("Recent Sanitized Telemetry Events")
    display_cols = [
        c
        for c in (
            "timestamp",
            "request_id",
            "model_used",
            "primary_model", # CHANGED
            "models_tried", # CHANGED
            "attempt_details", # CHANGED
            "input_type",
            "mode",
            "api_attempt_count",
            "latency_ms",
            "retry_count",
            "fallback_count",
            "status",
            "rag_retrieval_count",
            "total_tokens",
            "error_sanitized",
        )
        if c in df.columns
    ]
    display_df = df[display_cols].sort_values("timestamp", ascending=False).head(200).copy() # CHANGED
    for json_col in ("models_tried", "attempt_details"): # CHANGED
        if json_col in display_df.columns: # CHANGED
            display_df[json_col] = display_df[json_col].apply( # CHANGED
                lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else ("" if v is None else str(v)) # CHANGED
            ) # CHANGED
    st.dataframe( # CHANGED
        display_df, # CHANGED
        use_container_width=True,
        hide_index=True,
    )

    _render_mlflow_status_section()


if __name__ == "__main__":
    main()
