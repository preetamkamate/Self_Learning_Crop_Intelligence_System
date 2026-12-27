"""
Pytest verification suite for the Zero-to-N Crop Intelligence System.

Verifies:
- Zero local `.pt`/`.pth` checkpoint dependencies across `src/` and `interface/`.
- 5-dataset ICAR/IIHR knowledge base coverage and soil NPK/pH advisory.
- In-memory multimodal image encoding and strict 5-point diagnostic formatting.
- Direct Gemini fallback-chain routing (with mocked client + offline resilience).
- Clean Streamlit UI structure without personal or semester branding.
"""
from __future__ import annotations

import ast
import io
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from google.genai import errors as genai_errors
import pytest
from PIL import Image

import src.config as config_mod
from src.config import (
    DEFAULT_MODEL,
    GEMINI_MODEL_CHAIN,
    format_model_display_name,
    resolve_gemini_api_key,
    resolve_gemini_model,
)
from src.modular_vision.pipeline import (
    REQUIRED_SECTIONS,
    FivePointResponseFormatter,
    ModularVisionPipeline,
    MultimodalImageEncoder,
)
from src.orchestrator.router import CropRouter
from src.rag.kb_retriever import SUPPORTED_DATASETS, KnowledgeBaseRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_mlops_tracking(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Prevent test executions from writing mocked telemetry into production mlruns/ or logs/."""
    import mlops.tracker as tracker_mod

    monkeypatch.setattr(tracker_mod, "DEFAULT_MLRUNS_DIR", tmp_path / "mlruns")
    monkeypatch.setattr(tracker_mod, "DEFAULT_LOG_PATH", tmp_path / "logs" / "inference_log.jsonl")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


def _make_sample_image(size: tuple[int, int] = (320, 240), mode: str = "RGB") -> Image.Image:
    """Create a synthetic in-memory leaf-colored test image."""
    color = (64, 140, 72, 255) if mode == "RGBA" else (64, 140, 72)
    return Image.new(mode, size, color=color)


def test_no_local_weight_checkpoints_or_torch_imports():
    """Ensure the codebase contains zero .pt/.pth checkpoints and zero torch imports."""
    excluded_parts = {".venv", "venv", ".git", "__pycache__"}
    checkpoint_files = [
        p
        for ext in ("*.pt", "*.pth")
        for p in ROOT_DIR.rglob(ext)
        if not any(part in excluded_parts for part in p.parts)
    ]
    assert checkpoint_files == [], f"Unexpected checkpoint files found: {checkpoint_files}"

    for folder in ("src", "interface"):
        for py_file in (ROOT_DIR / folder).rglob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            assert "import torch" not in source
            assert "from torch" not in source


def test_kb_retriever_covers_all_five_datasets():
    """Verify all 5 required taxonomies exist and return grounded matches."""
    retriever = KnowledgeBaseRetriever()
    datasets = retriever.list_datasets()
    assert datasets == [
        "PlantVillage (Corn)",
        "FGVC8 (Apple)",
        "Cassava Leaf Disease",
        "ICAR Research",
        "IIHR Advisory",
    ]
    assert tuple(datasets) == SUPPORTED_DATASETS

    for ds in datasets:
        entries = retriever.get_entries_by_dataset(ds)
        assert len(entries) >= 1, f"Missing entries for dataset: {ds}"

    corn_hits = retriever.retrieve("rectangular gray lesions on corn leaf")
    assert corn_hits[0]["dataset"] == "PlantVillage (Corn)"

    apple_hits = retriever.retrieve("olive velvety apple scab spot")
    assert apple_hits[0]["dataset"] == "FGVC8 (Apple)"

    cassava_hits = retriever.retrieve("cassava mosaic yellow mottling whitefly")
    assert cassava_hits[0]["dataset"] == "Cassava Leaf Disease"

    df = retriever.to_dataframe()
    assert not df.empty
    assert set(datasets).issubset(set(df["dataset"].unique()))


def test_soil_advisory_classification():
    """Verify ICAR soil NPK and pH threshold evaluations."""
    low_acidic = KnowledgeBaseRetriever.get_soil_advisory(n=20, p=10, k=15, ph=4.8)
    assert low_acidic["n_status"] == "Low"
    assert low_acidic["p_status"] == "Low"
    assert low_acidic["k_status"] == "Low"
    assert low_acidic["ph_status"] == "Acidic"
    assert len(low_acidic["recommendations"]) >= 3

    optimal = KnowledgeBaseRetriever.get_soil_advisory(n=90, p=42, k=43, ph=6.5)
    assert optimal["n_status"] == "Optimal"
    assert optimal["p_status"] == "Optimal"
    assert optimal["k_status"] == "Optimal"
    assert optimal["ph_status"] == "Neutral / Optimal"


def test_multimodal_image_encoder_normalizes_and_resizes():
    """Verify default 1024x1024 cap, quality=85 JPEG compression, RGBA conversion, and Part creation."""
    encoder = MultimodalImageEncoder()
    assert encoder.max_dimension == 1024
    assert encoder.jpeg_quality == 85

    large_rgba = _make_sample_image(size=(2048, 1024), mode="RGBA")
    buf = io.BytesIO()
    large_rgba.save(buf, format="PNG")
    buf.seek(0)

    encoded = encoder.encode(buf)
    assert encoded.mime_type == "image/jpeg"
    assert encoded.width == 1024
    assert encoded.height == 512
    assert len(encoded.data) > 0
    part = encoded.to_genai_part()
    assert part is not None


def test_five_point_formatter_strict_enforcement():
    """Verify formatter enforces all 5 exact headings in order for arbitrary inputs."""
    partial_raw = (
        "1. Diagnosis: Northern Corn Leaf Blight\n"
        "3. Chemical Solution: Propiconazole 25% EC (1 mL/L)"
    )
    formatted = FivePointResponseFormatter.enforce_five_point_format(partial_raw)
    assert FivePointResponseFormatter.validate_five_point_format(formatted)

    for idx, heading in enumerate(REQUIRED_SECTIONS, start=1):
        assert f"{idx}. **{heading}:**" in formatted

    json_raw = (
        '{"Diagnosis": "Apple Scab", "Reason": "Venturia inaequalis", '
        '"Chemical Solution": "Captan 50% WP", "Organic Solution": "Wettable sulfur", '
        '"What to do next": "Remove fallen leaves."}'
    )
    from_json = FivePointResponseFormatter.enforce_five_point_format(json_raw)
    assert FivePointResponseFormatter.validate_five_point_format(from_json)
    assert "Apple Scab" in from_json


def test_router_multimodal_primary_model_with_mock_client():
    """Verify multimodal image routing calls gemini-3.5-flash-lite and returns 5 points."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=(
            "1. **Diagnosis:** PlantVillage (Corn) — Common Rust\n"
            "2. **Reason:** Puccinia sorghi windborne fungal spores under humid conditions.\n"
            "3. **Chemical Solution:** Mancozeb 75% WP at 2.5 g/L.\n"
            "4. **Organic Solution:** Wettable sulfur 2 g/L foliar spray.\n"
            "5. **What to do next:** Scout upper canopy every 5 days."
        )
    )

    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")
    result = router.route(
        query="Identify this corn leaf disease",
        image=_make_sample_image(),
        soil_params={"n": 80, "p": 40, "k": 45, "ph": 6.4},
    )

    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert len(call_kwargs["contents"]) == 2
    assert result["used_live_api"] is True
    assert result["model"] == "gemini-3.5-flash-lite"
    assert result["mode"] == "multimodal_diagnosis"
    assert result["is_five_point"] is True
    assert FivePointResponseFormatter.validate_five_point_format(result["response"])


def test_router_offline_fallback_without_api_key(monkeypatch: pytest.MonkeyPatch):
    """Verify graceful 5-point fallback when GEMINI_API_KEY is unset."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setattr(config_mod, "_read_streamlit_secret", lambda _: "")
    router = CropRouter(client=None, model_name="gemini-3.5-flash-lite")

    img_result = router.route(
        query="Check cassava leaf mosaic symptoms",
        image=_make_sample_image(),
    )
    assert img_result["used_live_api"] is False
    assert img_result["is_five_point"] is True
    assert FivePointResponseFormatter.validate_five_point_format(img_result["response"])

    text_diag = router.route(query="Diagnose tomato early blight spots")
    assert text_diag["mode"] == "text_diagnosis"
    assert text_diag["is_five_point"] is True
    assert FivePointResponseFormatter.validate_five_point_format(text_diag["response"])


def test_greeting_and_conversational_routing_without_corn_fallback(monkeypatch: pytest.MonkeyPatch):
    """Greetings and casual queries must return a friendly welcome without Corn fallback."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setattr(config_mod, "_read_streamlit_secret", lambda _: "")
    router = CropRouter(client=None, model_name="gemini-3.5-flash-lite")

    for greeting in ("hi", "hello", "hey!", "namaste", "good morning", "how do I upload a leaf photo?"):
        res = router.route(query=greeting)
        assert res["mode"] == "greeting", f"Expected greeting mode for {greeting!r}"
        assert res["is_five_point"] is False
        assert res["kb_matches"] == []
        assert res["error"] is None
        lowered = res["response"].lower()
        assert "upload a leaf photo" in lowered
        assert "symptom" in lowered
        assert "npk" in lowered and "ph" in lowered
        assert "cercospora" not in lowered
        assert "1. **diagnosis:**" not in lowered

    # Greeting + actual symptom must still route to diagnosis
    symptom_res = router.route(query="Hi, my corn leaves have rectangular gray spots")
    assert symptom_res["mode"] == "text_diagnosis"
    assert symptom_res["is_five_point"] is True

    # General conversational query without symptoms must not dump Corn Cercospora Leaf Spot
    casual_res = router.route(query="Tell me a quick thought for today")
    assert casual_res["mode"] == "conversational_chat"
    assert casual_res["is_five_point"] is False
    assert casual_res["kb_matches"] == []
    assert "cercospora" not in casual_res["response"].lower()


def test_gemini_config_loads_default_model_chain_and_st_secrets(monkeypatch: pytest.MonkeyPatch):
    """Verify gemini-3.5-flash-lite default, fallback chain order, display names, and st.secrets."""
    monkeypatch.setattr(config_mod, "_ENV_LOADED", True)
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "")

    import streamlit as st

    assert GEMINI_MODEL_CHAIN == [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.8-flash",
    ]
    assert format_model_display_name("gemini-3.5-flash-lite") == "Gemini 3.5 Flash-Lite"
    assert format_model_display_name("gemini-3.1-flash-lite") == "Gemini 3.1 Flash-Lite"

    # No secrets present -> defaults to exact gemini-3.5-flash-lite
    monkeypatch.setattr(st, "secrets", {})
    assert resolve_gemini_model() == "gemini-3.5-flash-lite" == DEFAULT_MODEL
    assert resolve_gemini_api_key() == ""

    # Top-level st.secrets key
    monkeypatch.setattr(st, "secrets", {"GEMINI_API_KEY": "  st-top-secret-key  "})
    assert resolve_gemini_api_key() == "st-top-secret-key"

    # Nested section in st.secrets
    monkeypatch.setattr(st, "secrets", {"gemini": {"GEMINI_API_KEY": "st-nested-secret-key"}})
    assert resolve_gemini_api_key() == "st-nested-secret-key"


def test_router_text_disease_invokes_primary_model_with_five_datasets():
    """Verify crop disease text queries invoke gemini-3.5-flash-lite with 5-dataset RAG context."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=(
            "1. **Diagnosis:** FGVC8 (Apple) — Apple Scab\n"
            "2. **Reason:** Venturia inaequalis fungal spores during cool wet spring weather.\n"
            "3. **Chemical Solution:** Mancozeb 75% WP (2.5 g/L) or Captan 50% WP (2 g/L).\n"
            "4. **Organic Solution:** Wettable sulfur (2-3 g/L) and autumn urea leaf litter spray.\n"
            "5. **What to do next:** Rake fallen orchard leaves and prune canopy for airflow."
        )
    )

    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")
    result = router.route(
        query="Diagnose olive-green velvety scab spots on apple leaves",
        soil_params={"n": 65, "p": 35, "k": 50, "ph": 6.2},
    )

    mock_client.models.generate_content.assert_called_once()
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    prompt_sent = call_kwargs["contents"]
    for ds in SUPPORTED_DATASETS:
        assert ds in prompt_sent
    assert "N: 65.0" in prompt_sent
    assert result["used_live_api"] is True
    assert result["model"] == "gemini-3.5-flash-lite"
    assert result["mode"] == "text_diagnosis"
    assert result["is_five_point"] is True
    assert FivePointResponseFormatter.validate_five_point_format(result["response"])


def test_multimodal_and_text_model_fallback_on_503_and_429(monkeypatch: pytest.MonkeyPatch):
    """Verify 503 ServerError & 429 ClientError automatically step through GEMINI_MODEL_CHAIN with 0.5s backoff."""
    sleep_calls: list[float] = []
    monkeypatch.setattr(config_mod.time, "sleep", lambda secs: sleep_calls.append(secs))

    assert config_mod.DEFAULT_FALLBACK_BACKOFF_SECONDS == 0.5

    # 1. Multimodal image upload: 503 on 3.5-flash-lite -> succeeds on 3.1-flash-lite
    err_503 = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "message": "Model overloaded", "status": "UNAVAILABLE"}},
    )
    ok_vision = SimpleNamespace(
        text=(
            "1. **Diagnosis:** PlantVillage (Corn) — Gray Leaf Spot\n"
            "2. **Reason:** Cercospora zeae-maydis infection.\n"
            "3. **Chemical Solution:** Azoxystrobin + Propiconazole.\n"
            "4. **Organic Solution:** Neem oil 3-5 mL/L.\n"
            "5. **What to do next:** Scout weekly."
        )
    )
    vision_client = MagicMock()
    vision_client.models.generate_content.side_effect = [err_503, ok_vision]

    router = CropRouter(client=vision_client, model_name="gemini-3.5-flash-lite")
    img_res = router.route(query="Diagnose this corn leaf", image=_make_sample_image())

    assert img_res["used_live_api"] is True
    assert img_res["model"] == "gemini-3.1-flash-lite"
    assert sleep_calls == [0.5]
    tried_models = [c.kwargs["model"] for c in vision_client.models.generate_content.call_args_list]
    assert tried_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

    # 2. Text routing: 503 -> 429 -> succeeds on gemini-3.6-flash
    sleep_calls.clear()
    err_429 = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "message": "Rate limit exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    ok_text = SimpleNamespace(
        text=(
            "1. **Diagnosis:** FGVC8 (Apple) — Apple Scab\n"
            "2. **Reason:** Venturia inaequalis.\n"
            "3. **Chemical Solution:** Captan 50% WP.\n"
            "4. **Organic Solution:** Wettable sulfur.\n"
            "5. **What to do next:** Rake fallen leaves."
        )
    )
    text_client = MagicMock()
    text_client.models.generate_content.side_effect = [err_503, err_429, ok_text]

    text_router = CropRouter(client=text_client, model_name="gemini-3.5-flash-lite")
    text_res = text_router.route(query="Diagnose apple scab spots")

    assert text_res["used_live_api"] is True
    assert text_res["model"] == "gemini-3.6-flash"
    assert sleep_calls == [0.5, 0.5]
    tried_text_models = [c.kwargs["model"] for c in text_client.models.generate_content.call_args_list]
    assert tried_text_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"]


def test_router_logs_exact_error_and_falls_back_on_api_exception(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """Verify exhausting fallback chain or non-retryable errors logs exact error and triggers KB Fallback."""
    monkeypatch.setattr(config_mod.time, "sleep", lambda _: None)
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "message": "Service unavailable", "status": "UNAVAILABLE"}},
    )

    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")
    with caplog.at_level(logging.ERROR):
        result = router.route(
            query="Diagnose rectangular gray lesions on corn leaves",
            image=_make_sample_image(),
        )

    assert mock_client.models.generate_content.call_count == len(GEMINI_MODEL_CHAIN)
    assert result["used_live_api"] is False
    assert result["is_five_point"] is True
    assert "503 UNAVAILABLE" in (result["error"] or "")
    assert "503 UNAVAILABLE" in caplog.text


def test_router_handles_corrupt_image_upload_gracefully():
    """Verify invalid/corrupt image bytes do not crash ModularVisionPipeline or CropRouter."""
    router = CropRouter(client=MagicMock(), model_name="gemini-3.5-flash-lite")
    result = router.route(query="Check this file", image=b"%PDF-1.4-not-an-image")
    assert result["mode"] == "multimodal_diagnosis"
    assert result["used_live_api"] is False
    assert result["image_metadata"] is None
    assert result["error"] is not None
    assert result["is_five_point"] is True
    assert FivePointResponseFormatter.validate_five_point_format(result["response"])


def test_multi_turn_history_agronomic_prompt_and_emoji_stripping():
    """Verify recent chat history is sent as multi-turn Content, system prompt bans greetings, and emojis are stripped."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="🌱 Apply 45 kg/acre Urea (46% N) + 20 kg/acre MOP at 40 days after planting. 🌾"
    )

    history = [
        {"role": "user", "content": "40 days sugarance nutrition"},
        {"role": "assistant", "content": "At 40 days, sugarcane enters tillering and needs nitrogen and potash."},
    ]
    router = CropRouter(client=mock_client, model_name="gemini-3.5-flash-lite")
    result = router.route(
        query="tell me that nutrition i need to give now",
        soil_params={"n": 60, "p": 30, "k": 35, "ph": 6.6},
        history=history,
    )

    assert result["used_live_api"] is True
    assert result["mode"] == "agronomic_chat"
    assert "🌱" not in result["response"]
    assert "🌾" not in result["response"]
    assert "45 kg/acre Urea" in result["response"]

    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    contents = call_kwargs["contents"]
    assert isinstance(contents, list)
    assert len(contents) == 3  # 2 history turns + current follow-up turn
    assert contents[0].role == "user"
    assert "sugarance" in contents[0].parts[0].text
    assert contents[1].role == "model"
    assert contents[2].role == "user"
    assert "tell me that nutrition i need to give now" in contents[2].parts[0].text

    sys_inst = call_kwargs["config"].system_instruction
    assert "NEVER start your response with greetings" in sys_inst
    assert "Do NOT output any Unicode emojis" in sys_inst


def test_streamlit_ui_structure_and_clean_branding():
    """Verify interface/app.py syntax, wide layout, high-contrast chat CSS, and clean branding."""
    app_path = ROOT_DIR / "interface" / "app.py"
    source = app_path.read_text(encoding="utf-8")

    ast.parse(source)
    assert "Crop Intelligence System" in source
    assert 'layout="wide"' in source
    assert ".stImage img" in source
    assert "object-fit: cover" in source
    assert "border-radius: 24px" in source
    assert "#065f46" in source
    assert "#111827" in source
    assert "#10b981" in source
    assert "#6b7280" in source
    assert "opacity: 1 !important" in source
    assert "history=recent_history" in source
    for raw_emoji in ("🌽", "🍎", "🧪"):
        assert raw_emoji not in source, f"Raw emoji {raw_emoji} should not appear in UI buttons"
    assert "accept_file=True" in source
    assert 'st.popover("⋮"' in source
    assert "AI Agricultural Assistant" in source # CHANGED
    assert "API Fallback Details" in source
    assert "render_farm_backdrop" in source
    assert "render_farm_hero" in source
    assert "attach_parallax_controller" in source

    forbidden_terms = ("semester", "b.e. project", "lead ai/ml", "preetam", "student")
    lowered = source.lower()
    for term in forbidden_terms:
        assert term not in lowered, f"Forbidden branding term found in UI: {term}"


def test_motion_layer_encapsulation_assets_and_animations():
    """Verify dedicated motion_layer module, farm asset, breakpoints, and animations."""
    from interface.motion_layer import (
        DEFAULT_FARM_ASSET,
        build_motion_styles,
        load_farm_image_data_uri,
    )

    motion_path = ROOT_DIR / "interface" / "motion_layer.py"
    source = motion_path.read_text(encoding="utf-8")
    ast.parse(source)

    assert DEFAULT_FARM_ASSET.is_file(), "Missing interface/assets/farm_landscape.jpg asset"
    data_uri = load_farm_image_data_uri()
    assert data_uri.startswith("data:image/jpeg;base64,")

    css = build_motion_styles()
    for token in (
        ".cis-motion-root",
        ".cis-motion-backdrop",
        ".cis-motion-hero",
        "cis-motion-cloud-drift",
        "cis-motion-crop-sway-a",
        "cis-motion-crop-sway-b",
        "cis-motion-farmer-breathe",
        "cis-motion-tool-swing",
        "--cis-px-sky",
        "--cis-px-mid",
        "--cis-px-fg",
        "@media (max-width: 1024px)",
        "@media (max-width: 768px)",
        "prefers-reduced-motion",
    ):
        assert token in css, f"Missing expected motion token: {token}"

    # Verify motion styles do not override global element selectors or .stApp
    assert "body {" not in css and "html," not in css and ".stApp" not in css

    forbidden_terms = ("semester", "b.e. project", "lead ai/ml", "preetam", "student")
    lowered = source.lower()
    for term in forbidden_terms:
        assert term not in lowered, f"Forbidden branding term found in motion_layer: {term}"
