"""
Direct Gemini API Orchestrator Router for Crop Intelligence System.

Routes text and multimodal image queries directly through Google GenAI with a
multi-model fallback chain (`gemini-3.5-flash-lite` primary) grounded with
ICAR/IIHR knowledge retrieval and soil NPK/pH telemetry — with zero local
`.pt`/`.pth` model weight dependencies.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union
import uuid # CHANGED

from google import genai
from google.genai import types
from PIL import Image

from src.config import (
    DEFAULT_FALLBACK_BACKOFF_SECONDS,
    GEMINI_MODEL_CHAIN,
    build_model_fallback_chain,
    build_multiturn_contents,
    generate_content_with_fallback,
    normalize_conversation_history,
    resolve_gemini_api_key,
    resolve_gemini_model,
    strip_emojis,
)
from src.modular_vision.pipeline import (
    FivePointResponseFormatter,
    ModularVisionPipeline,
)
from src.rag.kb_retriever import SUPPORTED_DATASETS, KnowledgeBaseRetriever

try:
    from mlops.tracker import log_inference_event
except Exception:  # noqa: BLE001
    def log_inference_event(*args: Any, **kwargs: Any) -> Dict[str, Any]:  # type: ignore[misc]
        return {}

logger = logging.getLogger(__name__)

DIAGNOSIS_KEYWORDS_RE = re.compile(
    r"\b("
    r"diagnos\w*|disease\w*|spot\w*|blight|rust|rot|wilt|mosaic|mildew|scab|"
    r"curl|yellow\w*|chlorosis|lesion\w*|pustule\w*|pest\w*|thrips|mite\w*|"
    r"armyworm|aphid\w*|whitefly|fung\w*|bacteri\w*|vir\w*|symptom\w*|infect\w*|"
    r"damage\w*|cure|treat\w*|spray|necrosis|anthracnose|sigatoka|canker|"
    r"hopper|stunt\w*|mottling|streak\w*"
    r")\b",
    flags=re.IGNORECASE,
)

AGRONOMIC_KEYWORDS_RE = re.compile(
    r"\b("
    r"soil|npk|nitrogen|phosphorus|potassium|ph|fertiliz\w*|urea|dap|mop|ssp|"
    r"compost|manure|lime|gypsum|crop\w*|corn|maize|apple|cassava|rice|paddy|"
    r"tomato|chilli|pepper|mango|banana|wheat|sugarcane|sugarance|cotton|soybean|"
    r"potato|onion|icar|iihr|plantvillage|fgvc8|nutrient\w*|nutrition\w*|"
    r"deficien\w*|irrigation|harvest|sowing|seed\w*|organic|yield|horticultur\w*|"
    r"agronom\w*|plant\w*|leaf|leaves|foliage|dose|dosage|micronutrient\w*|"
    r"zinc|boron|iron|magnesium|calcium|sulphur|sulfur|potash|foliar|acre|"
    r"hectare|basal|top.?dress\w*|growth|stage"
    r")\b",
    flags=re.IGNORECASE,
)

AGRONOMIC_SYSTEM_INSTRUCTION = (
    "You are the Crop Intelligence System agricultural advisor grounded in PlantVillage (Corn), "
    "FGVC8 (Apple), Cassava Leaf Disease, ICAR Research, and IIHR Advisory.\n"
    "RULES:\n"
    "- NEVER start your response with greetings or filler such as 'Hello!', 'Hello there!', 'Hi!', "
    "or 'I am your Crop Intelligence System assistant'. Answer the farmer's question directly from the first word.\n"
    "- Read the full conversation history carefully so follow-up questions keep context of the active crop, "
    "growth stage (e.g., days after planting), symptoms, and prior advice.\n"
    "- Ground every recommendation in the user's active Soil Health NPK and pH telemetry (N, P, K in kg/ha and pH).\n"
    "- Provide concrete, actionable agronomic guidance: exact fertilizer/nutrient formulations "
    "(e.g., Urea, DAP, SSP, MOP, ZnSO4, Boron), specific dosages per acre and/or per hectare "
    "(kg/acre, kg/ha, g/L, mL/L), application timing/split schedule, and ICAR/IIHR best practices.\n"
    "- Do NOT output any Unicode emojis anywhere in your response; use plain text and standard Markdown formatting only."
)

CONVERSATIONAL_SYSTEM_INSTRUCTION = (
    "You are the Crop Intelligence System agricultural assistant.\n"
    "Respond directly and concisely without repetitive greetings such as 'Hello there!'.\n"
    "Use prior conversation turns to maintain context. When helpful, briefly mention uploading a leaf photo "
    "with the `+` button, describing crop symptoms, or adjusting Soil Health NPK/pH in the top-right menu.\n"
    "Do NOT output any Unicode emojis anywhere in your response; use plain text and standard Markdown formatting only."
)

GREETING_PHRASE_RE = re.compile(
    r"^(?:"
    r"(?:hi+|hello+|helo+|hey+|namaste|namaskara|vanakkam|hola|howdy|greetings|yo|gm|"
    r"good\s+(?:morning|afternoon|evening|day))"
    r"(?:\s+(?:there|all|everyone|friend|bot|ai|assistant))?"
    r"(?:[\s,!?.~]*|(?:[\s,!?.]+(?:how\s+are\s+you(?:\s+doing)?|what'?s\s+up|whats\s+up|can\s+you\s+help(?:\s+me)?|help\s+me)[\s,!?.~]*))?"
    r"|"
    r"(?:how\s+are\s+you(?:\s+doing)?|what'?s\s+up|whats\s+up|sup|who\s+are\s+you|"
    r"what\s+are\s+you|what\s+can\s+you\s+do|how\s+do\s+you\s+work|how\s+does\s+this\s+work|"
    r"how\s+to\s+use(?:\s+this)?|help(?:\s+me)?|start|thanks|thank\s+you|ok|okay|cool|great|nice|bye|goodbye)[\s,!?.~]*"
    r")$",
    flags=re.IGNORECASE,
)

APP_HELP_RE = re.compile(
    r"^(?:how\s+(?:do\s+i|can\s+i|to)\s+(?:upload|attach|send|enter|set|adjust|change|use)\b|"
    r"where\s+(?:do\s+i|can\s+i|to)\s+(?:upload|attach|enter|set|adjust|change)\b)",
    flags=re.IGNORECASE,
)


class CropRouter:
    """Autonomous router dispatching queries to Gemini fallback chain + ICAR/IIHR KB."""

    def __init__(
        self,
        client: Optional[genai.Client] = None,
        model_name: Optional[str] = None,
        kb_retriever: Optional[KnowledgeBaseRetriever] = None,
        vision_pipeline: Optional[ModularVisionPipeline] = None,
        model_chain: Optional[Sequence[str]] = None,
        backoff_seconds: float = DEFAULT_FALLBACK_BACKOFF_SECONDS,
    ):
        self.model_name = resolve_gemini_model(model_name)
        self.model_chain = list(model_chain) if model_chain is not None else list(GEMINI_MODEL_CHAIN)
        self.backoff_seconds = backoff_seconds
        self._client = client
        self.kb_retriever = kb_retriever or KnowledgeBaseRetriever()
        self.vision_pipeline = vision_pipeline or ModularVisionPipeline(
            client=client,
            model_name=self.model_name,
            model_chain=self.model_chain,
            backoff_seconds=self.backoff_seconds,
        )

    def _get_client(self) -> Optional[genai.Client]:
        """Lazily initialize Gemini API client from `.env` or Streamlit `st.secrets`."""
        if self._client is not None:
            return self._client
        api_key = resolve_gemini_api_key()
        if not api_key:
            logger.warning("GEMINI_API_KEY not found in environment or st.secrets.")
            return None
        self._client = genai.Client(api_key=api_key)
        return self._client

    @staticmethod
    def _is_diagnosis_query(text: str) -> bool:
        """Detect whether a text-only query asks for plant disease/pest diagnosis."""
        return bool(DIAGNOSIS_KEYWORDS_RE.search(text or ""))

    @staticmethod
    def _is_agronomic_query(text: str) -> bool:
        """Detect whether a query references crops, soil health, or agronomic datasets."""
        return bool(AGRONOMIC_KEYWORDS_RE.search(text or ""))

    @classmethod
    def _is_greeting(cls, text: str) -> bool:
        """Detect casual greetings, small-talk, or app-usage questions without symptoms."""
        cleaned = (text or "").strip()
        if not cleaned:
            return True
        if cls._is_diagnosis_query(cleaned):
            return False
        # Strip common emoji/symbol suffixes for greeting detection
        ascii_trimmed = re.sub(r"[^\w\s,'?!.~-]", "", cleaned).strip()
        if GREETING_PHRASE_RE.match(cleaned) or (ascii_trimmed and GREETING_PHRASE_RE.match(ascii_trimmed)):
            return True
        if APP_HELP_RE.match(cleaned):
            return True
        return False

    @staticmethod
    def _build_greeting_response() -> str:
        """Return a warm, clear onboarding message without any hardcoded crop fallback."""
        return (
            "Hello! Welcome to the **Crop Intelligence System** — your AI agricultural advisor "
            "grounded in PlantVillage (Corn), FGVC8 (Apple), Cassava Leaf Disease, ICAR Research, "
            "and IIHR Advisory.\n\n"
            "Here is how you can get started:\n"
            "- **Upload a Leaf Photo:** Click the **`+`** button in the chat bar below (or drag and drop an image) "
            "for an instant 5-point disease diagnosis and treatment plan.\n"
            "- **Describe Crop Symptoms:** Tell me your crop and what you observe "
            "(for example, *\"rectangular gray lesions on corn leaves\"* or *\"apple leaf scab spots\"*).\n"
            "- **Adjust Soil Health (NPK & pH):** Open the **`⋮`** menu in the top-right corner to update your "
            "Nitrogen (N), Phosphorus (P), Potassium (K), and Soil pH values for tailored soil and fertilizer guidance.\n\n"
            "How can I help your crop today?"
        )

    @staticmethod
    def _build_conversational_prompt(query: str, soil_assessment: Dict[str, Any]) -> str:
        """Construct a concise conversational prompt when no disease/image context is present."""
        taxonomies = ", ".join(SUPPORTED_DATASETS)
        return (
            f"Supported reference taxonomies: {taxonomies}.\n"
            f"Current user Soil NPK/pH settings: N={soil_assessment['n']} kg/ha, "
            f"P={soil_assessment['p']} kg/ha, K={soil_assessment['k']} kg/ha, pH={soil_assessment['ph']}.\n\n"
            f"User Message: {query}\n\n"
            "Answer directly and concisely without starting with 'Hello there!' or repeating an introduction. "
            "Do NOT use a 5-point disease diagnosis template unless the user asks about a crop symptom or disease."
        )

    def _build_text_prompt(
        self,
        query: str,
        kb_context: str,
        soil_assessment: Dict[str, Any],
        enforce_five_point: bool,
    ) -> str:
        """Construct grounded agronomic prompt for text-only Gemini routing."""
        taxonomies = ", ".join(SUPPORTED_DATASETS)
        soil_summary = (
            f"Active Soil Health -> N: {soil_assessment['n']} kg/ha ({soil_assessment['n_status']}), "
            f"P: {soil_assessment['p']} kg/ha ({soil_assessment['p_status']}), "
            f"K: {soil_assessment['k']} kg/ha ({soil_assessment['k_status']}), "
            f"pH: {soil_assessment['ph']} ({soil_assessment['ph_status']}).\n"
            f"Soil Notes: {' '.join(soil_assessment['recommendations'])}"
        )
        base = (
            f"Reference taxonomies: {taxonomies}.\n"
            f"{soil_summary}\n\n"
            f"ICAR / IIHR / Dataset Context:\n{kb_context}\n\n"
            f"Farmer Question: {query}\n\n"
        )
        if enforce_five_point:
            return base + (
                "Respond directly (no greeting) and STRICTLY using the exact 5 numbered points below:\n"
                "1. **Diagnosis:** <identified condition/issue>\n"
                "2. **Reason:** <agronomic, pathogen, or nutrient cause>\n"
                "3. **Chemical Solution:** <targeted chemical control & safe dosage>\n"
                "4. **Organic Solution:** <organic, biological, and cultural management>\n"
                "5. **What to do next:** <monitoring, prevention, and follow-up>"
            )
        return base + (
            "Answer directly (do NOT open with 'Hello!' or 'Hello there!'). Provide concrete, "
            "stage-specific fertilizer/NPK recommendations, exact dosages per acre and/or hectare, "
            "and ICAR/IIHR best practices tailored to the active crop and Soil Health NPK/pH values above."
        )

    def _offline_text_fallback(
        self,
        query: str,
        kb_matches: List[Dict[str, Any]],
        soil_assessment: Dict[str, Any],
        enforce_five_point: bool,
        is_agronomic: bool,
    ) -> str:
        """Produce a clean grounded response when the Gemini API key is unavailable or fails."""
        top_entry = kb_matches[0] if kb_matches else {}
        if enforce_five_point:
            return FivePointResponseFormatter.enforce_five_point_format(
                "",
                fallback_context=top_entry,
            )

        if not is_agronomic:
            return self._build_greeting_response()

        soil_notes = " ".join(soil_assessment.get("recommendations", []))
        lines = [
            f"**Soil Summary (N={soil_assessment['n']}, P={soil_assessment['p']}, "
            f"K={soil_assessment['k']}, pH={soil_assessment['ph']}):** {soil_notes}"
        ]
        if top_entry:
            lines.append(
                f"\n**{top_entry['dataset']} — {top_entry['condition']} ({top_entry['crop']}):**\n"
                f"- **Cause:** {top_entry['pathogen_or_cause']}\n"
                f"- **Organic Guidance:** {top_entry['organic_solution']}\n"
                f"- **Next Steps:** {top_entry['next_steps']}"
            )
        else:
            lines.append(
                "\nShare specific crop symptoms or upload a leaf photo via the **`+`** button for a "
                "targeted 5-point diagnosis across PlantVillage, FGVC8, Cassava, ICAR, and IIHR."
            )
        return "\n".join(lines)

    def route(
        self,
        query: str = "",
        image: Optional[Union[Image.Image, bytes, bytearray, str, Path]] = None,
        soil_params: Optional[Dict[str, float]] = None,
        crop_hint: Optional[str] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Route a farmer query (with optional image, soil NPK/pH config, and history) to Gemini.
        """
        request_id = str(uuid.uuid4()) # CHANGED
        clean_query = (query or "").strip()
        normalized_history = normalize_conversation_history(history, max_turns=6)
        recent_user_context = " ".join(
            msg["content"] for msg in normalized_history if msg["role"] == "user"
        )[-600:]
        params = soil_params or {}
        soil_assessment = self.kb_retriever.get_soil_advisory(
            n=float(params.get("n", 90.0)),
            p=float(params.get("p", 42.0)),
            k=float(params.get("k", 43.0)),
            ph=float(params.get("ph", 6.5)),
        )

        # 1. Multimodal Image Path -> always strict 5-point diagnosis
        if image is not None:
            kb_query = clean_query or crop_hint or recent_user_context or "crop leaf disease diagnosis"
            kb_matches = self.kb_retriever.retrieve(kb_query, crop_hint=crop_hint, top_k=3)
            kb_context = self.kb_retriever.format_context(kb_matches)
            vision_out = self.vision_pipeline.analyze(
                image_input=image,
                user_query=clean_query or "Diagnose this crop image and provide a 5-point advisory.",
                kb_context=kb_context,
                soil_assessment=soil_assessment,
                fallback_entry=kb_matches[0] if kb_matches else None,
                history=normalized_history,
                request_id=request_id, # CHANGED
                rag_retrieval_count=len(kb_matches), # CHANGED
            )
            response_text = vision_out["response"]
            return {
                "response": response_text,
                "mode": "multimodal_diagnosis",
                "model": vision_out["model"],
                "taxonomies": list(SUPPORTED_DATASETS),
                "kb_matches": kb_matches,
                "soil_assessment": soil_assessment,
                "image_metadata": vision_out["image_metadata"],
                "used_live_api": vision_out["used_live_api"],
                "is_five_point": FivePointResponseFormatter.validate_five_point_format(response_text),
                "error": vision_out.get("error"),
                "request_id": request_id, # CHANGED
            }

        # 2. Casual Greeting / App Help Path -> clean welcome + MLflow chat tracking
        if self._is_greeting(clean_query):
            greet_start = time.perf_counter()
            greeting_text = self._build_greeting_response()
            try:
                log_inference_event(
                    model_version="local-router",
                    input_type="chat",
                    latency_ms=(time.perf_counter() - greet_start) * 1000.0,
                    retry_count=0,
                    status="success",
                    error=None,
                    request_id=request_id, # CHANGED
                    api_attempt_count=0, # CHANGED
                    fallback_count=0, # CHANGED
                    rag_retrieval_count=0, # CHANGED
                    primary_model=self.model_name, # CHANGED
                    models_tried=[], # CHANGED
                    attempt_details=[], # CHANGED
                    metadata={
                        "mode": "greeting",
                        "kb_matches": 0,
                        "response_chars": len(greeting_text),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
            return {
                "response": greeting_text,
                "mode": "greeting",
                "model": self.model_name,
                "taxonomies": list(SUPPORTED_DATASETS),
                "kb_matches": [],
                "soil_assessment": soil_assessment,
                "image_metadata": None,
                "used_live_api": False,
                "is_five_point": False,
                "error": None,
                "request_id": request_id, # CHANGED
            }

        # 3. Text-Only Diagnosis, Agronomic Advisory, or General Conversational Query
        enforce_five_point = self._is_diagnosis_query(clean_query)
        has_agronomic_history = bool(recent_user_context) and (
            self._is_agronomic_query(recent_user_context)
            or self._is_diagnosis_query(recent_user_context)
        )
        is_agronomic = enforce_five_point or self._is_agronomic_query(clean_query) or has_agronomic_history
        retrieval_query = f"{recent_user_context} {clean_query}".strip() if has_agronomic_history else clean_query

        if enforce_five_point:
            kb_matches = self.kb_retriever.retrieve(
                retrieval_query,
                crop_hint=crop_hint,
                top_k=3,
                allow_default_fallback=True,
            )
        elif is_agronomic:
            kb_matches = self.kb_retriever.retrieve(
                retrieval_query,
                crop_hint=crop_hint,
                top_k=3,
                allow_default_fallback=False,
            )
        else:
            kb_matches = []

        kb_context = self.kb_retriever.format_context(kb_matches)
        if is_agronomic:
            prompt = self._build_text_prompt(
                query=clean_query,
                kb_context=kb_context,
                soil_assessment=soil_assessment,
                enforce_five_point=enforce_five_point,
            )
            system_instruction = AGRONOMIC_SYSTEM_INSTRUCTION
            mode = "text_diagnosis" if enforce_five_point else "agronomic_chat"
        else:
            prompt = self._build_conversational_prompt(
                query=clean_query,
                soil_assessment=soil_assessment,
            )
            system_instruction = CONVERSATIONAL_SYSTEM_INSTRUCTION
            mode = "conversational_chat"

        client = self._get_client()
        used_live_api = False
        active_model = self.model_name
        error: Optional[str] = None
        response_text = ""
        candidates = build_model_fallback_chain(
            primary_model=self.model_name,
            model_chain=self.model_chain,
        )
        retry_count = 0
        api_attempt_count = 0 # CHANGED
        fallback_count = 0 # CHANGED
        token_usage: Optional[Dict[str, Optional[int]]] = None # CHANGED
        primary_model_used = candidates[0] if candidates else self.model_name # CHANGED
        models_tried: List[str] = [] # CHANGED
        attempt_details: List[Dict[str, Any]] = [] # CHANGED
        start_ts = time.perf_counter()

        if client is not None:
            try:
                contents = build_multiturn_contents(
                    current_prompt=prompt,
                    history=normalized_history,
                )
                api_response, active_model, telemetry = generate_content_with_fallback( # CHANGED
                    client=client,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=0.25,
                        system_instruction=system_instruction,
                    ),
                    primary_model=self.model_name,
                    model_chain=self.model_chain,
                    backoff_seconds=self.backoff_seconds,
                    return_telemetry=True, # CHANGED
                )
                raw_text = strip_emojis(getattr(api_response, "text", None) or "")
                response_text = (
                    FivePointResponseFormatter.enforce_five_point_format(
                        raw_text,
                        fallback_context=kb_matches[0] if kb_matches else None,
                    )
                    if enforce_five_point
                    else raw_text
                )
                used_live_api = True
                api_attempt_count = int(telemetry.get("api_attempt_count", 1)) # CHANGED
                retry_count = int(telemetry.get("retry_count", 0)) # CHANGED
                fallback_count = int(telemetry.get("fallback_count", 0)) # CHANGED
                token_usage = telemetry.get("token_usage") # CHANGED
                primary_model_used = telemetry.get("primary_model") or primary_model_used # CHANGED
                models_tried = list(telemetry.get("models_tried") or [active_model]) # CHANGED
                attempt_details = list(telemetry.get("attempt_details") or []) # CHANGED
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                err_telemetry = getattr(exc, "_cis_telemetry", None) or {} # CHANGED
                api_attempt_count = int(err_telemetry.get("api_attempt_count", max(1, len(candidates)))) # CHANGED
                retry_count = int(err_telemetry.get("retry_count", max(0, api_attempt_count - 1))) # CHANGED
                fallback_count = int(err_telemetry.get("fallback_count", max(0, api_attempt_count - 1))) + 1 # CHANGED
                primary_model_used = err_telemetry.get("primary_model") or primary_model_used # CHANGED
                models_tried = list(err_telemetry.get("models_tried") or []) # CHANGED
                attempt_details = list(err_telemetry.get("attempt_details") or []) # CHANGED
                logger.exception(
                    "Gemini API call failed across fallback chain in CropRouter (primary=%s, mode=%s): %s",
                    self.model_name,
                    mode,
                    exc,
                )

        if not response_text:
            response_text = self._offline_text_fallback(
                query=clean_query,
                kb_matches=kb_matches,
                soil_assessment=soil_assessment,
                enforce_five_point=enforce_five_point,
                is_agronomic=is_agronomic,
            )
            if error is None and client is None:
                error = "GEMINI_API_KEY not configured"
                fallback_count = 1 # CHANGED

        event_input_type = "RAG" if is_agronomic else "chat"
        kb_datasets = ", ".join(
            dict.fromkeys(m["dataset"] for m in kb_matches if m.get("dataset"))
        )
        try:
            log_inference_event(
                model_version=active_model,
                input_type=event_input_type,
                latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                retry_count=retry_count,
                status="success" if used_live_api else ("error" if error != "GEMINI_API_KEY not configured" else "fallback"),
                error=error,
                request_id=request_id, # CHANGED
                api_attempt_count=api_attempt_count, # CHANGED
                fallback_count=fallback_count, # CHANGED
                token_usage=token_usage, # CHANGED
                rag_retrieval_count=len(kb_matches), # CHANGED
                primary_model=primary_model_used, # CHANGED
                models_tried=models_tried, # CHANGED
                attempt_details=attempt_details, # CHANGED
                metadata={
                    "mode": mode,
                    "kb_matches": len(kb_matches),
                    "kb_datasets": kb_datasets,
                    "response_chars": len(response_text),
                },
            )
        except Exception:  # noqa: BLE001
            pass

        return {
            "response": response_text,
            "mode": mode,
            "model": active_model,
            "taxonomies": list(SUPPORTED_DATASETS),
            "kb_matches": kb_matches,
            "soil_assessment": soil_assessment,
            "image_metadata": None,
            "used_live_api": used_live_api,
            "is_five_point": (
                FivePointResponseFormatter.validate_five_point_format(response_text)
                if enforce_five_point
                else False
            ),
            "error": error,
            "request_id": request_id, # CHANGED
        }
