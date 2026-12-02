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
from typing import Any, Dict, List, Optional, Sequence, Union

from google import genai
from google.genai import types
from PIL import Image

from src.config import (
    DEFAULT_FALLBACK_BACKOFF_SECONDS,
    GEMINI_MODEL_CHAIN,
    generate_content_with_fallback,
    resolve_gemini_api_key,
    resolve_gemini_model,
)
from src.modular_vision.pipeline import (
    FivePointResponseFormatter,
    ModularVisionPipeline,
)
from src.rag.kb_retriever import SUPPORTED_DATASETS, KnowledgeBaseRetriever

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
    r"soil|npk|nitrogen|phosphorus|potassium|ph|fertiliz\w*|urea|dap|mop|"
    r"compost|manure|lime|gypsum|crop\w*|corn|maize|apple|cassava|rice|paddy|"
    r"tomato|chilli|pepper|mango|banana|wheat|icar|iihr|plantvillage|fgvc8|"
    r"nutrient\w*|deficien\w*|irrigation|harvest|sowing|seed\w*|organic|yield|"
    r"horticultur\w*|agronom\w*|plant\w*|leaf|leaves|foliage"
    r")\b",
    flags=re.IGNORECASE,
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
        """Construct a natural conversational prompt when no disease/image context is present."""
        taxonomies = ", ".join(SUPPORTED_DATASETS)
        return (
            "You are the friendly Crop Intelligence System agricultural assistant.\n"
            f"Supported reference taxonomies: {taxonomies}.\n"
            f"Current user Soil NPK/pH settings: N={soil_assessment['n']} kg/ha, "
            f"P={soil_assessment['p']} kg/ha, K={soil_assessment['k']} kg/ha, pH={soil_assessment['ph']}.\n\n"
            f"User Message: {query}\n\n"
            "Respond naturally, warmly, and concisely in plain conversation. "
            "Do NOT use a 5-point disease diagnosis template unless the user asks about a crop symptom or disease. "
            "When helpful, briefly mention they can upload a leaf photo via the `+` button, describe crop symptoms, "
            "or adjust Soil Health NPK/pH values in the top-right `⋮` menu."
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
            f"Soil Parameters -> N: {soil_assessment['n']} kg/ha ({soil_assessment['n_status']}), "
            f"P: {soil_assessment['p']} kg/ha ({soil_assessment['p_status']}), "
            f"K: {soil_assessment['k']} kg/ha ({soil_assessment['k_status']}), "
            f"pH: {soil_assessment['ph']} ({soil_assessment['ph_status']}).\n"
            f"Soil Notes: {' '.join(soil_assessment['recommendations'])}"
        )
        base = (
            "You are the Crop Intelligence System agricultural advisor.\n"
            f"Reference taxonomies: {taxonomies}.\n"
            f"{soil_summary}\n\n"
            f"ICAR / IIHR / Dataset Context:\n{kb_context}\n\n"
            f"Farmer Question: {query}\n\n"
        )
        if enforce_five_point:
            return base + (
                "Respond STRICTLY using the exact 5 numbered points below:\n"
                "1. **Diagnosis:** <identified condition/issue>\n"
                "2. **Reason:** <agronomic, pathogen, or nutrient cause>\n"
                "3. **Chemical Solution:** <targeted chemical control & safe dosage>\n"
                "4. **Organic Solution:** <organic, biological, and cultural management>\n"
                "5. **What to do next:** <monitoring, prevention, and follow-up>"
            )
        return base + (
            "Provide a clear, practical, science-backed agronomic answer grounded in the soil "
            "parameters and ICAR/IIHR context above."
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
    ) -> Dict[str, Any]:
        """
        Route a farmer query (with optional image and soil NPK/pH config) to Gemini.
        """
        clean_query = (query or "").strip()
        params = soil_params or {}
        soil_assessment = self.kb_retriever.get_soil_advisory(
            n=float(params.get("n", 90.0)),
            p=float(params.get("p", 42.0)),
            k=float(params.get("k", 43.0)),
            ph=float(params.get("ph", 6.5)),
        )

        # 1. Multimodal Image Path -> always strict 5-point diagnosis
        if image is not None:
            kb_query = clean_query or crop_hint or "crop leaf disease diagnosis"
            kb_matches = self.kb_retriever.retrieve(kb_query, crop_hint=crop_hint, top_k=3)
            kb_context = self.kb_retriever.format_context(kb_matches)
            vision_out = self.vision_pipeline.analyze(
                image_input=image,
                user_query=clean_query or "Diagnose this crop image and provide a 5-point advisory.",
                kb_context=kb_context,
                soil_assessment=soil_assessment,
                fallback_entry=kb_matches[0] if kb_matches else None,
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
            }

        # 2. Casual Greeting / App Help Path -> clean welcome without Corn fallback or 5-point template
        if self._is_greeting(clean_query):
            return {
                "response": self._build_greeting_response(),
                "mode": "greeting",
                "model": self.model_name,
                "taxonomies": list(SUPPORTED_DATASETS),
                "kb_matches": [],
                "soil_assessment": soil_assessment,
                "image_metadata": None,
                "used_live_api": False,
                "is_five_point": False,
                "error": None,
            }

        # 3. Text-Only Diagnosis, Agronomic Advisory, or General Conversational Query
        enforce_five_point = self._is_diagnosis_query(clean_query)
        is_agronomic = enforce_five_point or self._is_agronomic_query(clean_query)

        if enforce_five_point:
            kb_matches = self.kb_retriever.retrieve(
                clean_query,
                crop_hint=crop_hint,
                top_k=3,
                allow_default_fallback=True,
            )
        elif is_agronomic:
            kb_matches = self.kb_retriever.retrieve(
                clean_query,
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
            mode = "text_diagnosis" if enforce_five_point else "agronomic_chat"
        else:
            prompt = self._build_conversational_prompt(
                query=clean_query,
                soil_assessment=soil_assessment,
            )
            mode = "conversational_chat"

        client = self._get_client()
        used_live_api = False
        active_model = self.model_name
        error: Optional[str] = None
        response_text = ""

        if client is not None:
            try:
                api_response, active_model = generate_content_with_fallback(
                    client=client,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.25),
                    primary_model=self.model_name,
                    model_chain=self.model_chain,
                    backoff_seconds=self.backoff_seconds,
                )
                raw_text = (getattr(api_response, "text", None) or "").strip()
                response_text = (
                    FivePointResponseFormatter.enforce_five_point_format(
                        raw_text,
                        fallback_context=kb_matches[0] if kb_matches else None,
                    )
                    if enforce_five_point
                    else raw_text
                )
                used_live_api = True
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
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
        }
