"""
Multimodal Vision Pipeline & 5-Point Response Formatter.

Zero local `.pt`/`.pth` weight bottlenecks: normalizes uploaded crop images in-memory
(max 1024x1024, optimized JPEG quality=85) and sends multimodal payloads through the
Google Gemini fallback chain (`gemini-3.5-flash-lite` primary), enforcing a strict
5-point diagnostic output format.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid # CHANGED

from google import genai
from google.genai import types
from PIL import Image, ImageOps

from src.config import (
    DEFAULT_FALLBACK_BACKOFF_SECONDS,
    DEFAULT_MODEL,
    GEMINI_MODEL_CHAIN,
    ROOT_DIR,
    _read_streamlit_secret,
    build_model_fallback_chain,
    build_multiturn_contents,
    generate_content_with_fallback,
    load_environment,
    resolve_gemini_api_key,
    resolve_gemini_model,
    strip_emojis,
)
from src.rag.kb_retriever import SUPPORTED_DATASETS

try:
    from mlops.tracker import log_inference_event
except Exception:  # noqa: BLE001
    def log_inference_event(*args: Any, **kwargs: Any) -> Dict[str, Any]:  # type: ignore[misc]
        return {}

logger = logging.getLogger(__name__)

REQUIRED_SECTIONS: Tuple[str, ...] = (
    "Diagnosis",
    "Reason",
    "Chemical Solution",
    "Organic Solution",
    "What to do next",
)


@dataclass(frozen=True)
class EncodedImage:
    """Normalized image payload ready for multimodal Gemini inference."""

    data: bytes
    mime_type: str
    width: int
    height: int
    sha256: str

    def to_genai_part(self) -> types.Part:
        """Convert normalized image bytes into a Google GenAI multimodal Part."""
        return types.Part.from_bytes(data=self.data, mime_type=self.mime_type)

    def metadata(self) -> Dict[str, Any]:
        """Return lightweight non-binary metadata for logging and UI badges."""
        return {
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "bytes": len(self.data),
            "sha256": self.sha256[:12],
        }


class MultimodalImageEncoder:
    """In-memory multimodal image encoder using Pillow (no local neural checkpoints)."""

    def __init__(self, max_dimension: int = 1024, jpeg_quality: int = 85):
        self.max_dimension = max_dimension
        self.jpeg_quality = jpeg_quality

    def encode(
        self,
        image_input: Union[Image.Image, bytes, bytearray, io.BytesIO, str, Path],
    ) -> EncodedImage:
        """Load, orient, resize, and JPEG-encode an input image cleanly."""
        if isinstance(image_input, Image.Image):
            img = image_input.copy()
        elif isinstance(image_input, (bytes, bytearray)):
            img = Image.open(io.BytesIO(bytes(image_input)))
        elif isinstance(image_input, (str, Path)):
            img = Image.open(Path(image_input))
        elif hasattr(image_input, "read"):
            raw = image_input.read()
            if hasattr(image_input, "seek"):
                image_input.seek(0)
            img = Image.open(io.BytesIO(raw))
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)!r}")

        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")

        width, height = img.size
        if max(width, height) > self.max_dimension:
            img.thumbnail((self.max_dimension, self.max_dimension), Image.Resampling.LANCZOS)
            width, height = img.size

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=self.jpeg_quality, optimize=True)
        encoded_bytes = buffer.getvalue()
        digest = hashlib.sha256(encoded_bytes).hexdigest()

        return EncodedImage(
            data=encoded_bytes,
            mime_type="image/jpeg",
            width=width,
            height=height,
            sha256=digest,
        )


class FivePointResponseFormatter:
    """Enforces the strict 5-point diagnostic output structure."""

    SECTION_ALIASES: Dict[str, Tuple[str, ...]] = {
        "Diagnosis": ("diagnosis", "condition", "identification", "disease"),
        "Reason": ("reason", "cause", "causes", "etiology", "why"),
        "Chemical Solution": ("chemical solution", "chemical control", "chemical treatment", "chemical"),
        "Organic Solution": ("organic solution", "organic control", "biological solution", "organic"),
        "What to do next": ("what to do next", "next steps", "action plan", "preventive measures", "next"),
    }

    @classmethod
    def format_from_dict(cls, sections: Dict[str, str]) -> str:
        """Render a canonical numbered 5-point markdown block from a dictionary."""
        lines: List[str] = []
        for idx, heading in enumerate(REQUIRED_SECTIONS, start=1):
            body = (sections.get(heading) or "").strip()
            if not body:
                body = "Consult local ICAR/IIHR extension guidelines for field verification."
            lines.append(f"{idx}. **{heading}:** {body}")
        return "\n\n".join(lines)

    @classmethod
    def _match_heading(cls, line: str) -> Optional[Tuple[str, str]]:
        """Detect if a line begins with one of the 5 required headings."""
        cleaned = re.sub(r"^[#*\-\s\d.)]+", "", line).strip()
        cleaned_no_md = re.sub(r"\*{1,2}|_{1,2}", "", cleaned).strip()
        lowered = cleaned_no_md.lower()

        for canonical, aliases in cls.SECTION_ALIASES.items():
            for alias in aliases:
                pattern = rf"^{re.escape(alias)}\s*(?:[:\-–—]\s*(.*))?$"
                match = re.match(pattern, lowered, flags=re.IGNORECASE)
                if match:
                    # Extract original-cased trailing text after separator
                    orig_match = re.match(
                        rf"^{re.escape(alias)}\s*(?:[:\-–—]\s*(.*))?$",
                        cleaned_no_md,
                        flags=re.IGNORECASE,
                    )
                    remainder = orig_match.group(1).strip() if orig_match and orig_match.group(1) else ""
                    return canonical, remainder
        return None

    @classmethod
    def enforce_five_point_format(
        cls,
        raw_text: str,
        fallback_context: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Normalize raw LLM or KB text into the strict 5-point output format."""
        raw_text = (raw_text or "").strip()
        parsed: Dict[str, str] = {key: "" for key in REQUIRED_SECTIONS}

        # 1. Try JSON payload if Gemini returned structured JSON
        if raw_text.startswith("{") and raw_text.endswith("}"):
            try:
                data = json.loads(raw_text)
                if isinstance(data, dict):
                    lower_map = {str(k).strip().lower(): str(v).strip() for k, v in data.items()}
                    for canonical, aliases in cls.SECTION_ALIASES.items():
                        for alias in aliases:
                            if alias in lower_map and lower_map[alias]:
                                parsed[canonical] = lower_map[alias]
                                break
                    if any(parsed.values()):
                        return cls._fill_and_render(parsed, raw_text, fallback_context)
            except json.JSONDecodeError:
                pass

        # 2. Parse line-by-line section headers
        current_section: Optional[str] = None
        buckets: Dict[str, List[str]] = {key: [] for key in REQUIRED_SECTIONS}

        for line in raw_text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            detected = cls._match_heading(stripped)
            if detected:
                current_section, remainder = detected
                if remainder:
                    buckets[current_section].append(remainder)
            elif current_section:
                buckets[current_section].append(stripped)

        for key in REQUIRED_SECTIONS:
            parsed[key] = " ".join(buckets[key]).strip()

        return cls._fill_and_render(parsed, raw_text, fallback_context)

    @classmethod
    def _fill_and_render(
        cls,
        parsed: Dict[str, str],
        raw_text: str,
        fallback_context: Optional[Dict[str, Any]],
    ) -> str:
        """Fill any missing sections from grounded fallback context and render."""
        ctx = fallback_context or {}
        defaults = {
            "Diagnosis": ctx.get("condition")
            or (raw_text[:240] if raw_text and not any(parsed.values()) else "Crop condition requires closer inspection."),
            "Reason": ctx.get("pathogen_or_cause")
            or "Environmental stress, nutrient imbalance, or foliar pathogen pressure may be contributing.",
            "Chemical Solution": ctx.get("chemical_solution")
            or "Apply a targeted, label-approved fungicide or pesticide only after confirming threshold levels.",
            "Organic Solution": ctx.get("organic_solution")
            or "Apply Neem oil (Azadirachtin 1500 ppm at 3–5 mL/L) or Trichoderma/Pseudomonas bio-agents.",
            "What to do next": ctx.get("next_steps")
            or "Capture a clear close-up photo in natural light, inspect neighboring plants, and monitor for 5–7 days.",
        }
        finalized = {key: (parsed.get(key) or defaults[key]).strip() for key in REQUIRED_SECTIONS}
        return cls.format_from_dict(finalized)

    @classmethod
    def validate_five_point_format(cls, formatted_text: str) -> bool:
        """Return True if all 5 required headings appear in strict order with content."""
        if not formatted_text:
            return False
        positions: List[int] = []
        for idx, heading in enumerate(REQUIRED_SECTIONS, start=1):
            pattern = re.compile(
                rf"(?im)^\s*{idx}\.\s+\*{{0,2}}{re.escape(heading)}\*{{0,2}}\s*:\s*\S+",
            )
            match = pattern.search(formatted_text)
            if not match:
                return False
            positions.append(match.start())
        return positions == sorted(positions)


class ModularVisionPipeline:
    """Multimodal Gemini vision pipeline grounded on the 5 supported taxonomies."""

    def __init__(
        self,
        client: Optional[genai.Client] = None,
        model_name: Optional[str] = None,
        encoder: Optional[MultimodalImageEncoder] = None,
        model_chain: Optional[Sequence[str]] = None,
        backoff_seconds: float = DEFAULT_FALLBACK_BACKOFF_SECONDS,
    ):
        self.model_name = resolve_gemini_model(model_name)
        self.model_chain = list(model_chain) if model_chain is not None else list(GEMINI_MODEL_CHAIN)
        self.backoff_seconds = backoff_seconds
        self.encoder = encoder or MultimodalImageEncoder()
        self._client = client

    def _get_client(self) -> Optional[genai.Client]:
        """Lazily construct a Gemini client from `.env` or Streamlit `st.secrets`."""
        if self._client is not None:
            return self._client
        api_key = resolve_gemini_api_key()
        if not api_key:
            logger.warning("GEMINI_API_KEY not found in environment or st.secrets.")
            return None
        self._client = genai.Client(api_key=api_key)
        return self._client

    def build_diagnosis_prompt(
        self,
        user_query: str,
        kb_context: str,
        soil_assessment: Dict[str, Any],
    ) -> str:
        """Build a concise, grounded prompt enforcing the 5-point output format."""
        taxonomies = ", ".join(SUPPORTED_DATASETS)
        soil_line = (
            f"Soil Profile -> N: {soil_assessment.get('n')} ({soil_assessment.get('n_status')}), "
            f"P: {soil_assessment.get('p')} ({soil_assessment.get('p_status')}), "
            f"K: {soil_assessment.get('k')} ({soil_assessment.get('k_status')}), "
            f"pH: {soil_assessment.get('ph')} ({soil_assessment.get('ph_status')})."
        )
        return (
            "You are the Crop Intelligence System multimodal agronomist.\n"
            f"Evaluate the plant image against these 5 reference taxonomies: {taxonomies}.\n"
            f"User request: {user_query or 'Diagnose this plant image.'}\n"
            f"{soil_line}\n\n"
            f"Grounded ICAR / IIHR / Dataset Reference Context:\n{kb_context}\n\n"
            "INSTRUCTIONS:\n"
            "- If the image is NOT a plant/crop, state that clearly under Diagnosis and explain how to retake.\n"
            "- Respond STRICTLY using the exact 5 numbered points below (no extra sections):\n"
            "1. **Diagnosis:** <crop, taxonomy match if applicable, and condition>\n"
            "2. **Reason:** <pathogen/pest/nutrient/environmental cause>\n"
            "3. **Chemical Solution:** <targeted synthetic treatment & safe dosage guidance>\n"
            "4. **Organic Solution:** <bio-control, botanical, and cultural solution>\n"
            "5. **What to do next:** <field scouting, sanitation, and preventive follow-up>"
        )

    def analyze(
        self,
        image_input: Union[Image.Image, bytes, bytearray, io.BytesIO, str, Path],
        user_query: str = "Diagnose this crop image.",
        kb_context: str = "",
        soil_assessment: Optional[Dict[str, Any]] = None,
        fallback_entry: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, Any]]] = None,
        request_id: Optional[str] = None, # CHANGED
        rag_retrieval_count: int = 0, # CHANGED
    ) -> Dict[str, Any]:
        """Encode image, invoke Gemini with fallback chain, and enforce 5-point output."""
        start_ts = time.perf_counter()
        resolved_request_id = str(request_id).strip() if request_id else str(uuid.uuid4()) # CHANGED
        try:
            encoded = self.encoder.encode(image_input)
        except Exception as exc:  # noqa: BLE001 - safely handle corrupt/non-image uploads
            error_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Image encoding failed in ModularVisionPipeline: %s", error_msg)
            fallback_text = FivePointResponseFormatter.enforce_five_point_format(
                "",
                fallback_context={
                    **(fallback_entry or {}),
                    "condition": (
                        "Uploaded file could not be decoded as a supported image "
                        "(PNG, JPG, JPEG, WEBP). Please upload a clear plant photograph."
                    ),
                },
            )
            try:
                log_inference_event(
                    model_version=self.model_name,
                    input_type="image",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    retry_count=0,
                    status="error",
                    error=error_msg,
                    request_id=resolved_request_id, # CHANGED
                    api_attempt_count=0, # CHANGED
                    fallback_count=0, # CHANGED
                    rag_retrieval_count=rag_retrieval_count, # CHANGED
                    primary_model=self.model_name, # CHANGED
                    models_tried=[], # CHANGED
                    attempt_details=[], # CHANGED
                    metadata={
                        "mode": "multimodal_diagnosis",
                        "response_chars": len(fallback_text),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
            return {
                "response": fallback_text,
                "image_metadata": None,
                "used_live_api": False,
                "model": self.model_name,
                "error": error_msg,
                "request_id": resolved_request_id, # CHANGED
            }

        soil_info = soil_assessment or {"n": 90, "p": 42, "k": 43, "ph": 6.5}
        prompt = self.build_diagnosis_prompt(user_query, kb_context, soil_info)
        candidates = build_model_fallback_chain(
            primary_model=self.model_name,
            model_chain=self.model_chain,
        )

        client = self._get_client()
        if client is None:
            fallback_text = FivePointResponseFormatter.enforce_five_point_format(
                "",
                fallback_context={
                    **(fallback_entry or {}),
                    "condition": (
                        "Live Gemini Vision API key is not configured; displaying grounded "
                        f"reference advisory ({(fallback_entry or {}).get('condition', 'General Crop Check')})."
                    ),
                },
            )
            try:
                log_inference_event(
                    model_version=self.model_name,
                    input_type="image",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    retry_count=0,
                    status="fallback",
                    error="GEMINI_API_KEY not configured",
                    request_id=resolved_request_id, # CHANGED
                    api_attempt_count=0, # CHANGED
                    fallback_count=1, # CHANGED
                    rag_retrieval_count=rag_retrieval_count, # CHANGED
                    primary_model=self.model_name, # CHANGED
                    models_tried=[], # CHANGED
                    attempt_details=[], # CHANGED
                    metadata={
                        "mode": "multimodal_diagnosis",
                        "image": encoded.metadata(),
                        "response_chars": len(fallback_text),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
            return {
                "response": fallback_text,
                "image_metadata": encoded.metadata(),
                "used_live_api": False,
                "model": self.model_name,
                "error": "GEMINI_API_KEY not configured",
                "request_id": resolved_request_id, # CHANGED
            }

        try:
            contents = build_multiturn_contents(
                current_prompt=prompt,
                history=history,
                image_part=encoded.to_genai_part(),
            )
            vision_system = (
                "You are an expert agricultural plant pathologist. Answer directly using the strict "
                "5-point format with concrete dosages (g/L, mL/L, kg/ha or kg/acre) and active soil NPK/pH context. "
                "Never start with greetings like 'Hello there!' and do not use Unicode emojis."
            )
            api_response, active_model, telemetry = generate_content_with_fallback( # CHANGED
                client=client,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    system_instruction=vision_system,
                ),
                primary_model=self.model_name,
                model_chain=self.model_chain,
                backoff_seconds=self.backoff_seconds,
                return_telemetry=True, # CHANGED
            )
            raw_text = strip_emojis(getattr(api_response, "text", None) or "")
            formatted = FivePointResponseFormatter.enforce_five_point_format(
                raw_text,
                fallback_context=fallback_entry,
            )
            retry_count = int(telemetry.get("retry_count", 0)) # CHANGED
            try:
                log_inference_event(
                    model_version=active_model,
                    input_type="image",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    retry_count=retry_count,
                    status="success",
                    request_id=resolved_request_id, # CHANGED
                    api_attempt_count=int(telemetry.get("api_attempt_count", 1)), # CHANGED
                    fallback_count=int(telemetry.get("fallback_count", 0)), # CHANGED
                    token_usage=telemetry.get("token_usage"), # CHANGED
                    rag_retrieval_count=rag_retrieval_count, # CHANGED
                    primary_model=telemetry.get("primary_model") or self.model_name, # CHANGED
                    models_tried=telemetry.get("models_tried") or [active_model], # CHANGED
                    attempt_details=telemetry.get("attempt_details") or [], # CHANGED
                    metadata={
                        "mode": "multimodal_diagnosis",
                        "image": encoded.metadata(),
                        "response_chars": len(formatted),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
            return {
                "response": formatted,
                "image_metadata": encoded.metadata(),
                "used_live_api": True,
                "model": active_model,
                "error": None,
                "request_id": resolved_request_id, # CHANGED
            }
        except Exception as exc:  # noqa: BLE001 - graceful resilience on network/API failures
            error_msg = f"{type(exc).__name__}: {exc}"
            err_telemetry = getattr(exc, "_cis_telemetry", None) or {} # CHANGED
            failed_attempts = int(err_telemetry.get("api_attempt_count", max(1, len(candidates)))) # CHANGED
            failed_retries = int(err_telemetry.get("retry_count", max(0, failed_attempts - 1))) # CHANGED
            failed_fallbacks = int(err_telemetry.get("fallback_count", max(0, failed_attempts - 1))) + 1 # CHANGED
            logger.exception(
                "Gemini Vision API call failed across fallback chain (primary=%s): %s",
                self.model_name,
                exc,
            )
            try:
                log_inference_event(
                    model_version=self.model_name,
                    input_type="image",
                    latency_ms=(time.perf_counter() - start_ts) * 1000.0,
                    retry_count=failed_retries, # CHANGED
                    status="error",
                    error=error_msg,
                    request_id=resolved_request_id, # CHANGED
                    api_attempt_count=failed_attempts, # CHANGED
                    fallback_count=failed_fallbacks, # CHANGED
                    rag_retrieval_count=rag_retrieval_count, # CHANGED
                    primary_model=err_telemetry.get("primary_model") or self.model_name, # CHANGED
                    models_tried=err_telemetry.get("models_tried") or [], # CHANGED
                    attempt_details=err_telemetry.get("attempt_details") or [], # CHANGED
                    metadata={
                        "mode": "multimodal_diagnosis",
                        "image": encoded.metadata(),
                    },
                )
            except Exception:  # noqa: BLE001
                pass
            formatted = FivePointResponseFormatter.enforce_five_point_format(
                "",
                fallback_context={
                    **(fallback_entry or {}),
                    "condition": (
                        f"Vision API call unavailable ({type(exc).__name__}); showing grounded "
                        f"ICAR/IIHR fallback advisory."
                    ),
                },
            )
            return {
                "response": formatted,
                "image_metadata": encoded.metadata(),
                "used_live_api": False,
                "model": self.model_name,
                "error": error_msg,
                "request_id": resolved_request_id, # CHANGED
            }
