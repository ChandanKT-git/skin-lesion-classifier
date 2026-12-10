"""Server-only Gemini provider with structured outputs and bounded image inputs."""
from __future__ import annotations

import asyncio
import io
from typing import Any, List, Optional, Sequence, Tuple

from PIL import Image
from pydantic import BaseModel

MAX_IMAGE_SIDE = 768
MAX_IMAGE_BYTES = 4_000_000


class BoardProviderError(Exception):
    def __init__(self, code: str, *, transient: bool = False):
        super().__init__(code)
        self.code = code
        self.transient = transient


def bounded_jpeg_bytes(image: Image.Image, max_side: int = MAX_IMAGE_SIDE, quality: int = 82) -> bytes:
    copy = image.convert("RGB")
    copy.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    copy.save(buffer, format="JPEG", quality=quality, optimize=True)
    data = buffer.getvalue()
    if len(data) > MAX_IMAGE_BYTES:
        raise BoardProviderError("image_too_large")
    return data


class GeminiBoardProvider:
    """Calls the stateless async Gemini API; no files are uploaded or retained by this app."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        max_output_tokens: int = 900,
    ):
        self.api_key = api_key
        self.model = model
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.max_output_tokens = max(64, int(max_output_tokens))

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model)

    async def generate(
        self,
        *,
        schema: type[BaseModel],
        system_instruction: str,
        prompt: str,
        images: Sequence[Tuple[bytes, str]] = (),
        temperature: float = 0.2,
    ) -> BaseModel:
        if not self.available:
            raise BoardProviderError("unavailable")
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise BoardProviderError("sdk_unavailable") from exc

        parts: List[Any] = [types.Part.from_text(text=prompt)]
        for data, mime_type in images:
            parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=temperature,
            max_output_tokens=self.max_output_tokens,
        )
        try:
            client = genai.Client(api_key=self.api_key)
            response = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=self.model,
                    contents=parts,
                    config=config,
                ),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise BoardProviderError("timeout", transient=True) from exc
        except Exception as exc:  # SDK surfaces transport/API failures in several types.
            message = str(exc)
            transient = any(marker in message for marker in ("429", "500", "502", "503", "504", "timeout"))
            raise BoardProviderError("provider_error", transient=transient) from exc

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        text = getattr(response, "text", None)
        if not text:
            raise BoardProviderError("empty_output")
        try:
            return schema.model_validate_json(text)
        except Exception as exc:
            raise BoardProviderError("invalid_output") from exc


DEFAULT_GEMINI_BOARD_MODEL = "gemini-2.5-flash"


def provider_from_env(settings: Optional[dict] = None, *, api_key: Optional[str] = None, model: Optional[str] = None) -> Optional[GeminiBoardProvider]:
    """Returns a provider when a server-side key is configured, defaulting the model if omitted."""
    ai_settings = (settings or {}).get("ai", {})
    import os

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    resolved_model = (model or os.getenv("GEMINI_MODEL") or ai_settings.get("model") or DEFAULT_GEMINI_BOARD_MODEL).strip()
    if not resolved_key or not resolved_model:
        return None
    return GeminiBoardProvider(
        api_key=resolved_key,
        model=resolved_model,
        timeout_seconds=float(ai_settings.get("call_timeout_seconds", 30.0)),
        max_output_tokens=int(ai_settings.get("max_output_tokens", 900)),
    )
