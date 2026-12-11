"""Server-only Gemini provider with structured outputs and bounded image inputs."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from typing import Any, List, Optional, Sequence, Tuple
from urllib import error as url_error, request as url_request

logger = logging.getLogger(__name__)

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
            logger.warning("GeminiBoardProvider call failed (model=%s): %s", self.model, message)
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


DEFAULT_GEMINI_BOARD_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_BOARD_MODEL = "qwen/qwen3.8-27b"
DEFAULT_OPENROUTER_BOARD_MODEL = "google/gemma-4-26b-a4b-it:free"
DEFAULT_OPENAI_BOARD_MODEL = "gpt-5-nano"


class OpenAICompatibleBoardProvider:
    """Stateless async OpenAI-compatible multimodal provider (Groq, OpenRouter, OpenAI) using JSON mode."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        endpoint: str,
        provider_label: str = "OpenAI-compatible",
        extra_headers: Optional[dict[str, str]] = None,
        timeout_seconds: float = 30.0,
        max_output_tokens: int = 900,
    ):
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.provider_label = provider_label
        self.extra_headers = dict(extra_headers or {})
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.max_output_tokens = max(64, int(max_output_tokens))

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.model)

    def _post_sync(self, payload: dict) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "DermaAI/1.0",
            **self.extra_headers,
        }
        req = url_request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with url_request.urlopen(req, timeout=self.timeout_seconds) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if not choices:
            raise BoardProviderError("empty_output")
        content = (choices[0].get("message") or {}).get("content") or ""
        if isinstance(content, list):
            content = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        return str(content).strip()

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
        schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        user_content: List[Any] = [
            {
                "type": "text",
                "text": (
                    f"{prompt}\n\n"
                    f"Return ONLY valid JSON matching this JSON Schema (no markdown fences):\n{schema_json}"
                ),
            }
        ]
        for data, mime_type in images:
            b64 = base64.b64encode(data).decode("ascii")
            user_content.append({"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}})
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
            "temperature": temperature,
            "max_tokens": self.max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            raw_text = await asyncio.wait_for(
                asyncio.to_thread(self._post_sync, payload),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise BoardProviderError("timeout", transient=True) from exc
        except url_error.HTTPError as exc:
            logger.warning("%s HTTP %s (model=%s)", self.provider_label, exc.code, self.model)
            raise BoardProviderError("provider_error", transient=exc.code in (429, 500, 502, 503, 504)) from exc
        except Exception as exc:
            logger.warning("%s call failed (model=%s): %s", self.provider_label, self.model, exc)
            raise BoardProviderError("provider_error", transient=False) from exc

        if not raw_text:
            raise BoardProviderError("empty_output")
        if raw_text.startswith("```"):
            start = raw_text.find("{")
            end = raw_text.rfind("}")
            if start != -1 and end > start:
                raw_text = raw_text[start : end + 1]
        try:
            return schema.model_validate_json(raw_text)
        except Exception as exc:
            raise BoardProviderError("invalid_output") from exc


class GroqBoardProvider(OpenAICompatibleBoardProvider):
    """Stateless async Groq multimodal provider using OpenAI-compatible JSON mode."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_GROQ_BOARD_MODEL,
        timeout_seconds: float = 30.0,
        max_output_tokens: int = 900,
    ):
        super().__init__(
            api_key=api_key,
            model=model,
            endpoint="https://api.groq.com/openai/v1/chat/completions",
            provider_label="GroqBoardProvider",
            timeout_seconds=timeout_seconds,
            max_output_tokens=max_output_tokens,
        )


class FallbackChainBoardProvider:
    """Tries configured board providers in priority order when one fails (e.g. 429/503/timeout)."""

    def __init__(self, providers: Sequence[Any]):
        self.providers = list(providers)
        self.model = getattr(self.providers[0], "model", "") if self.providers else ""

    @property
    def available(self) -> bool:
        return any(getattr(p, "available", False) for p in self.providers)

    async def generate(
        self,
        *,
        schema: type[BaseModel],
        system_instruction: str,
        prompt: str,
        images: Sequence[Tuple[bytes, str]] = (),
        temperature: float = 0.2,
    ) -> BaseModel:
        last_exc: Optional[Exception] = None
        for idx, provider in enumerate(self.providers):
            try:
                res = await provider.generate(
                    schema=schema,
                    system_instruction=system_instruction,
                    prompt=prompt,
                    images=images,
                    temperature=temperature,
                )
                self.model = getattr(provider, "model", self.model)
                return res
            except BoardProviderError as exc:
                last_exc = exc
                if idx + 1 < len(self.providers):
                    nxt = self.providers[idx + 1]
                    logger.warning(
                        "Board provider %s (%s) failed (%s); falling back to %s (%s).",
                        type(provider).__name__,
                        getattr(provider, "model", ""),
                        exc.code,
                        type(nxt).__name__,
                        getattr(nxt, "model", ""),
                    )
        assert last_exc is not None
        raise last_exc


def provider_from_env(
    settings: Optional[dict] = None,
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
) -> Optional[Any]:
    """Returns a board provider (or fallback chain: Groq -> OpenRouter -> Gemini -> OpenAI)."""
    ai_settings = (settings or {}).get("ai", {})
    import os

    timeout_s = float(ai_settings.get("call_timeout_seconds", 30.0))
    max_tokens = int(ai_settings.get("max_output_tokens", 900))
    requested = (os.getenv("DERMAAI_BOARD_PROVIDER") or "").strip().lower()

    groq_key = (api_key if requested == "groq" else None) or os.getenv("GROQ_API_KEY", "").strip()
    openrouter_key = (api_key if requested == "openrouter" else None) or os.getenv("OPENROUTER_API_KEY", "").strip()
    gemini_key = (api_key if requested in ("", "gemini") else None) or os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = (api_key if requested == "openai" else None) or os.getenv("OPENAI_API_KEY", "").strip()

    def _make_groq() -> GroqBoardProvider:
        resolved = (model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_BOARD_MODEL).strip()
        return GroqBoardProvider(api_key=groq_key, model=resolved, timeout_seconds=timeout_s, max_output_tokens=max_tokens)

    def _make_openrouter() -> OpenAICompatibleBoardProvider:
        resolved = (model or os.getenv("OPENROUTER_MODEL") or DEFAULT_OPENROUTER_BOARD_MODEL).strip()
        return OpenAICompatibleBoardProvider(
            api_key=openrouter_key,
            model=resolved,
            endpoint="https://openrouter.ai/api/v1/chat/completions",
            provider_label="OpenRouterBoardProvider",
            extra_headers={
                "HTTP-Referer": os.getenv("DERMAAI_SITE_ADDRESS", "https://dermaai.local"),
                "X-Title": "DermaAI Clinical Workstation",
            },
            timeout_seconds=timeout_s,
            max_output_tokens=max_tokens,
        )

    def _make_gemini() -> GeminiBoardProvider:
        resolved = (model or os.getenv("GEMINI_MODEL") or ai_settings.get("model") or DEFAULT_GEMINI_BOARD_MODEL).strip()
        return GeminiBoardProvider(api_key=gemini_key, model=resolved, timeout_seconds=timeout_s, max_output_tokens=max_tokens)

    def _make_openai() -> OpenAICompatibleBoardProvider:
        resolved = (model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_BOARD_MODEL).strip()
        return OpenAICompatibleBoardProvider(
            api_key=openai_key,
            model=resolved,
            endpoint="https://api.openai.com/v1/chat/completions",
            provider_label="OpenAIBoardProvider",
            timeout_seconds=timeout_s,
            max_output_tokens=max_tokens,
        )

    if requested == "groq" and groq_key:
        return _make_groq()
    if requested == "openrouter" and openrouter_key:
        return _make_openrouter()
    if requested == "gemini" and gemini_key:
        return _make_gemini()
    if requested == "openai" and openai_key:
        return _make_openai()

    chain: List[Any] = []
    if groq_key:
        chain.append(_make_groq())
    if openrouter_key:
        chain.append(_make_openrouter())
    if gemini_key:
        chain.append(_make_gemini())
    if openai_key:
        chain.append(_make_openai())

    if len(chain) == 1:
        return chain[0]
    if len(chain) > 1:
        return FallbackChainBoardProvider(chain)
    return None
