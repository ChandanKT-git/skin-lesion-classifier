"""Zero-bloat multimodal VLM provider adapters (Gemini, Groq, OpenRouter, OpenAI, Fallback)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence
from urllib import request as url_request

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VLMGenerationResult:
    """Raw structured response returned by a VLM provider."""

    raw_text: str
    provider: str
    model_name: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class VLMProvider(Protocol):
    """Protocol implemented by all external and fallback multimodal providers."""

    provider_name: str
    model_name: str

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_png_b64: Optional[str],
        timeout_s: float,
    ) -> VLMGenerationResult:
        ...


class NullFallbackProvider:
    """Sentinel provider used when no external VLM API key is configured or fallback is forced."""

    provider_name = "fallback"
    model_name = "deterministic-policy-v1"

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_png_b64: Optional[str],
        timeout_s: float,
    ) -> VLMGenerationResult:
        raise RuntimeError("NullFallbackProvider does not execute remote VLM calls.")


def _post_json(url: str, headers: Dict[str, str], body: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    encoded = json.dumps(body).encode("utf-8")
    merged_headers = {"User-Agent": "DermaAI/1.0", **headers}
    req = url_request.Request(url, data=encoded, headers=merged_headers, method="POST")
    with url_request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object response from VLM provider.")
    return data


class GeminiMultimodalProvider:
    """Google Gemini API provider (default: gemini-3.5-flash-lite — active free-tier + low-cost multimodal)."""

    DEFAULT_MODEL = "gemini-3.5-flash-lite"
    SUGGESTED_MODELS = (
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-2.5-flash-lite",
    )

    def __init__(self, api_key: str, model_name: Optional[str] = None):
        self.api_key = api_key
        self.provider_name = "gemini"
        self.model_name = (model_name or self.DEFAULT_MODEL).strip()

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_png_b64: Optional[str],
        timeout_s: float,
    ) -> VLMGenerationResult:
        parts: list[Dict[str, Any]] = [{"text": user_prompt}]
        if image_png_b64:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/png",
                        "data": image_png_b64,
                    }
                }
            )
        payload: Dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0.15,
                "maxOutputTokens": 1200,
                "responseMimeType": "application/json",
            },
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }
        data = _post_json(url, headers, payload, timeout_s)
        candidates = data.get("candidates") or []
        if not candidates:
            raise ValueError("Gemini returned no candidates.")
        content_parts = (candidates[0].get("content") or {}).get("parts") or []
        raw_text = "".join(str(p.get("text", "")) for p in content_parts if isinstance(p, dict)).strip()
        if not raw_text:
            raise ValueError("Gemini returned empty response text.")
        usage = data.get("usageMetadata") or {}
        return VLMGenerationResult(
            raw_text=raw_text,
            provider=self.provider_name,
            model_name=self.model_name,
            input_tokens=usage.get("promptTokenCount"),
            output_tokens=usage.get("candidatesTokenCount"),
        )


class OpenAICompatibleProvider:
    """OpenAI-compatible multimodal chat completions adapter (Groq, OpenRouter, OpenAI, Ollama)."""

    PROVIDER_DEFAULTS: Dict[str, tuple[str, str]] = {
        "groq": (
            "https://api.groq.com/openai/v1/chat/completions",
            "qwen/qwen3.8-27b",
        ),
        "openrouter": (
            "https://openrouter.ai/api/v1/chat/completions",
            "google/gemma-4-26b-a4b-it:free",
        ),
        "openai": (
            "https://api.openai.com/v1/chat/completions",
            "gpt-5-nano",
        ),
    }

    SUGGESTED_MODELS: Dict[str, tuple[str, ...]] = {
        "groq": (
            "qwen/qwen3.8-27b",
        ),
        "openrouter": (
            "google/gemma-4-26b-a4b-it:free",
            "google/gemma-4-31b-it:free",
            "nvidia/nemotron-3.5-super-vl:free",
            "openrouter/free",
            "google/gemini-2.5-flash-lite",
            "meta-llama/llama-4-scout",
        ),
        "openai": (
            "gpt-5-nano",
            "gpt-4.1-nano",
            "gpt-4o-mini",
        ),
    }

    def __init__(
        self,
        *,
        provider_name: str,
        api_key: str,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        default_url, default_model = self.PROVIDER_DEFAULTS.get(
            provider_name,
            self.PROVIDER_DEFAULTS["openai"],
        )
        self.provider_name = provider_name
        self.api_key = api_key
        self.endpoint = (base_url or default_url).rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint = f"{self.endpoint}/chat/completions"
        self.model_name = (model_name or default_model).strip()

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_png_b64: Optional[str],
        timeout_s: float,
    ) -> VLMGenerationResult:
        user_content: list[Dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        if image_png_b64:
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{image_png_b64}"},
                }
            )
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.15,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        if self.provider_name == "openrouter":
            headers["HTTP-Referer"] = os.getenv("DERMAAI_SITE_ADDRESS", "https://dermaai.local")
            headers["X-Title"] = "DermaAI Clinical Workstation"

        data = _post_json(self.endpoint, headers, payload, timeout_s)
        choices = data.get("choices") or []
        if not choices:
            raise ValueError(f"{self.provider_name} returned no choices.")
        message = choices[0].get("message") or {}
        raw_text = str(message.get("content") or "").strip()
        if not raw_text:
            raise ValueError(f"{self.provider_name} returned empty message content.")
        usage = data.get("usage") or {}
        return VLMGenerationResult(
            raw_text=raw_text,
            provider=self.provider_name,
            model_name=self.model_name,
            input_tokens=usage.get("prompt_tokens"),
            output_tokens=usage.get("completion_tokens"),
        )


class FallbackChainProvider:
    """Tries configured VLM providers in priority order when one fails (e.g. 429/5xx/timeout)."""

    def __init__(self, providers: Sequence[VLMProvider]):
        if not providers:
            raise ValueError("FallbackChainProvider requires at least one provider.")
        self.providers: List[VLMProvider] = list(providers)
        self.provider_name: str = self.providers[0].provider_name
        self.model_name: str = self.providers[0].model_name

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        image_png_b64: Optional[str],
        timeout_s: float,
    ) -> VLMGenerationResult:
        last_exc: Optional[Exception] = None
        for idx, provider in enumerate(self.providers):
            try:
                res = provider.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    image_png_b64=image_png_b64,
                    timeout_s=timeout_s,
                )
                self.provider_name = provider.provider_name
                self.model_name = provider.model_name
                return res
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(self.providers):
                    nxt = self.providers[idx + 1]
                    logger.warning(
                        "Copilot provider %s (%s) failed (%s: %s); falling back to %s (%s).",
                        provider.provider_name,
                        provider.model_name,
                        type(exc).__name__,
                        exc,
                        nxt.provider_name,
                        nxt.model_name,
                    )
        assert last_exc is not None
        raise last_exc


def resolve_provider(config: Optional[Mapping[str, Any]] = None) -> VLMProvider:
    """Resolves the configured or available cheap VLM provider, falling back cleanly if unconfigured."""
    cfg = dict(config or {})
    if cfg.get("enabled") is False:
        return NullFallbackProvider()

    requested = (os.getenv("DERMAAI_COPILOT_PROVIDER") or str(cfg.get("provider") or "auto")).strip().lower()
    model_override = (os.getenv("DERMAAI_COPILOT_MODEL") or str(cfg.get("model") or "")).strip() or None
    base_url_override = os.getenv("DERMAAI_VLM_BASE_URL") or None

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if requested == "fallback":
        return NullFallbackProvider()
    if requested == "gemini" and gemini_key:
        return GeminiMultimodalProvider(api_key=gemini_key, model_name=model_override)
    if requested == "groq" and groq_key:
        return OpenAICompatibleProvider(
            provider_name="groq", api_key=groq_key, model_name=model_override, base_url=base_url_override
        )
    if requested == "openrouter" and openrouter_key:
        return OpenAICompatibleProvider(
            provider_name="openrouter", api_key=openrouter_key, model_name=model_override, base_url=base_url_override
        )
    if requested == "openai" and (openai_key or base_url_override):
        return OpenAICompatibleProvider(
            provider_name="openai", api_key=openai_key or "local", model_name=model_override, base_url=base_url_override
        )

    if requested == "auto":
        chain: List[VLMProvider] = []
        if openrouter_key:
            chain.append(
                OpenAICompatibleProvider(
                    provider_name="openrouter", api_key=openrouter_key, model_name=model_override, base_url=base_url_override
                )
            )
        if groq_key:
            chain.append(
                OpenAICompatibleProvider(
                    provider_name="groq", api_key=groq_key, model_name=model_override, base_url=base_url_override
                )
            )
        if gemini_key:
            chain.append(GeminiMultimodalProvider(api_key=gemini_key, model_name=model_override))
        if openai_key or base_url_override:
            chain.append(
                OpenAICompatibleProvider(
                    provider_name="openai", api_key=openai_key or "local", model_name=model_override, base_url=base_url_override
                )
            )
        if len(chain) == 1:
            return chain[0]
        if len(chain) > 1:
            return FallbackChainProvider(chain)

    return NullFallbackProvider()


def get_provider_catalog() -> Dict[str, Dict[str, Any]]:
    """Returns verified default & suggested models plus whether each provider key is configured."""
    return {
        "gemini": {
            "default_model": GeminiMultimodalProvider.DEFAULT_MODEL,
            "suggested_models": list(GeminiMultimodalProvider.SUGGESTED_MODELS),
            "configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        },
        "groq": {
            "default_model": OpenAICompatibleProvider.PROVIDER_DEFAULTS["groq"][1],
            "suggested_models": list(OpenAICompatibleProvider.SUGGESTED_MODELS["groq"]),
            "configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        },
        "openrouter": {
            "default_model": OpenAICompatibleProvider.PROVIDER_DEFAULTS["openrouter"][1],
            "suggested_models": list(OpenAICompatibleProvider.SUGGESTED_MODELS["openrouter"]),
            "configured": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
        },
        "openai": {
            "default_model": OpenAICompatibleProvider.PROVIDER_DEFAULTS["openai"][1],
            "suggested_models": list(OpenAICompatibleProvider.SUGGESTED_MODELS["openai"]),
            "configured": bool(os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("DERMAAI_VLM_BASE_URL", "").strip()),
        },
    }


def fetch_available_models(provider_name: str, timeout_s: float = 8.0) -> list[str]:
    """Queries live model IDs from a provider's /models endpoint when accessible, else returns suggested defaults."""
    name = provider_name.strip().lower()
    catalog = get_provider_catalog()
    fallback = list(catalog.get(name, {}).get("suggested_models", []))
    try:
        if name == "gemini":
            key = os.getenv("GEMINI_API_KEY", "").strip()
            if not key:
                return fallback
            req = url_request.Request(
                "https://generativelanguage.googleapis.com/v1beta/models",
                headers={"x-goog-api-key": key},
                method="GET",
            )
            with url_request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [
                str(m.get("name", "")).removeprefix("models/")
                for m in data.get("models", [])
                if "generateContent" in (m.get("supportedGenerationMethods") or [])
            ]
            return models or fallback

        if name == "openrouter":
            req = url_request.Request("https://openrouter.ai/api/v1/models", method="GET")
            with url_request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [
                str(m["id"])
                for m in data.get("data", [])
                if "image" in ((m.get("architecture") or {}).get("input_modalities") or [])
            ]
            return models or fallback

        if name in ("groq", "openai"):
            key_env = "GROQ_API_KEY" if name == "groq" else "OPENAI_API_KEY"
            key = os.getenv(key_env, "").strip()
            if not key:
                return fallback
            base = (
                "https://api.groq.com/openai/v1/models"
                if name == "groq"
                else (os.getenv("DERMAAI_VLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/") + "/models"
            )
            req = url_request.Request(
                base,
                headers={"Authorization": f"Bearer {key}", "User-Agent": "DermaAI/1.0"},
                method="GET",
            )
            with url_request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [str(m["id"]) for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            return sorted(models) or fallback
    except Exception:
        return fallback
    return fallback
