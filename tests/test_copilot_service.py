"""Unit tests for CopilotService, VLM providers, bounded retry, fallback, and SSE streaming."""
from __future__ import annotations

import json

from skin_lesion.copilot.context_builder import build_copilot_context
from skin_lesion.copilot.providers import (
    FallbackChainProvider,
    GeminiMultimodalProvider,
    NullFallbackProvider,
    OpenAICompatibleProvider,
    VLMGenerationResult,
    get_provider_catalog,
    resolve_provider,
)
from skin_lesion.copilot.service import CopilotService
from skin_lesion.dataclasses import PredictionResult


def _sample_ctx(*, risk_flags=None, persona="doctor"):
    res = PredictionResult(
        predicted_class="nv" if risk_flags else "mel",
        confidence=0.61,
        class_probabilities={"nv": 0.61, "mel": 0.28, "bkl": 0.05, "bcc": 0.03, "akiec": 0.01, "df": 0.01, "vasc": 0.01},
        is_inconclusive=False,
        risk_flags=risk_flags or [],
        model_version="0.1.0-ensemble",
        config_hash="hash1",
        quality_gate_passed=True,
        blur_score=44.0,
    )
    return build_copilot_context(persona=persona, result=res)


def test_resolve_provider_priority_and_fallback(monkeypatch):
    for var in ("DERMAAI_COPILOT_PROVIDER", "DERMAAI_COPILOT_MODEL", "DERMAAI_VLM_BASE_URL", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    assert isinstance(resolve_provider({"enabled": True, "provider": "auto"}), NullFallbackProvider)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-open")
    p_openai = resolve_provider({"enabled": True, "provider": "auto"})
    assert isinstance(p_openai, OpenAICompatibleProvider)
    assert p_openai.provider_name == "openai"
    assert p_openai.model_name == "gpt-5-nano"

    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    p_openrouter = resolve_provider({"enabled": True, "provider": "auto"})
    assert isinstance(p_openrouter, FallbackChainProvider)
    assert p_openrouter.provider_name == "openrouter"
    assert p_openrouter.model_name == "google/gemma-4-26b-a4b-it:free"

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    p_groq = resolve_provider({"enabled": True, "provider": "groq"})
    assert isinstance(p_groq, OpenAICompatibleProvider)
    assert p_groq.provider_name == "groq"
    assert p_groq.model_name == "qwen/qwen3.8-27b"

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    p_gemini = resolve_provider({"enabled": True, "provider": "gemini"})
    assert isinstance(p_gemini, GeminiMultimodalProvider)
    assert p_gemini.model_name == "gemini-3.5-flash-lite"

    # In auto mode, OPENROUTER_API_KEY takes priority and chains remaining configured keys as fallbacks
    p_auto = resolve_provider({"enabled": True, "provider": "auto"})
    assert isinstance(p_auto, FallbackChainProvider)
    assert p_auto.provider_name == "openrouter"
    assert [p.provider_name for p in p_auto.providers] == ["openrouter", "groq", "gemini", "openai"]

    catalog = get_provider_catalog()
    assert catalog["gemini"]["default_model"] == "gemini-3.5-flash-lite"
    assert catalog["groq"]["default_model"] == "qwen/qwen3.8-27b"
    assert catalog["openrouter"]["default_model"] == "google/gemma-4-26b-a4b-it:free"
    assert catalog["openai"]["default_model"] == "gpt-5-nano"


def test_copilot_service_retries_once_on_policy_violation_then_succeeds():
    bad_payload = json.dumps(
        {
            "urgency_tier": "routine_dermatology_review",
            "headline": "Nevus at 61.0% confidence.",
            "abcde_observations": {
                "asymmetry": "Symmetric core.",
                "border": "Smooth border.",
                "color": "Uniform brown.",
                "diameter_or_structures": "Reticular pattern.",
                "evolution_context": "None provided.",
            },
            "differential_synthesis": [
                {"class_code": "nv", "rationale": "Top ranked nevus at 61.0%.", "supporting_evidence": "Prob 61.0%"}
            ],
            "spatial_grounding_summary": "Central lesion focus across the field.",
            "rag_evidence_summary": "Reference index unavailable for comparison.",
            "safety_caveats": ["Not a diagnosis."],
        }
    )
    good_payload = json.dumps(
        {
            "urgency_tier": "urgent_dermatology_referral",
            "headline": "Urgent dermatology referral: melanoma (mel) risk threshold crossed at 28.0%.",
            "abcde_observations": {
                "asymmetry": "Mild asymmetry along lateral margin.",
                "border": "Focally irregular border.",
                "color": "Two-tone brown variation.",
                "diameter_or_structures": "Atypical pigment network; physical size requires ruler.",
                "evolution_context": "No prior longitudinal history provided.",
            },
            "differential_synthesis": [
                {"class_code": "mel", "rationale": "Melanoma crossed high-risk cutoff at 28.0%.", "supporting_evidence": "Prob 28.0%"},
                {"class_code": "nv", "rationale": "Melanocytic nevus ranked first at 61.0%.", "supporting_evidence": "Prob 61.0%"},
            ],
            "spatial_grounding_summary": "Spatial focus concentrated in the lesion core.",
            "rag_evidence_summary": "Reference index unavailable for comparison.",
            "safety_caveats": ["Research prototype output only — not a diagnosis."],
        }
    )

    class _StubProvider:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash-lite"

        def __init__(self):
            self.calls = 0

        def generate(self, *, system_prompt, user_prompt, image_png_b64, timeout_s):
            self.calls += 1
            raw = bad_payload if self.calls == 1 else f"```json\n{good_payload}\n```"
            return VLMGenerationResult(
                raw_text=raw,
                provider=self.provider_name,
                model_name=self.model_name,
                input_tokens=100,
                output_tokens=80,
            )

    stub = _StubProvider()
    service = CopilotService(config={"max_retries": 1}, provider=stub)
    report = service.generate(_sample_ctx(risk_flags=["mel"]))

    assert stub.calls == 2
    assert report.telemetry.generation_mode == "vlm"
    assert report.telemetry.retries_used == 1
    assert report.telemetry.input_tokens == 200
    assert report.policy_verification.passed is True
    assert report.structured.urgency_tier == "urgent_dermatology_referral"


def test_copilot_service_falls_back_deterministically_when_provider_keeps_violating():
    class _AlwaysBadProvider:
        provider_name = "groq"
        model_name = "meta-llama/llama-4-scout-17b-16e-instruct"

        def generate(self, *, system_prompt, user_prompt, image_png_b64, timeout_s):
            return VLMGenerationResult(
                raw_text='{"urgency_tier": "routine_dermatology_review", "headline": "100% benign lesion"}',
                provider=self.provider_name,
                model_name=self.model_name,
            )

    service = CopilotService(config={"max_retries": 1}, provider=_AlwaysBadProvider())
    report = service.generate(_sample_ctx(risk_flags=["mel"]))

    assert report.telemetry.generation_mode == "deterministic_fallback"
    assert report.policy_verification.passed is True
    assert report.policy_verification.remediations_applied
    assert report.structured.urgency_tier == "urgent_dermatology_referral"


def test_copilot_service_stream_emits_verified_stages_deltas_and_complete():
    service = CopilotService(provider=NullFallbackProvider())
    events = list(service.stream(_sample_ctx(risk_flags=["mel"])))

    kinds = [e.event for e in events]
    assert kinds[0] == "stage"
    assert "delta" in kinds
    assert kinds[-1] == "complete"
    final_report = events[-1].report
    assert final_report is not None
    assert final_report.policy_verification.passed is True
    streamed_text = "".join(e.delta or "" for e in events if e.event == "delta")
    assert streamed_text == final_report.structured.headline


def test_verifier_allows_negated_exclusion_but_blocks_unnegated():
    from skin_lesion.copilot.fallback import build_deterministic_structured_output
    from skin_lesion.copilot.verifier import CopilotPolicyVerifier

    ctx = _sample_ctx(risk_flags=["mel"])
    verifier = CopilotPolicyVerifier()

    ok_out = build_deterministic_structured_output(ctx)
    ok_out.safety_caveats = [
        "Research prototype only; not a definitive diagnosis and cannot definitively exclude melanoma without clinician review."
    ]
    assert verifier.verify(ok_out, ctx).passed is True

    bad_diag = build_deterministic_structured_output(ctx)
    bad_diag.safety_caveats = ["Research prototype only. This is a definitive diagnosis for the clinician."]
    res_diag = verifier.verify(bad_diag, ctx)
    assert res_diag.passed is False
    assert "forbidden_claim:diagnostic_overclaim" in res_diag.violations

    bad_out = build_deterministic_structured_output(ctx)
    bad_out.safety_caveats = ["Research prototype only. This rules out melanoma for the clinician."]
    res = verifier.verify(bad_out, ctx)
    assert res.passed is False
    assert "forbidden_claim:false_exclusion_claim" in res.violations


def test_copilot_service_defaults_to_zero_retries_and_stops_on_429():
    import urllib.error

    class _RateLimitedProvider:
        provider_name = "groq"
        model_name = "qwen/qwen3.8-27b"

        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            raise urllib.error.HTTPError("https://api.groq.com", 429, "Too Many Requests", {}, None)

    default_provider = _RateLimitedProvider()
    CopilotService(provider=default_provider).generate(_sample_ctx(risk_flags=["mel"]))
    assert default_provider.calls == 1

    retry_provider = _RateLimitedProvider()
    CopilotService(config={"max_retries": 2}, provider=retry_provider).generate(_sample_ctx(risk_flags=["mel"]))
    assert retry_provider.calls == 1


def test_cross_provider_fallback_chains_for_copilot_and_board(monkeypatch):
    import asyncio
    import urllib.error
    from pydantic import BaseModel
    from skin_lesion.board.provider import (
        BoardProviderError,
        FallbackChainBoardProvider,
        GroqBoardProvider,
        provider_from_env,
    )

    # Copilot FallbackChainProvider fails over on 429
    class _Fail429:
        provider_name = "openrouter"
        model_name = "m1"

        def generate(self, **kwargs):
            raise urllib.error.HTTPError("https://openrouter.ai", 429, "Too Many Requests", {}, None)

    class _OkGroq:
        provider_name = "groq"
        model_name = "qwen/qwen3.8-27b"

        def generate(self, **kwargs):
            return VLMGenerationResult(raw_text='{"ok": true}', provider="groq", model_name="qwen/qwen3.8-27b")

    chain = FallbackChainProvider([_Fail429(), _OkGroq()])
    res = chain.generate(system_prompt="s", user_prompt="u", image_png_b64=None, timeout_s=5.0)
    assert res.provider == "groq"
    assert chain.provider_name == "groq"

    # Board provider_from_env chains Groq -> OpenRouter -> Gemini -> OpenAI
    for var in ("DERMAAI_BOARD_PROVIDER", "GROQ_API_KEY", "OPENROUTER_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk-1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-1")
    board_p = provider_from_env()
    assert isinstance(board_p, FallbackChainBoardProvider)
    assert isinstance(board_p.providers[0], GroqBoardProvider)
    assert board_p.providers[1].provider_label == "OpenRouterBoardProvider"

    class _Out(BaseModel):
        ok: bool

    class _BoardFail:
        model = "m1"
        available = True

        async def generate(self, **kwargs):
            raise BoardProviderError("provider_error", transient=True)

    class _BoardOk:
        model = "m2"
        available = True

        async def generate(self, **kwargs):
            return _Out(ok=True)

    board_chain = FallbackChainBoardProvider([_BoardFail(), _BoardOk()])
    out = asyncio.run(board_chain.generate(schema=_Out, system_instruction="s", prompt="p"))
    assert out.ok is True
    assert board_chain.model == "m2"
