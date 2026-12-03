"""Unit tests for CopilotService, VLM providers, bounded retry, fallback, and SSE streaming."""
from __future__ import annotations

import json

from skin_lesion.copilot.context_builder import build_copilot_context
from skin_lesion.copilot.providers import (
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
    assert isinstance(p_openrouter, OpenAICompatibleProvider)
    assert p_openrouter.provider_name == "openrouter"
    assert p_openrouter.model_name == "google/gemma-4-26b-a4b-it:free"

    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    p_groq = resolve_provider({"enabled": True, "provider": "auto"})
    assert isinstance(p_groq, OpenAICompatibleProvider)
    assert p_groq.provider_name == "groq"
    assert p_groq.model_name == "qwen/qwen3.8-27b"

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    p_gemini = resolve_provider({"enabled": True, "provider": "auto"})
    assert isinstance(p_gemini, GeminiMultimodalProvider)
    assert p_gemini.model_name == "gemini-3.5-flash-lite"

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
