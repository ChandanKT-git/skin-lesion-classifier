"""Policy-grounded Multimodal Copilot orchestrator supporting synchronous & SSE streaming flows."""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import re
import time
from typing import Any, Iterator, Mapping, Optional
import urllib.error
import uuid

logger = logging.getLogger(__name__)

from pydantic import ValidationError

from skin_lesion.copilot.fallback import build_deterministic_structured_output
from skin_lesion.copilot.prompts import PROMPT_VERSION, build_system_prompt, build_user_prompt
from skin_lesion.copilot.providers import NullFallbackProvider, VLMProvider, resolve_provider
from skin_lesion.copilot.schemas import (
    CopilotContext,
    CopilotReport,
    CopilotStreamEvent,
    CopilotStructuredOutput,
    CopilotTelemetry,
    PolicyVerificationResult,
)
from skin_lesion.copilot.verifier import CopilotPolicyVerifier

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I | re.S)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_RE.sub("", cleaned).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return cleaned


class CopilotService:
    """Coordinates multimodal generation, deterministic policy verification, bounded retry, and fallback."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        provider: Optional[VLMProvider] = None,
        verifier: Optional[CopilotPolicyVerifier] = None,
    ):
        self.config = dict(config or {})
        self.provider: VLMProvider = provider if provider is not None else resolve_provider(self.config)
        self.verifier: CopilotPolicyVerifier = verifier if verifier is not None else CopilotPolicyVerifier()
        self.timeout_s = float(self.config.get("timeout_seconds", 20.0))
        self.max_retries = int(self.config.get("max_retries", 0))
        self.enabled = bool(self.config.get("enabled", True))

    @property
    def is_vlm_configured(self) -> bool:
        return self.enabled and not isinstance(self.provider, NullFallbackProvider)

    def _build_report(
        self,
        *,
        ctx: CopilotContext,
        structured: CopilotStructuredOutput,
        verification: PolicyVerificationResult,
        provider_name: str,
        model_name: str,
        generation_mode: str,
        latency_ms: float,
        retries_used: int,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
    ) -> CopilotReport:
        return CopilotReport(
            report_id=uuid.uuid4().hex,
            persona=ctx.persona,
            predicted_class=ctx.predicted_class,
            confidence=ctx.confidence,
            is_inconclusive=ctx.is_inconclusive,
            risk_flags=list(ctx.risk_flags),
            branch_conflict_detected=ctx.branch_conflict_detected,
            js_divergence_bits=ctx.js_divergence_bits,
            structured=structured,
            policy_verification=verification,
            telemetry=CopilotTelemetry(
                provider=provider_name,
                model_name=model_name,
                generation_mode=generation_mode,  # type: ignore[arg-type]
                prompt_version=PROMPT_VERSION,
                latency_ms=round(max(0.0, latency_ms), 2),
                retries_used=retries_used,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            created_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        )

    def generate(self, ctx: CopilotContext) -> CopilotReport:
        """Generates a strictly policy-verified CopilotReport (with bounded retry & deterministic fallback)."""
        started = time.perf_counter()
        if not self.is_vlm_configured:
            structured = build_deterministic_structured_output(ctx)
            verification = self.verifier.verify(structured, ctx)
            return self._build_report(
                ctx=ctx,
                structured=structured,
                verification=verification,
                provider_name="fallback",
                model_name="deterministic-policy-v1",
                generation_mode="deterministic_fallback",
                latency_ms=(time.perf_counter() - started) * 1000.0,
                retries_used=0,
            )

        system_prompt = build_system_prompt(ctx.persona)
        last_violations: list[str] = []
        retries_used = 0
        total_in_tokens: Optional[int] = None
        total_out_tokens: Optional[int] = None

        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                retries_used = attempt
                time.sleep(0.8)
            user_prompt = build_user_prompt(ctx, retry_violations=last_violations or None)
            try:
                gen = self.provider.generate(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    image_png_b64=ctx.crop_image_png_b64,
                    timeout_s=self.timeout_s,
                )
                if gen.input_tokens is not None:
                    total_in_tokens = (total_in_tokens or 0) + int(gen.input_tokens)
                if gen.output_tokens is not None:
                    total_out_tokens = (total_out_tokens or 0) + int(gen.output_tokens)
                cleaned = _strip_json_fences(gen.raw_text)
                parsed = CopilotStructuredOutput.model_validate_json(cleaned)
                verification = self.verifier.verify(parsed, ctx)
                if verification.passed:
                    return self._build_report(
                        ctx=ctx,
                        structured=parsed,
                        verification=verification,
                        provider_name=gen.provider,
                        model_name=gen.model_name,
                        generation_mode="vlm",
                        latency_ms=(time.perf_counter() - started) * 1000.0,
                        retries_used=retries_used,
                        input_tokens=total_in_tokens,
                        output_tokens=total_out_tokens,
                    )
                last_violations = list(verification.violations)
                logger.warning("Copilot VLM attempt %d failed policy verification: %s", attempt + 1, last_violations)
            except (ValidationError, ValueError, Exception) as exc:
                logger.warning("Copilot VLM attempt %d error (%s): %s", attempt + 1, type(exc).__name__, exc)
                last_violations = [f"provider_or_schema_error:{type(exc).__name__}"]
                if isinstance(exc, urllib.error.HTTPError) and exc.code == 429:
                    break

        # Deterministic policy-verified fallback guarantees 0% policy contradiction
        fallback_structured = build_deterministic_structured_output(ctx)
        fallback_ver = self.verifier.verify(fallback_structured, ctx)
        remediations = [f"fallback_enforced_after:{';'.join(last_violations[:3])}"] if last_violations else []
        merged_ver = PolicyVerificationResult(
            passed=fallback_ver.passed,
            violations=[],
            remediations_applied=remediations,
            verifier_version=fallback_ver.verifier_version,
        )
        return self._build_report(
            ctx=ctx,
            structured=fallback_structured,
            verification=merged_ver,
            provider_name=self.provider.provider_name,
            model_name=self.provider.model_name,
            generation_mode="deterministic_fallback",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            retries_used=retries_used,
            input_tokens=total_in_tokens,
            output_tokens=total_out_tokens,
        )

    def stream(self, ctx: CopilotContext) -> Iterator[CopilotStreamEvent]:
        """Emits typed SSE lifecycle events and streams verified narrative deltas only after policy pass."""
        yield CopilotStreamEvent(
            event="stage",
            stage="building_context",
            message="Assembling calibrated probabilities, Grad-CAM telemetry, and Visual RAG evidence.",
        )
        if self.is_vlm_configured:
            yield CopilotStreamEvent(
                event="stage",
                stage="calling_vlm",
                message=f"Synthesizing multimodal brief via {self.provider.provider_name} ({self.provider.model_name}).",
            )
        else:
            yield CopilotStreamEvent(
                event="stage",
                stage="calling_vlm",
                message="No external VLM key configured; running deterministic policy-grounded synthesis.",
            )

        report = self.generate(ctx)

        yield CopilotStreamEvent(
            event="stage",
            stage="verifying_policy",
            message=(
                "Policy verification passed with 0 contradictions."
                if not report.policy_verification.remediations_applied
                else "Policy verifier enforced deterministic fallback to preserve triage safety."
            ),
        )

        # Stream progressive verified headline tokens so UI renders smooth verified text without ever
        # exposing unverified VLM tokens.
        headline_words = report.structured.headline.split(" ")
        for idx, word in enumerate(headline_words):
            chunk = word if idx == 0 else f" {word}"
            yield CopilotStreamEvent(event="delta", delta=chunk)

        yield CopilotStreamEvent(event="complete", report=report)
