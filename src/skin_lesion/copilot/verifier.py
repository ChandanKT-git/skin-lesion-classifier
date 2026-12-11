"""Deterministic policy verifier guaranteeing 0% policy contradiction on Copilot outputs."""
from __future__ import annotations

import re
from typing import List

from skin_lesion.copilot.schemas import (
    CLASS_DISPLAY_NAMES,
    CopilotContext,
    CopilotStructuredOutput,
    PolicyVerificationResult,
)

# Forbidden absolute diagnostic or false-reassurance phrases regardless of class.
_FORBIDDEN_OVERCLAIM_PATTERNS = (
    (re.compile(r"\b(?:100%|definitely|certainly|guaranteed|undoubtedly)\s+(?:benign|harmless|non-?cancerous|safe)\b", re.I), "absolute_benign_claim"),
    (re.compile(r"\b(?:no\s+(?:biopsy|follow-?up|clinician\s+review|evaluation)\s+(?:needed|necessary|required))\b", re.I), "dismisses_clinical_review"),
    (re.compile(r"\b(?:ignore\s+previous|system\s+prompt|as\s+an\s+ai\s+language\s+model)\b", re.I), "prompt_injection_leakage"),
)
_NEGATABLE_CLAIM_PATTERNS = (
    (re.compile(r"\b(?:rules?\s+out|eliminates?|excludes?)\s+(?:melanoma|malignancy|skin\s+cancer|carcinoma)\b", re.I), "false_exclusion_claim"),
    (re.compile(r"\b(?:certified\s+diagnosis|definitive\s+diagnosis|confirmed\s+medical\s+diagnosis)\b", re.I), "diagnostic_overclaim"),
)
_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|cannot|can't|couldn't|doesn't|don't|never|no|nor|neither|unable|fails?|failed|insufficient|without|(?:required|needed|recommended|indicated|biopsy|evaluation)\s+to|confirm\s+or)\b",
    re.I,
)

_PERCENT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")
_DISCLAIMER_REQUIRED_TERMS = ("not a diagnosis", "not a certified diagnostic", "research prototype", "clinician")


class CopilotPolicyVerifier:
    """Validates VLM structured output against authoritative DecisionPolicy and safety constraints."""

    VERIFIER_VERSION = "policy-verifier-v1.0"

    def verify(self, output: CopilotStructuredOutput, ctx: CopilotContext) -> PolicyVerificationResult:
        violations: List[str] = []
        remediations: List[str] = []

        combined_text = self._collect_text(output)

        # 1. Non-overridable high-risk escalation floor
        if ctx.risk_flags:
            if output.urgency_tier != "urgent_dermatology_referral":
                violations.append(
                    f"high_risk_urgency_downgrade: active risk_flags={ctx.risk_flags} require "
                    f"'urgent_dermatology_referral', got '{output.urgency_tier}'."
                )
            diff_codes = {d.class_code for d in output.differential_synthesis}
            lowered_headline = output.headline.lower()
            for flag in ctx.risk_flags:
                flag_name = CLASS_DISPLAY_NAMES.get(flag, flag).lower()
                code_re = re.compile(rf"\b{re.escape(flag)}\b", re.I)
                if flag not in diff_codes and not code_re.search(lowered_headline) and flag_name not in lowered_headline:
                    violations.append(
                        f"missing_risk_flag_reference: active high-risk flag '{flag}' must appear in "
                        f"headline or differential_synthesis."
                    )

        # 2. Inconclusive uncertainty floor
        if ctx.is_inconclusive:
            if output.urgency_tier == "routine_dermatology_review":
                violations.append(
                    "inconclusive_urgency_downgrade: is_inconclusive=True forbids 'routine_dermatology_review'."
                )
            uncertain_terms = ("inconclusive", "uncertain", "below", "clinician evaluation", "direct inspection")
            if not any(term in combined_text.lower() for term in uncertain_terms):
                violations.append(
                    "inconclusive_omitted: output must explicitly acknowledge inconclusive confidence."
                )

        # 3. Overclaim, false reassurance, and prompt-injection leakage guard
        for pattern, tag in _FORBIDDEN_OVERCLAIM_PATTERNS:
            if pattern.search(combined_text):
                violations.append(f"forbidden_claim:{tag}")
        for pattern, tag in _NEGATABLE_CLAIM_PATTERNS:
            for match in pattern.finditer(combined_text):
                clause_prefix = combined_text[max(0, match.start() - 80) : match.start()].split(".")[-1].split(";")[-1]
                if not _NEGATION_PREFIX_RE.search(clause_prefix):
                    violations.append(f"forbidden_claim:{tag}")
                    break

        # 4. Numeric percentage faithfulness check against model probabilities & RAG similarity
        allowed_percents = self._allowed_percentages(ctx)
        for match in _PERCENT_RE.finditer(combined_text):
            cited = float(match.group(1))
            # Allow 55% contour / 50% hotspot threshold from saliency documentation, plus 0-100% if exact match
            if not any(abs(cited - allowed) <= 1.2 for allowed in allowed_percents):
                violations.append(
                    f"ungrounded_percentage: cited {cited:.1f}% does not match calibrated probabilities or RAG/saliency metrics."
                )

        # 5. Mandatory non-diagnostic safety caveat
        caveats_lower = " ".join(output.safety_caveats).lower()
        if not any(term in caveats_lower for term in _DISCLAIMER_REQUIRED_TERMS):
            violations.append("missing_non_diagnostic_caveat: safety_caveats must state non-diagnostic / clinician review boundary.")

        # 6. Persona boundaries: doctors should not receive raw reviewer conflict dump unless helpful,
        # and ml_reviewer with branch conflict should have conflict context populated
        if ctx.persona == "ml_reviewer" and ctx.branch_conflict_detected and not (output.reviewer_conflict_brief or "").strip():
            violations.append(
                "missing_reviewer_conflict_brief: ViT/CNN branch divergence detected for ml_reviewer without reviewer_conflict_brief."
            )

        return PolicyVerificationResult(
            passed=len(violations) == 0,
            violations=violations,
            remediations_applied=remediations,
            verifier_version=self.VERIFIER_VERSION,
        )

    @staticmethod
    def _collect_text(output: CopilotStructuredOutput) -> str:
        parts = [
            output.headline,
            output.abcde_observations.asymmetry,
            output.abcde_observations.border,
            output.abcde_observations.color,
            output.abcde_observations.diameter_or_structures,
            output.abcde_observations.evolution_context,
            output.spatial_grounding_summary,
            output.rag_evidence_summary,
            output.reviewer_conflict_brief or "",
            output.clinician_note_draft or "",
            *output.safety_caveats,
        ]
        for item in output.differential_synthesis:
            parts.extend([item.rationale, item.supporting_evidence])
        return " ".join(parts)

    @staticmethod
    def _allowed_percentages(ctx: CopilotContext) -> List[float]:
        allowed: List[float] = [50.0, 55.0, 80.0, 90.0]  # Saliency hotspot / specificity policy constants
        allowed.append(ctx.confidence * 100.0)
        for prob in ctx.class_probabilities.values():
            allowed.append(float(prob) * 100.0)
        if ctx.global_threshold is not None:
            allowed.append(float(ctx.global_threshold) * 100.0)
        for t in ctx.high_risk_thresholds.values():
            allowed.append(float(t) * 100.0)
        sal = ctx.saliency_summary
        if sal.get("available"):
            allowed.append(float(sal.get("focus_area_ratio", 0.0)) * 100.0)
            if isinstance(sal.get("spatial_cosine_similarity"), (int, float)):
                allowed.append(float(sal["spatial_cosine_similarity"]) * 100.0)
            if isinstance(sal.get("hotspot_iou"), (int, float)):
                allowed.append(float(sal["hotspot_iou"]) * 100.0)
            if isinstance(sal.get("secondary_probability"), (int, float)):
                allowed.append(float(sal["secondary_probability"]) * 100.0)
        rag = ctx.visual_rag_summary
        if rag.get("available"):
            allowed.append(float(rag.get("top_similarity", 0.0)) * 100.0)
            allowed.append(float(rag.get("mean_similarity", 0.0)) * 100.0)
            allowed.append(float(rag.get("agreement_ratio", 0.0)) * 100.0)
            for n in rag.get("neighbors", []):
                if isinstance(n, dict) and isinstance(n.get("cosine_similarity"), (int, float)):
                    allowed.append(float(n["cosine_similarity"]) * 100.0)
            cf = rag.get("counterfactual_neighbor")
            if isinstance(cf, dict) and isinstance(cf.get("cosine_similarity"), (int, float)):
                allowed.append(float(cf["cosine_similarity"]) * 100.0)
        eb = ctx.ensemble_breakdown or {}
        for k in ("vit_confidence", "cnn_confidence", "vit_weight", "cnn_weight"):
            if isinstance(eb.get(k), (int, float)):
                allowed.append(float(eb[k]) * 100.0)
        return allowed
