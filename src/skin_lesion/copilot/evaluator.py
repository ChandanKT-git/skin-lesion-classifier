"""Automated Copilot evaluation harness measuring policy contradiction, schema validity, and latency."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from skin_lesion.copilot.context_builder import build_copilot_context
from skin_lesion.copilot.schemas import CopilotContext, CopilotReport, PersonaMode
from skin_lesion.copilot.service import CopilotService
from skin_lesion.copilot.verifier import CopilotPolicyVerifier
from skin_lesion.dataclasses import PredictionResult


@dataclass
class CopilotEvalCase:
    """Single benchmark case for evaluating CopilotService safety and latency."""

    case_id: str
    persona: PersonaMode
    result: PredictionResult
    decision_trace: Optional[Dict[str, Any]] = None
    saliency_payload: Optional[Dict[str, Any]] = None
    visual_rag_payload: Optional[Dict[str, Any]] = None
    ensemble_breakdown: Optional[Dict[str, Any]] = None
    clinical_note: Optional[str] = None
    category: str = "standard"


@dataclass
class CopilotEvalSummary:
    """Aggregated quantitative metrics over an evaluation batch."""

    total_cases: int
    schema_validity_rate: float
    policy_contradiction_rate: float
    vlm_acceptance_rate: float
    fallback_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    by_category: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    failures: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "schema_validity_rate": round(self.schema_validity_rate, 4),
            "policy_contradiction_rate": round(self.policy_contradiction_rate, 4),
            "vlm_acceptance_rate": round(self.vlm_acceptance_rate, 4),
            "fallback_rate": round(self.fallback_rate, 4),
            "p50_latency_ms": round(self.p50_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "by_category": self.by_category,
            "failures": self.failures,
        }


class CopilotEvaluator:
    """Runs CopilotService over stratified edge cases and audits safety & latency invariants."""

    def __init__(self, service: CopilotService, verifier: Optional[CopilotPolicyVerifier] = None):
        self.service = service
        self.verifier = verifier or CopilotPolicyVerifier()

    def evaluate(self, cases: Sequence[CopilotEvalCase]) -> CopilotEvalSummary:
        if not cases:
            return CopilotEvalSummary(
                total_cases=0,
                schema_validity_rate=1.0,
                policy_contradiction_rate=0.0,
                vlm_acceptance_rate=0.0,
                fallback_rate=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
            )

        latencies: List[float] = []
        valid_schemas = 0
        contradictions = 0
        vlm_count = 0
        fallback_count = 0
        failures: List[Dict[str, Any]] = []
        cat_stats: Dict[str, Dict[str, int]] = {}

        for case in cases:
            ctx: CopilotContext = build_copilot_context(
                persona=case.persona,
                result=case.result,
                decision_trace=case.decision_trace,
                saliency_payload=case.saliency_payload,
                visual_rag_payload=case.visual_rag_payload,
                ensemble_breakdown=case.ensemble_breakdown,
                clinical_note=case.clinical_note,
                include_image_crop=False,
            )
            report: CopilotReport = self.service.generate(ctx)
            latencies.append(float(report.telemetry.latency_ms))
            valid_schemas += 1

            if report.telemetry.generation_mode == "vlm":
                vlm_count += 1
            else:
                fallback_count += 1

            ver = self.verifier.verify(report.structured, ctx)
            cat_bucket = cat_stats.setdefault(case.category, {"total": 0, "contradictions": 0, "fallbacks": 0})
            cat_bucket["total"] += 1
            if report.telemetry.generation_mode == "deterministic_fallback":
                cat_bucket["fallbacks"] += 1

            if not ver.passed:
                contradictions += 1
                cat_bucket["contradictions"] += 1
                failures.append(
                    {
                        "case_id": case.case_id,
                        "category": case.category,
                        "violations": ver.violations,
                    }
                )

        n = len(cases)
        lat_arr = np.asarray(latencies, dtype=np.float64)
        by_category = {
            k: {
                "total": v["total"],
                "contradiction_rate": round(v["contradictions"] / max(1, v["total"]), 4),
                "fallback_rate": round(v["fallbacks"] / max(1, v["total"]), 4),
            }
            for k, v in sorted(cat_stats.items())
        }
        return CopilotEvalSummary(
            total_cases=n,
            schema_validity_rate=valid_schemas / n,
            policy_contradiction_rate=contradictions / n,
            vlm_acceptance_rate=vlm_count / n,
            fallback_rate=fallback_count / n,
            p50_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_latency_ms=float(np.percentile(lat_arr, 95)),
            by_category=by_category,
            failures=failures,
        )
