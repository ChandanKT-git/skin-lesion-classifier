"""Strict Pydantic v2 contracts for the Policy-Grounded Multimodal Copilot."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

UrgencyTier = Literal[
    "urgent_dermatology_referral",
    "clinician_evaluation_required",
    "routine_dermatology_review",
]
PersonaMode = Literal["doctor", "ml_reviewer"]
ClassCode = Literal["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_DISPLAY_NAMES: Dict[str, str] = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

HIGH_RISK_CLASSES = ("mel", "bcc", "akiec")


class ABCDEDescriptors(BaseModel):
    """Structured dermoscopic morphology grounded in the 224x224 evaluated field."""

    asymmetry: str = Field(min_length=5, max_length=320)
    border: str = Field(min_length=5, max_length=320)
    color: str = Field(min_length=5, max_length=320)
    diameter_or_structures: str = Field(min_length=5, max_length=380)
    evolution_context: str = Field(min_length=5, max_length=380)


class DifferentialConsideration(BaseModel):
    """Single differential diagnostic consideration tied to HAM10000 class codes."""

    class_code: ClassCode
    rationale: str = Field(min_length=8, max_length=420)
    supporting_evidence: str = Field(min_length=5, max_length=320)


class CopilotStructuredOutput(BaseModel):
    """Schema enforced on multimodal VLM responses and deterministic fallbacks."""

    urgency_tier: UrgencyTier
    headline: str = Field(min_length=10, max_length=240)
    abcde_observations: ABCDEDescriptors
    differential_synthesis: List[DifferentialConsideration] = Field(min_length=1, max_length=3)
    spatial_grounding_summary: str = Field(min_length=10, max_length=800)
    rag_evidence_summary: str = Field(min_length=10, max_length=800)
    reviewer_conflict_brief: Optional[str] = Field(default=None, max_length=1000)
    clinician_note_draft: Optional[str] = Field(default=None, max_length=1000)
    safety_caveats: List[str] = Field(min_length=1, max_length=5)


class PolicyVerificationResult(BaseModel):
    """Outcome of deterministic post-generation guardrail verification."""

    passed: bool
    violations: List[str] = Field(default_factory=list)
    remediations_applied: List[str] = Field(default_factory=list)
    verifier_version: str = "policy-verifier-v1.0"


class CopilotTelemetry(BaseModel):
    """Execution and observability metadata attached by the backend."""

    provider: str
    model_name: str
    generation_mode: Literal["vlm", "deterministic_fallback"]
    prompt_version: str
    latency_ms: float = Field(ge=0.0)
    retries_used: int = Field(default=0, ge=0)
    input_tokens: Optional[int] = Field(default=None, ge=0)
    output_tokens: Optional[int] = Field(default=None, ge=0)


class CopilotReport(BaseModel):
    """Complete, policy-verified copilot response returned to clients and persisted on consent."""

    report_id: str
    persona: PersonaMode
    predicted_class: ClassCode
    confidence: float = Field(ge=0.0, le=1.0)
    is_inconclusive: bool
    risk_flags: List[str] = Field(default_factory=list)
    branch_conflict_detected: bool = False
    js_divergence_bits: Optional[float] = None
    structured: CopilotStructuredOutput
    policy_verification: PolicyVerificationResult
    telemetry: CopilotTelemetry
    created_at: str


class CopilotStreamEvent(BaseModel):
    """Typed SSE event payload emitted during streaming copilot synthesis."""

    event: Literal["stage", "delta", "complete", "error"]
    stage: Optional[str] = None
    message: Optional[str] = None
    delta: Optional[str] = None
    report: Optional[CopilotReport] = None


class CopilotContext(BaseModel):
    """Authoritative, deterministic ground-truth context fed to the VLM and verifier."""

    persona: PersonaMode
    predicted_class: ClassCode
    confidence: float = Field(ge=0.0, le=1.0)
    class_probabilities: Dict[str, float]
    is_inconclusive: bool
    risk_flags: List[str] = Field(default_factory=list)
    model_version: str = ""
    global_threshold: Optional[float] = None
    high_risk_thresholds: Dict[str, float] = Field(default_factory=dict)
    decision_rules: List[Dict[str, Any]] = Field(default_factory=list)
    blur_score: Optional[float] = None
    quality_warning: bool = False
    saliency_available: bool = False
    saliency_summary: Dict[str, Any] = Field(default_factory=dict)
    visual_rag_summary: Dict[str, Any] = Field(default_factory=dict)
    ensemble_breakdown: Optional[Dict[str, Any]] = None
    branch_conflict_detected: bool = False
    js_divergence_bits: Optional[float] = None
    sanitized_clinical_note: Optional[str] = None
    crop_image_png_b64: Optional[str] = None
