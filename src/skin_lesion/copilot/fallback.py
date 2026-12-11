"""Deterministic, policy-grounded fallback synthesis when VLM providers are unavailable or rejected."""
from __future__ import annotations

from typing import List

from skin_lesion.copilot.schemas import (
    ABCDEDescriptors,
    CLASS_DISPLAY_NAMES,
    CopilotContext,
    CopilotStructuredOutput,
    DifferentialConsideration,
    UrgencyTier,
)


def _urgency_for_context(ctx: CopilotContext) -> UrgencyTier:
    if ctx.risk_flags:
        return "urgent_dermatology_referral"
    if ctx.is_inconclusive:
        return "clinician_evaluation_required"
    return "routine_dermatology_review"


def _rag_evidence_for_class(ctx: CopilotContext, code: str) -> str | None:
    rag = ctx.visual_rag_summary
    if not rag.get("available"):
        return None
    is_doctor = ctx.persona == "doctor"
    label = CLASS_DISPLAY_NAMES.get(code, code.upper())
    matches = [n for n in rag.get("neighbors", []) if isinstance(n, dict) and n.get("dx") == code]
    if matches:
        top_sim = float(matches[0].get("cosine_similarity", 0.0))
        if is_doctor:
            noun = "case" if len(matches) == 1 else "cases"
            return f"{len(matches)} similar archive {noun} confirmed as {label} (closest match {top_sim:.1%})"
        return f"{len(matches)} Visual RAG neighbor(s) with dx={code.upper()} (top {top_sim:.1%})"
    cf = rag.get("counterfactual_neighbor")
    if isinstance(cf, dict) and cf.get("dx") == code:
        cf_sim = float(cf.get("cosine_similarity", 0.0))
        if is_doctor:
            return f"Similar archive comparison case at {cf_sim:.1%} visual match"
        return f"Counterfactual boundary neighbor at {cf_sim:.1%} similarity"
    return None


def build_deterministic_structured_output(ctx: CopilotContext) -> CopilotStructuredOutput:
    """Synthesizes a 100% policy-aligned CopilotStructuredOutput solely from verified model telemetry."""
    is_doctor = ctx.persona == "doctor"
    urgency = _urgency_for_context(ctx)
    top_label = CLASS_DISPLAY_NAMES.get(ctx.predicted_class, ctx.predicted_class.upper())

    if ctx.risk_flags:
        risk_names = ", ".join(
            f"{CLASS_DISPLAY_NAMES.get(f, f.upper())} ({ctx.class_probabilities.get(f, 0.0):.1%})"
            for f in ctx.risk_flags
        )
        if ctx.is_inconclusive:
            headline = (
                f"Urgent dermatology evaluation recommended: high-risk alert triggered for {risk_names}; "
                f"leading category confidence ({ctx.confidence:.1%}) is also inconclusive."
                if is_doctor
                else f"Urgent dermatology evaluation recommended: high-risk threshold crossed for {risk_names}; "
                f"top-1 confidence ({ctx.confidence:.1%}) is also inconclusive."
            )
        else:
            headline = (
                f"Urgent dermatology evaluation recommended: high-risk alert triggered for {risk_names}."
                if is_doctor
                else f"Urgent dermatology evaluation recommended: independent high-risk threshold crossed for {risk_names}."
            )
    elif ctx.is_inconclusive:
        headline = (
            f"Inconclusive assessment ({top_label} at {ctx.confidence:.1%}); "
            "direct clinician evaluation is required."
            if is_doctor
            else f"Inconclusive screening ({top_label} at {ctx.confidence:.1%} calibrated confidence); "
            "direct clinician evaluation is required."
        )
    else:
        headline = (
            f"Leading category is {top_label} ({ctx.confidence:.1%}) with no high-risk alerts triggered."
            if is_doctor
            else f"Primary calibrated category is {top_label} ({ctx.confidence:.1%}) with no high-risk escalation flags crossed."
        )

    # Differential considerations (top 2 ranked + any active risk flag not in top 2)
    ranked = list(ctx.class_probabilities.items())
    selected_codes = [code for code, _ in ranked[:2]]
    for flag in ctx.risk_flags:
        if flag not in selected_codes and len(selected_codes) < 3:
            selected_codes.append(flag)

    differentials: List[DifferentialConsideration] = []
    for idx, code in enumerate(selected_codes):
        prob = ctx.class_probabilities.get(code, 0.0)
        name = CLASS_DISPLAY_NAMES.get(code, code.upper())
        if is_doctor:
            if code in ctx.risk_flags:
                rationale = (
                    f"{name} crossed its independent high-risk alert threshold "
                    f"at {prob:.1%} estimated likelihood and warrants priority examination."
                )
            elif idx == 0:
                rationale = f"{name} is the leading dermoscopic category at {prob:.1%} estimated likelihood."
            else:
                rationale = f"{name} remains a competing differential consideration at {prob:.1%} estimated likelihood."
            evidence_parts = [f"Estimated likelihood {prob:.1%}"]
        else:
            if code in ctx.risk_flags:
                rationale = (
                    f"{name} ({code}) exceeded its independent high-risk sensitivity threshold "
                    f"at {prob:.1%} calibrated probability and cannot be excluded."
                )
            elif idx == 0:
                rationale = (
                    f"{name} ({code}) is the highest-ranked calibrated category at {prob:.1%} probability."
                )
            else:
                rationale = (
                    f"{name} ({code}) remains a competing differential diagnosis at {prob:.1%} calibrated probability."
                )
            evidence_parts = [f"Calibrated probability {prob:.1%}"]
        rag_note = _rag_evidence_for_class(ctx, code)
        if rag_note:
            evidence_parts.append(rag_note)
        differentials.append(
            DifferentialConsideration(
                class_code=code,  # type: ignore[arg-type]
                rationale=rationale,
                supporting_evidence="; ".join(evidence_parts),
            )
        )

    # Spatial grounding summary
    sal = ctx.saliency_summary
    if sal.get("available"):
        region = sal.get("region_label", "evaluated lesion area" if is_doctor else "evaluated field")
        area_pct = float(sal.get("focus_area_ratio", 0.0)) * 100.0
        if is_doctor:
            spatial_summary = (
                f"Automated image focus concentrates in the {region} ({area_pct:.1f}% of the dermoscopic view)."
            )
            if sal.get("edge_artifact_risk"):
                spatial_summary += " Focus lies near the image border; check framing, hair, or peripheral shadowing."
        else:
            spatial_summary = (
                f"Spatial attribution concentrates in the {region} covering {area_pct:.1f}% of the 224x224 field."
            )
            if sal.get("is_ensemble") and sal.get("spatial_cosine_similarity") is not None:
                cos_val = float(sal["spatial_cosine_similarity"])
                iou_val = float(sal.get("hotspot_iou") or 0.0)
                spatial_summary += (
                    f" DINOv2-LoRA and ConvNeXt-Tiny spatial cosine agreement is {cos_val:.1%} (hotspot IoU {iou_val:.1%})."
                )
            if sal.get("edge_artifact_risk"):
                spatial_summary += " Peak activation lies near the image border; inspect for vignette or framing artifacts."
    else:
        spatial_summary = (
            "Image focus overlay is unavailable for this image; inspect the full dermoscopic view directly."
            if is_doctor
            else "Grad-CAM spatial attribution is unavailable for this run; inspect the full 224x224 field."
        )

    # Visual RAG summary
    rag = ctx.visual_rag_summary
    if rag.get("available"):
        n_count = int(rag.get("neighbor_count", 0))
        agree = int(rag.get("agreement_count", 0))
        top_sim = float(rag.get("top_similarity", 0.0))
        if is_doctor:
            rag_summary = (
                f"Compared against {n_count} similar confirmed archive cases "
                f"(closest visual match {top_sim:.1%}; {agree} of {n_count} share {top_label})."
            )
            if rag.get("has_high_risk_neighbor"):
                hr_names = ", ".join(
                    CLASS_DISPLAY_NAMES.get(c, c.upper()) for c in rag.get("high_risk_neighbor_classes", [])
                )
                rag_summary += f" Archive advisory: visually similar cases include confirmed {hr_names}."
            if rag.get("is_ood_low_density"):
                rag_summary += " Unusual visual pattern compared with archive cases; rely on direct clinical examination."
        else:
            rag_summary = (
                f"Visual RAG retrieved {n_count} lesion-deduplicated HAM10000 neighbors "
                f"(top cosine similarity {top_sim:.1%}; {agree} of {n_count} match {ctx.predicted_class.upper()})."
            )
            if rag.get("has_high_risk_neighbor"):
                hr_classes = ", ".join(c.upper() for c in rag.get("high_risk_neighbor_classes", []))
                rag_summary += f" Reference advisory: visually similar neighbors include confirmed high-risk lesions ({hr_classes})."
            if rag.get("is_ood_low_density"):
                rag_summary += " Low embedding neighborhood density detected; treat automated scores with heightened caution."
    else:
        rag_summary = (
            "Archive case comparison was unavailable for this analysis."
            if is_doctor
            else str(rag.get("reason") or "Visual RAG reference atlas was unavailable for this analysis.")
        )

    # ABCDE deterministic descriptors (explicitly non-hallucinatory without VLM pixel inspection)
    note_context = (
        f"Patient/clinician context provided: \"{ctx.sanitized_clinical_note}\""
        if ctx.sanitized_clinical_note
        else "No prior longitudinal evolution or clinical history was provided."
    )
    if is_doctor:
        abcde = ABCDEDescriptors(
            asymmetry="Assess two-axis symmetry of lesion outline and internal pigment or vascular pattern directly under dermoscopy.",
            border="Check border regularity, scalloping, or abrupt peripheral cutoff across the lesion margin.",
            color="Evaluate color uniformity versus multiple shades (light/dark brown, black, red, or blue-white tones).",
            diameter_or_structures=(
                f"Measure physical lesion diameter directly on the patient; "
                f"automated focus centers on the {sal.get('region_label', 'lesion area')}."
            ),
            evolution_context=note_context,
        )
    else:
        abcde = ABCDEDescriptors(
            asymmetry="Visual morphology requires direct clinician inspection (deterministic fallback active; VLM pixel critique unavailable).",
            border="Inspect lesion border regularity and abrupt pigment cutoff directly on the 224x224 dermoscopic crop and Grad-CAM overlay.",
            color="Verify pigment homogeneity versus polychromy (brown, black, red, blue-white veil) under dermoscopy.",
            diameter_or_structures=(
                f"True millimeter diameter cannot be measured from pixels without a calibrated scale; "
                f"model hotspot centers on the {sal.get('region_label', 'evaluated lesion area')}."
            ),
            evolution_context=note_context,
        )

    conflict_brief = None
    if ctx.persona == "ml_reviewer":
        eb = ctx.ensemble_breakdown
        if eb:
            vit_cls = str(eb.get("vit_predicted_class", "")).upper()
            vit_conf = float(eb.get("vit_confidence", 0.0))
            cnn_cls = str(eb.get("cnn_predicted_class", "")).upper()
            cnn_conf = float(eb.get("cnn_confidence", 0.0))
            js_bits = float(eb.get("js_divergence_bits", 0.0))
            status = "Branch disagreement" if ctx.branch_conflict_detected else "Branches aligned"
            conflict_brief = (
                f"{status} (JS divergence {js_bits:.4f} bits): DINOv2-LoRA predicted {vit_cls} ({vit_conf:.1%}) "
                f"while ConvNeXt-Tiny predicted {cnn_cls} ({cnn_conf:.1%})."
            )
            cf = rag.get("counterfactual_neighbor")
            if isinstance(cf, dict):
                conflict_brief += (
                    f" Closest counterfactual neighbor is {str(cf.get('dx', '')).upper()} "
                    f"at {float(cf.get('cosine_similarity', 0.0)):.1%} cosine similarity."
                )
        elif ctx.branch_conflict_detected:
            conflict_brief = "Branch divergence detected across architectures; inspect per-track probabilities."

    note_draft = None
    if is_doctor:
        flag_names = ", ".join(CLASS_DISPLAY_NAMES.get(f, f.upper()) for f in ctx.risk_flags)
        flag_text = f"High-risk alerts: {flag_names}." if ctx.risk_flags else "No high-risk alert thresholds crossed."
        note_draft = (
            f"DermaAI Triage Support: Leading category {top_label} ({ctx.confidence:.1%}). "
            f"{flag_text} Recommended action: {urgency.replace('_', ' ')}. Direct dermoscopic examination performed."
        )

    caveats = [
        "Research prototype output only — not a diagnosis or a certified medical device.",
        "Clinical management requires direct dermatoscopic examination and patient history correlation.",
    ]
    if ctx.is_inconclusive:
        caveats.append(
            f"Model certainty ({ctx.confidence:.1%}) is below the minimum certainty cutoff; direct clinician evaluation is required."
            if is_doctor
            else f"Model certainty ({ctx.confidence:.1%}) is below the global inconclusive threshold; direct clinician evaluation is required."
        )
    if ctx.quality_warning and ctx.blur_score is not None:
        caveats.append(
            "Image focus appears slightly soft; verify fine dermoscopic structures directly."
            if is_doctor
            else f"Borderline image sharpness (Laplacian {ctx.blur_score:.1f} < 35.0); verify focus visually."
        )
    if not ctx.risk_flags:
        caveats.append("Absence of high-risk alerts does not rule out malignancy.")

    return CopilotStructuredOutput(
        urgency_tier=urgency,
        headline=headline[:240],
        abcde_observations=abcde,
        differential_synthesis=differentials,
        spatial_grounding_summary=spatial_summary[:800],
        rag_evidence_summary=rag_summary[:800],
        reviewer_conflict_brief=conflict_brief[:1000] if conflict_brief else None,
        clinician_note_draft=note_draft[:1000] if note_draft else None,
        safety_caveats=caveats[:5],
    )
