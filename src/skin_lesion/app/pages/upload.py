"""Upload, validate and predict using the configured PredictionService with persona-tailored views."""
import hashlib
import html
import io
import time
from typing import Any, Optional

import streamlit as st
from PIL import Image

from skin_lesion.app.auth import require_role
from skin_lesion.app.components import (
    CLASS_CLINICAL_LABELS,
    RISK_LABELS,
    plain_language_takeaway,
    probability_chart,
    render_analysis_context,
    section,
)
from skin_lesion.app.context import analysis_view, current_context, set_upload_context
from skin_lesion.app.services import (
    MODEL_TRACKS,
    REVIEWER_TRACK_IDS,
    compute_case_saliency_report,
    extract_dinov2_query_embedding,
    get_prediction_service,
    get_track,
    get_visual_rag_index,
    is_track_bundle_available,
)
from skin_lesion.dataclasses import PredictionResult, UserRecord
from skin_lesion.exceptions import QualityGateError
from skin_lesion.inference.decision_policy import DecisionPolicy
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.inference.saliency import SaliencyReport, render_heatmap_overlay


def _render_quality_badge_for_persona(
    passed: bool,
    reason: Optional[str],
    blur: float,
    gate: QualityGate,
    is_reviewer: bool,
) -> None:
    if not passed:
        st.markdown(
            f'<div class="risk-box">Quality gate rejected · {html.escape(reason or "Image validation failed")}</div>',
            unsafe_allow_html=True,
        )
        return
    borderline = blur < gate.blur_warning_threshold
    if is_reviewer:
        if borderline:
            st.markdown(
                f'<div class="amber-box"><strong>QualityGate WARN · Laplacian variance {blur:.2f}</strong><br>'
                f'Pass floor ≥ {gate.blur_threshold:.1f} · Advisory floor ≥ {gate.blur_warning_threshold:.1f}. '
                f'Borderline focus permitted to proceed.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="green-box"><strong>QualityGate PASS · Laplacian variance {blur:.2f}</strong> '
                f'(floor ≥ {gate.blur_threshold:.1f}, advisory ≥ {gate.blur_warning_threshold:.1f})</div>',
                unsafe_allow_html=True,
            )
    else:
        if borderline:
            st.markdown(
                '<div class="amber-box"><strong>Image quality: Borderline focus</strong><br>'
                'Review the dermoscopic preview carefully; triage analysis is allowed to continue.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="green-box"><strong>Image quality: Passed</strong> · suitable for triage screening</div>',
                unsafe_allow_html=True,
            )


def _render_doctor_result(result: PredictionResult, view: dict[str, Any]) -> None:
    predicted = html.escape(str(result.predicted_class))
    label = html.escape(
        CLASS_CLINICAL_LABELS.get(result.predicted_class, str(result.predicted_class).upper())
    )
    st.markdown('<div class="section-heading"><span>CLINICAL TRIAGE SUMMARY</span></div>', unsafe_allow_html=True)
    result_heading = (
        "TOP CLASS RANKING · INCONCLUSIVE — CLINICIAN REVIEW REQUIRED"
        if result.is_inconclusive
        else "PRIMARY TRIAGE CATEGORY"
    )
    st.markdown(
        f'<div class="result-card"><div class="metric-label">{result_heading}</div>'
        f'<div class="result-class">{label}</div>'
        f'<div class="result-meta">{predicted} &nbsp;·&nbsp; {result.confidence:.1%} calibrated confidence</div></div>',
        unsafe_allow_html=True,
    )

    if result.is_inconclusive:
        st.markdown(
            '<div class="amber-box"><strong>Inconclusive result</strong> · model certainty is below the '
            'clinical triage floor. Direct dermatologist examination is required.</div>',
            unsafe_allow_html=True,
        )

    for flag in result.risk_flags:
        name = html.escape(RISK_LABELS.get(flag, str(flag).upper()))
        prob = float(result.class_probabilities.get(flag, 0.0))
        st.markdown(
            f'<div class="risk-box"><strong>High-risk alert · {name} ({prob:.1%})</strong><br>'
            '<span>Crossed independent sensitivity threshold regardless of top-1 ranking. Not a diagnosis.</span></div>',
            unsafe_allow_html=True,
        )
    if not result.risk_flags:
        st.markdown(
            '<div class="surface-card muted">No configured high-risk escalation threshold (melanoma, BCC, AKIEC) '
            'was crossed. This does not rule out malignancy.</div>',
            unsafe_allow_html=True,
        )

    takeaway = plain_language_takeaway(view)
    st.markdown(
        f'<div class="takeaway-card"><div class="metric-label">PLAIN-LANGUAGE TAKEAWAY</div>'
        f'<div style="margin-top:4px">{html.escape(takeaway)}</div></div>',
        unsafe_allow_html=True,
    )

    section("TOP-3 DIFFERENTIAL RANKING", "Calibrated probabilities")
    ordered = sorted(result.class_probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)[:3]
    for cls, probability in ordered:
        value = max(0.0, min(1.0, float(probability)))
        width = value * 100
        color = "#F5F5F5" if cls == result.predicted_class else "#71717A"
        cls_title = CLASS_CLINICAL_LABELS.get(cls, str(cls))
        st.markdown(
            f'<div class="prob-row"><span>{html.escape(str(cls))}</span>'
            f'<div class="prob-track"><div class="prob-fill" style="width:{width:.3f}%;background:{color}"></div></div>'
            f'<b>{float(probability):.1%}</b></div>'
            f'<div class="muted" style="font-size:11px;margin:-2px 0 6px">{html.escape(cls_title)}</div>',
            unsafe_allow_html=True,
        )


def _render_reviewer_telemetry(
    result: PredictionResult,
    elapsed: float,
    service: Any,
    dimensions: tuple[int, int],
) -> None:
    bundle = getattr(service, "model_bundle", None)
    gate = getattr(service, "quality_gate", None) or QualityGate()
    policy = getattr(service, "decision_policy", None) or DecisionPolicy()

    global_thresh = float(getattr(bundle, "global_confidence_threshold", 0.35))
    high_risk_thresh = dict(
        getattr(bundle, "high_risk_thresholds", {"mel": 0.20, "bcc": 0.20, "akiec": 0.20})
    )
    temperature = float(getattr(bundle, "temperature", 1.0))
    backbone_name = str(getattr(bundle, "backbone_name", "dinov2_vits14"))
    is_ensemble = bool(getattr(bundle, "is_ensemble", False))
    use_lora = bool(getattr(bundle, "use_lora", False))
    if is_ensemble:
        lora_desc = (
            f"Late-fusion soft voting ({getattr(bundle, 'vit_weight', 0.5):.2f} ViT-LoRA + "
            f"{getattr(bundle, 'cnn_weight', 0.5):.2f} ConvNeXt-Tiny)"
        )
    elif use_lora:
        lora_desc = f"LoRA enabled (r={getattr(bundle, 'lora_rank', 8)}, α={getattr(bundle, 'lora_alpha', 16.0)})"
    else:
        lora_desc = "Frozen backbone + linear head"
    device_str = str(getattr(service, "device", "cpu"))
    member_breakdown = getattr(service, "last_member_breakdown", None)

    st.markdown('<div class="section-heading"><span>MODEL TELEMETRY &amp; DECISION TRACE</span></div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Top-1 prediction", f"{result.predicted_class.upper()} ({result.confidence:.1%})")
    m2.metric("Latency", f"{elapsed * 1000.0:.1f} ms")
    m3.metric("Blur score (Laplacian)", f"{result.blur_score:.2f}")
    m4.metric("Temperature (T)", f"{temperature:.4f}")

    ensemble_note = (
        f"Live ViT+CNN late fusion · Top-1 agreement={'YES' if member_breakdown['top1_agreement'] else 'DISAGREE'} · "
        f"Jensen-Shannon divergence={member_breakdown['js_divergence_bits']:.4f} bits"
        if member_breakdown
        else "Single-backbone track (select 'ViT + CNN Ensemble' in the sidebar for live ViT vs. CNN breakdown)"
    )
    st.markdown(
        '<div class="telemetry-card">'
        '<div class="metric-label">BUNDLE &amp; ARCHITECTURE METADATA</div>'
        f'<div class="doc-meta" style="margin-top:6px">'
        f'Model version: {html.escape(str(result.model_version or "Unavailable"))} · '
        f'Backbone: {html.escape(backbone_name)} ({html.escape(lora_desc)}) · '
        f'Device: {html.escape(device_str)} · '
        f'Input resolution: {dimensions[0]}×{dimensions[1]} px (gate min {gate.min_width}×{gate.min_height} px)<br>'
        f'Config SHA-256: {html.escape(str(result.config_hash or "Unavailable"))}<br>'
        f'Ensemble telemetry: {html.escape(ensemble_note)}'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    if member_breakdown:
        section(
            "LIVE ViT vs. CNN ENSEMBLE BREAKDOWN",
            "Per-architecture calibrated probabilities before 0.50 / 0.50 late-fusion soft voting",
        )
        ec1, ec2, ec3 = st.columns(3)
        ec1.metric(
            "DINOv2-LoRA (ViT branch)",
            f"{str(member_breakdown['vit_predicted_class']).upper()} · {member_breakdown['vit_confidence']:.1%}",
        )
        ec2.metric(
            "ConvNeXt-Tiny (CNN branch)",
            f"{str(member_breakdown['cnn_predicted_class']).upper()} · {member_breakdown['cnn_confidence']:.1%}",
        )
        ec3.metric(
            "Architectural agreement",
            "Agree" if member_breakdown["top1_agreement"] else "Disagree",
            delta=f"JS div {member_breakdown['js_divergence_bits']:.3f} bits",
        )
        vit_probs = member_breakdown["vit_probabilities"]
        cnn_probs = member_breakdown["cnn_probabilities"]
        ens_rows = []
        for cls, fused_p in sorted(result.class_probabilities.items(), key=lambda kv: float(kv[1]), reverse=True):
            pv = float(vit_probs.get(cls, 0.0))
            pc = float(cnn_probs.get(cls, 0.0))
            ens_rows.append({
                "Class": cls,
                "DINOv2-LoRA (ViT)": f"{pv:.2%}",
                "ConvNeXt-Tiny (CNN)": f"{pc:.2%}",
                "|ViT − CNN| Spread": f"{abs(pv - pc):.2%}",
                "Fused Ensemble (0.5/0.5)": f"{float(fused_p):.2%}",
            })
        st.dataframe(ens_rows, hide_index=True, width="stretch")

    trace = policy.explain(
        probs=result.class_probabilities,
        global_thresh=global_thresh,
        risk_thresh=high_risk_thresh,
    )
    section("DECISION POLICY RULE TRACE", "Exact comparisons executed by DecisionPolicy")
    trace_rows = [
        {
            "Rule": r["rule"],
            "Class": r["target"],
            "Calibrated Prob": f"{r['probability']:.4f}",
            "Comparison": f"{r['operator']} {r['threshold']:.4f}",
            "Triggered": "YES" if r["triggered"] else "no",
            "Outcome": r["effect"],
        }
        for r in trace["rules"]
    ]
    st.dataframe(trace_rows, hide_index=True, width="stretch")

    section("FULL CALIBRATED PROBABILITY DISTRIBUTION", "Temperature-scaled softmax output across all 7 classes")
    prob_rows = [
        {
            "Rank": idx + 1,
            "Class": cls,
            "Description": CLASS_CLINICAL_LABELS.get(cls, cls),
            "Probability": f"{float(prob):.4f}",
            "Percent": f"{float(prob):.2%}",
            "High-Risk Cutoff": f"{high_risk_thresh[cls]:.4f}" if cls in high_risk_thresh else "—",
        }
        for idx, (cls, prob) in enumerate(
            sorted(result.class_probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
        )
    ]
    st.dataframe(prob_rows, hide_index=True, width="stretch")
    probability_chart(result.class_probabilities, height=220)


def _render_cross_model_comparison(payload: bytes) -> None:
    """Runs or displays a side-by-side comparison across all 4 model tracks on the current image."""
    with st.expander("Compare All 4 Model Tracks on This Image (Baseline vs. ConvNeXt vs. LoRA vs. Ensemble)"):
        if st.button("Run 4-track comparison on this image", key="run_4_track_compare_btn"):
            rows = []
            for tid in REVIEWER_TRACK_IDS:
                track = MODEL_TRACKS[tid]
                if not is_track_bundle_available(tid):
                    continue
                try:
                    t0 = time.perf_counter()
                    srv = get_prediction_service(track_id=tid)
                    res = srv.predict(payload)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    rows.append({
                        "Track": track.display_name.split("·")[0].strip(),
                        "Version": res.model_version,
                        "Top-1 Class": res.predicted_class.upper(),
                        "Confidence": f"{res.confidence:.1%}",
                        "Inconclusive": "YES" if res.is_inconclusive else "no",
                        "High-Risk Flags": ", ".join(res.risk_flags) if res.risk_flags else "—",
                        "p(mel)": f"{res.class_probabilities.get('mel', 0.0):.1%}",
                        "p(bcc)": f"{res.class_probabilities.get('bcc', 0.0):.1%}",
                        "p(akiec)": f"{res.class_probabilities.get('akiec', 0.0):.1%}",
                        "Latency": f"{dt_ms:.1f} ms",
                    })
                except Exception as exc:
                    rows.append({
                        "Track": track.display_name.split("·")[0].strip(),
                        "Version": track.version_tag,
                        "Top-1 Class": f"Error: {exc}",
                        "Confidence": "—",
                        "Inconclusive": "—",
                        "High-Risk Flags": "—",
                        "p(mel)": "—",
                        "p(bcc)": "—",
                        "p(akiec)": "—",
                        "Latency": "—",
                    })
            if rows:
                st.dataframe(rows, hide_index=True, width="stretch")


def _format_patient_site(neighbor: Any) -> str:
    tokens = []
    if neighbor.age is not None:
        tokens.append(f"{int(round(neighbor.age))}y")
    if neighbor.sex and neighbor.sex.lower() != "unknown":
        tokens.append(neighbor.sex)
    if neighbor.localization and neighbor.localization.lower() != "unknown":
        tokens.append(neighbor.localization)
    return " · ".join(tokens) if tokens else "Anatomical metadata unavailable"


def _render_doctor_saliency_panel(
    saliency_report: Optional[SaliencyReport],
    result: PredictionResult,
    key_prefix: str = "upload",
) -> None:
    if saliency_report is None:
        return

    section(
        "VISUAL FOCUS & DERMOSCOPIC SALIENCY (GRAD-CAM)",
        "Class-discriminative spatial attribution on the 224×224 evaluated field · not a lesion segmentation boundary",
    )

    primary = saliency_report.primary
    secondary = saliency_report.secondary
    active_map = primary

    if secondary is not None:
        p_title = CLASS_CLINICAL_LABELS.get(primary.target_class, primary.target_class.upper())
        s_title = CLASS_CLINICAL_LABELS.get(secondary.target_class, secondary.target_class.upper())
        sec_tag = (
            "High-risk alert focus"
            if secondary.role_label == "competing_high_risk"
            else "Differential (#2) focus"
        )
        options = [
            f"Primary category: {p_title} ({primary.target_probability:.1%})",
            f"{sec_tag}: {s_title} ({secondary.target_probability:.1%})",
        ]
        choice = st.radio(
            "Inspect spatial attribution for",
            options=options,
            horizontal=True,
            key=f"doc_saliency_target_{key_prefix}",
        )
        if choice == options[1]:
            active_map = secondary

    c_left, c_right = st.columns(2)
    with c_left:
        st.image(saliency_report.crop_image, width="stretch")
        st.caption("Evaluated 224 × 224 center-cropped dermoscopic field")
    with c_right:
        overlay_img = render_heatmap_overlay(saliency_report.crop_image, active_map.fused_heatmap)
        st.image(overlay_img, width="stretch")
        target_label = CLASS_CLINICAL_LABELS.get(active_map.target_class, active_map.target_class.upper())
        method_tag = "ViT + CNN consensus Grad-CAM" if saliency_report.is_ensemble else "Grad-CAM focus overlay"
        st.caption(
            f"{method_tag} for {target_label} ({active_map.target_class}) · "
            f"hotspot covers {active_map.focus_area_ratio:.0%} of field (white contour ≥ 55%)"
        )

    if saliency_report.is_ensemble and active_map.spatial_cosine_similarity is not None:
        cos_sim = active_map.spatial_cosine_similarity
        agreement_msg = (
            f"High spatial agreement ({cos_sim:.0%} cosine overlap) between DINOv2-LoRA and ConvNeXt-Tiny focus regions."
            if cos_sim >= 0.70
            else f"Moderate/complementary spatial overlap ({cos_sim:.0%}) between global ViT patches and local CNN features."
        )
        st.caption(f"Architectural consensus: {agreement_msg}")


def _render_reviewer_saliency_inspector(
    saliency_report: Optional[SaliencyReport],
    result: PredictionResult,
    key_prefix: str = "upload",
) -> None:
    if saliency_report is None:
        return

    subtitle = (
        "DINOv2-LoRA (16×16 patch Grad-CAM + Token-CAM) · ConvNeXt-Tiny (7×7 Stage-3 Grad-CAM) · 0.50/0.50 Late Fusion"
        if saliency_report.is_ensemble
        else f"Method: {saliency_report.method} · class-discriminative spatial activation"
    )
    section("GRAD-CAM SPATIAL ATTRIBUTION & BRANCH DECOMPOSITION", subtitle)

    primary = saliency_report.primary
    secondary = saliency_report.secondary
    active_map = primary

    if secondary is not None:
        p_title = CLASS_CLINICAL_LABELS.get(primary.target_class, primary.target_class.upper())
        s_title = CLASS_CLINICAL_LABELS.get(secondary.target_class, secondary.target_class.upper())
        sec_role = (
            "Flagged high-risk competitor"
            if secondary.role_label == "competing_high_risk"
            else "Rank #2 contrastive competitor"
        )
        options = [
            f"Top-1 predicted: {primary.target_class.upper()} · {p_title} ({primary.target_probability:.2%})",
            f"{sec_role}: {secondary.target_class.upper()} · {s_title} ({secondary.target_probability:.2%})",
        ]
        choice = st.selectbox(
            "Target class for gradient attribution",
            options=options,
            index=0,
            key=f"rev_saliency_target_{key_prefix}",
        )
        if choice == options[1]:
            active_map = secondary

    sm1, sm2, sm3, sm4 = st.columns(4)
    sm1.metric("Attributed class", f"{active_map.target_class.upper()} ({active_map.target_probability:.1%})")
    sm2.metric("Hotspot area (≥0.50)", f"{active_map.focus_area_ratio:.1%}")
    if saliency_report.is_ensemble and active_map.spatial_cosine_similarity is not None:
        sm3.metric("ViT–CNN spatial cosine", f"{active_map.spatial_cosine_similarity:.4f}")
        sm4.metric("ViT–CNN hotspot IoU", f"{(active_map.hotspot_iou or 0.0):.4f}")
    else:
        grid_desc = (
            f"{saliency_report.vit_grid_size[0]}×{saliency_report.vit_grid_size[1]} patches"
            if saliency_report.vit_grid_size
            else (
                f"{saliency_report.cnn_grid_size[0]}×{saliency_report.cnn_grid_size[1]} cells"
                if saliency_report.cnn_grid_size
                else "224×224"
            )
        )
        sm3.metric("Native resolution", grid_desc)
        sm4.metric("Peak (x, y)", f"({active_map.peak_xy[0]:.2f}, {active_map.peak_xy[1]:.2f})")

    if saliency_report.is_ensemble and active_map.vit_heatmap is not None and active_map.cnn_heatmap is not None:
        col_vit, col_cnn, col_fused = st.columns(3)
        with col_vit:
            st.image(render_heatmap_overlay(saliency_report.crop_image, active_map.vit_heatmap), width="stretch")
            st.caption("DINOv2-LoRA · 16×16 patch Grad-CAM + Token-CAM")
        with col_cnn:
            st.image(render_heatmap_overlay(saliency_report.crop_image, active_map.cnn_heatmap), width="stretch")
            st.caption("ConvNeXt-Tiny · 7×7 Stage-3 spatial Grad-CAM")
        with col_fused:
            st.image(render_heatmap_overlay(saliency_report.crop_image, active_map.fused_heatmap), width="stretch")
            st.caption(
                f"Late-Fusion Consensus (0.50 ViT + 0.50 CNN) · peak ({active_map.peak_xy[0]:.2f}, {active_map.peak_xy[1]:.2f})"
            )
    else:
        col_raw, col_cam = st.columns(2)
        with col_raw:
            st.image(saliency_report.crop_image, width="stretch")
            st.caption("Evaluated 224 × 224 center-cropped field")
        with col_cam:
            st.image(render_heatmap_overlay(saliency_report.crop_image, active_map.fused_heatmap), width="stretch")
            st.caption(
                f"{saliency_report.method} overlay · peak ({active_map.peak_xy[0]:.2f}, {active_map.peak_xy[1]:.2f})"
            )
    st.caption(
        "Shortcut & artifact audit: verify that high-activation contours (white outline ≥ 55%) center on lesion "
        "structures rather than peripheral vignette borders, ruler markings, or hair occlusion."
    )


def _render_doctor_visual_rag_atlas(result: PredictionResult, query_embedding: Any) -> None:
    rag_index = get_visual_rag_index()
    if rag_index is None or query_embedding is None:
        return
    try:
        rag_res = rag_index.query(
            query_embedding=query_embedding,
            predicted_class=result.predicted_class,
            class_probabilities=result.class_probabilities,
            k=3,
            deduplicate_lesions=True,
            exclude_exact_self_match=True,
        )
    except Exception:
        return
    if not rag_res.neighbors:
        return

    section(
        "SIMILAR REFERENCE CASES (HAM10000 CLINICAL ATLAS)",
        "Top-3 distinct reference lesions by DINOv2 visual similarity · deduplicated by lesion_id",
    )

    if rag_res.is_ood_low_density:
        st.markdown(
            '<div class="amber-box"><strong>Low visual similarity to reference atlas</strong> · '
            f'closest HAM10000 match is only {rag_res.top_similarity:.0%}. '
            'The uploaded lesion may represent an atypical presentation or acquisition artifact.</div>',
            unsafe_allow_html=True,
        )
    elif rag_res.has_high_risk_neighbor and result.predicted_class not in ("mel", "bcc", "akiec"):
        hr_names = ", ".join(RISK_LABELS.get(c, c.upper()) for c in rag_res.high_risk_neighbor_classes)
        st.markdown(
            f'<div class="amber-box"><strong>Atlas divergence advisory</strong> · '
            f'one or more visually similar reference lesions were confirmed as <b>{html.escape(hr_names)}</b>. '
            'Inspect the comparative dermoscopy features below carefully.</div>',
            unsafe_allow_html=True,
        )
    else:
        pred_label = CLASS_CLINICAL_LABELS.get(result.predicted_class, result.predicted_class.upper())
        st.caption(
            f"Atlas consensus: {rag_res.agreement_count} of {len(rag_res.neighbors)} visually similar reference "
            f"lesions share the primary category ({pred_label})."
        )

    cols = st.columns(len(rag_res.neighbors))
    for col, nb in zip(cols, rag_res.neighbors):
        with col:
            nb_img = rag_index.load_neighbor_image(nb.image_id)
            if nb_img is not None:
                st.image(nb_img, width="stretch")
            dx_title = CLASS_CLINICAL_LABELS.get(nb.dx, nb.dx.upper())
            is_hr = nb.dx in ("mel", "bcc", "akiec")
            badge_color = "#FCA5A5" if is_hr else "#5EEAD4"
            st.markdown(
                f'<div class="surface-card" style="margin-top:4px">'
                f'<div class="doc-meta" style="color:{badge_color};font-weight:700">'
                f'#{nb.rank} · {html.escape(nb.similarity_tier.upper())} ({nb.cosine_similarity:.0%})</div>'
                f'<div style="font-weight:650;font-size:13.5px;margin:4px 0 2px">{html.escape(dx_title)}</div>'
                f'<div class="doc-meta">{html.escape(nb.dx_type_label)}</div>'
                f'<div class="muted" style="font-size:11.5px;margin-top:3px">'
                f'{html.escape(_format_patient_site(nb))} · Lesion {html.escape(nb.lesion_id)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


def _render_reviewer_visual_rag_inspector(result: PredictionResult, query_embedding: Any) -> None:
    rag_index = get_visual_rag_index()
    if rag_index is None or query_embedding is None:
        return

    section(
        "VISUAL RAG · EMBEDDING NEIGHBORHOOD & COUNTERFACTUAL INSPECTOR",
        f"L2-normalized 384-d cosine search over {rag_index.num_records} HAM10000 lesions ({rag_index.backbone_id})",
    )
    rc1, rc2 = st.columns([1, 2])
    k_val = rc1.selectbox("Top-K neighbors (unique lesions)", [3, 5, 8], index=1, key="rag_reviewer_k")
    cls_options = ["All classes", "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    cls_choice = rc2.selectbox("Filter reference class", cls_options, index=0, key="rag_reviewer_cls")
    cls_filter = None if cls_choice == "All classes" else cls_choice

    try:
        rag_res = rag_index.query(
            query_embedding=query_embedding,
            predicted_class=result.predicted_class,
            class_probabilities=result.class_probabilities,
            k=int(k_val),
            class_filter=cls_filter,
            deduplicate_lesions=True,
            exclude_exact_self_match=True,
        )
    except Exception as exc:
        st.warning(f"Visual RAG query could not be completed: {exc}")
        return

    if not rag_res.neighbors:
        st.caption("No matching reference lesions found in the embedding index.")
        return

    km1, km2, km3, km4 = st.columns(4)
    km1.metric("Top-1 cosine similarity", f"{rag_res.top_similarity:.4f}")
    km2.metric(f"Mean Top-{len(rag_res.neighbors)} similarity", f"{rag_res.mean_similarity:.4f}")
    km3.metric(
        "Neighborhood class agreement",
        f"{rag_res.agreement_count}/{len(rag_res.neighbors)} ({rag_res.agreement_ratio:.0%})",
    )
    km4.metric(
        "Embedding density",
        "LOW (OOD warning)" if rag_res.is_ood_low_density else "In-distribution",
    )

    if rag_res.weighted_class_votes:
        votes_str = " · ".join(f"{cls}: {w:.1%}" for cls, w in rag_res.weighted_class_votes.items())
        st.caption(f"Similarity-weighted k-NN class vote distribution · {votes_str}")

    preview_neighbors = rag_res.neighbors[: min(4, len(rag_res.neighbors))]
    img_cols = st.columns(len(preview_neighbors))
    for col, nb in zip(img_cols, preview_neighbors):
        with col:
            nb_img = rag_index.load_neighbor_image(nb.image_id)
            if nb_img is not None:
                st.image(nb_img, width="stretch")
            oof_tag = (
                f"OOF: {nb.oof_predicted_class} ({'✓' if nb.oof_correct else '✗'})"
                if nb.oof_predicted_class
                else "OOF: —"
            )
            st.caption(
                f"#{nb.rank} `{nb.image_id}` (`{nb.lesion_id}`) · GT=`{nb.dx}` · "
                f"cos={nb.cosine_similarity:.4f} · {oof_tag}"
            )

    table_rows = []
    for nb in rag_res.neighbors:
        oof_status = "—"
        if nb.oof_correct is True:
            oof_status = f"✓ Correct ({nb.oof_predicted_class} · {nb.oof_confidence:.1%})" if nb.oof_confidence else f"✓ Correct ({nb.oof_predicted_class})"
        elif nb.oof_correct is False:
            oof_status = f"✗ Error (pred {nb.oof_predicted_class} · {nb.oof_confidence:.1%})" if nb.oof_confidence else f"✗ Error (pred {nb.oof_predicted_class})"
        table_rows.append({
            "Rank": nb.rank,
            "Image ID": nb.image_id,
            "Lesion ID": nb.lesion_id,
            "Ground Truth (dx)": nb.dx,
            "Confirmation": nb.dx_type,
            "Cosine Sim": f"{nb.cosine_similarity:.4f}",
            "L2 Dist": f"{nb.l2_distance:.4f}",
            "Held-Out OOF Behavior": oof_status,
            "OOF Fold": nb.oof_fold if nb.oof_fold is not None else "—",
            "Patient / Site": _format_patient_site(nb),
        })
    st.dataframe(table_rows, hide_index=True, width="stretch")

    cf = rag_res.counterfactual_neighbor
    if cf is not None:
        cf_label = CLASS_CLINICAL_LABELS.get(cf.dx, cf.dx.upper())
        st.markdown(
            f'<div class="telemetry-card">'
            f'<div class="metric-label">CONTRASTIVE / COUNTERFACTUAL BOUNDARY NEIGHBOR '
            f'(CLOSEST COMPETING CLASS: {html.escape(cf.dx.upper())})</div>'
            f'<div class="doc-meta" style="margin-top:4px">'
            f'Nearest reference lesion from competing class <b>{html.escape(cf_label)}</b> is '
            f'<code>{html.escape(cf.image_id)}</code> (lesion <code>{html.escape(cf.lesion_id)}</code>) at '
            f'cosine similarity <b>{cf.cosine_similarity:.4f}</b> (L2 distance {cf.l2_distance:.4f}, '
            f'Δcos = {rag_res.top_similarity - cf.cosine_similarity:+.4f} vs. Top-1 neighbor). '
            f'Confirmation: {html.escape(cf.dx_type_label)} · {html.escape(_format_patient_site(cf))}.'
            f'</div></div>',
            unsafe_allow_html=True,
        )


def render(
    service,
    history_manager,
    user: Optional[UserRecord] = None,
    track_id: Optional[str] = None,
) -> None:
    if user is not None:
        require_role(user, "doctor", "ml_reviewer")
    role = user.role if user is not None else "doctor"
    is_reviewer = role == "ml_reviewer"

    preview_as_doctor = False
    if is_reviewer:
        preview_as_doctor = st.toggle(
            "View as Doctor (clinical triage preview · read-only)",
            value=False,
            key="reviewer_preview_as_doctor",
            help="Preview the streamlined clinical triage layout without switching accounts or permissions.",
        )

    active_track = get_track(track_id)
    engine_title = active_track.doctor_label if (role == "doctor" or preview_as_doctor) else active_track.display_name
    section("IMAGE WORKSPACE", f"Active engine: {engine_title}")
    st.markdown(
        '<p class="upload-instruction">Drop a dermoscopic image (JPEG / PNG) to begin quality validation and analysis.</p>',
        unsafe_allow_html=True,
    )
    file = st.file_uploader(
        "Choose or drop a dermoscopic image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
        help="JPEG or PNG. Minimum image resolution and sharpness are checked before inference.",
    )
    max_upload_mb = st.get_option("server.maxUploadSize") or 200
    st.caption(f"JPEG / PNG · up to {max_upload_mb} MB · minimum resolution 224 × 224 px")
    st.caption("Image data is processed for this session. Saving to case history requires separate, explicit consent.")
    if file is None:
        active = current_context()
        if active:
            section("ACTIVE SESSION ANALYSIS", "Shared context · no inference rerun")
            render_analysis_context(active, compact=False, show_image=True)
            active_view = analysis_view(active)
            active_img = active.get("image")
            if active_view and active_img is not None:
                pseudo_res = PredictionResult(
                    predicted_class=str(active_view["predicted_class"]),
                    confidence=float(active_view["confidence"]),
                    class_probabilities=dict(active_view["probabilities"]),
                    is_inconclusive=bool(active_view["inconclusive"]),
                    risk_flags=list(active_view["risk_flags"]),
                    model_version=str(active_view.get("model_version") or ""),
                    config_hash=str(active_view.get("config_hash") or ""),
                    quality_gate_passed=bool(active_view.get("quality_gate_passed", True)),
                    blur_score=float(active_view.get("blur_score") or 0.0),
                )
                emb = extract_dinov2_query_embedding(active_img, active_service=service)
                sal = compute_case_saliency_report(active_img, pseudo_res, active_service=service)
                if is_reviewer and not preview_as_doctor:
                    _render_reviewer_saliency_inspector(sal, pseudo_res, key_prefix="active_ctx")
                    _render_reviewer_visual_rag_inspector(pseudo_res, emb)
                else:
                    _render_doctor_saliency_panel(sal, pseudo_res, key_prefix="active_ctx")
                    _render_doctor_visual_rag_atlas(pseudo_res, emb)
        else:
            rag_idx = get_visual_rag_index()
            if rag_idx is not None and len(rag_idx.image_ids) > 0:
                with st.expander("Quick-Load a Sample Dermoscopic Case from HAM10000 (Instant Triage & Visual RAG Demo)", expanded=True):
                    sample_choices = []
                    seen_cls = set()
                    for idx_i in range(len(rag_idx.image_ids)):
                        c = str(rag_idx.dx[idx_i])
                        if c not in seen_cls:
                            img_id = str(rag_idx.image_ids[idx_i])
                            p = rag_idx.resolve_image_path(img_id)
                            if p is not None:
                                seen_cls.add(c)
                                sample_choices.append((f"{img_id} · Ground Truth: {CLASS_CLINICAL_LABELS.get(c, c)}", p))
                    if sample_choices:
                        sc1, sc2 = st.columns([3, 1])
                        sel_sample = sc1.selectbox(
                            "Select a reference dermoscopic image",
                            options=sample_choices,
                            format_func=lambda item: item[0],
                            key="quick_sample_select",
                            label_visibility="collapsed",
                        )
                        if sc2.button("Analyze sample", key="quick_sample_btn", width="stretch"):
                            st.session_state["derma_quick_sample_path"] = str(sel_sample[1])
                            st.rerun()
        if not st.session_state.get("derma_quick_sample_path"):
            return

    if file is not None:
        st.session_state.pop("derma_quick_sample_path", None)
        payload = file.getvalue()
        file_fmt_hint = file.type or "image"
    else:
        sample_p = st.session_state.get("derma_quick_sample_path")
        from pathlib import Path
        p_obj = Path(sample_p)
        if not p_obj.is_file():
            st.session_state.pop("derma_quick_sample_path", None)
            return
        payload = p_obj.read_bytes()
        file_fmt_hint = "JPEG"
        st.caption(f"Analyzing quick-loaded HAM10000 sample: `{p_obj.name}`")
    digest = hashlib.sha256(payload).hexdigest()
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            opened.load()
            preview = opened.convert("RGB")
            dimensions, fmt = opened.size, (opened.format or file_fmt_hint or "image").upper()
    except Exception:
        st.error("This file could not be decoded as a supported image.")
        return

    st.markdown('<div class="section-heading"><span>IMAGE REVIEW</span></div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        gate = service.quality_gate if service is not None else QualityGate()
        passed, reason, sanitized, blur = gate.validate(payload)
        if sanitized is not None:
            preview = sanitized
            dimensions = sanitized.size
        st.image(preview, width="stretch")
        st.caption(f"{dimensions[0]} × {dimensions[1]} px · {fmt} · {len(payload) / 1024:.0f} KB")
        _render_quality_badge_for_persona(
            passed=passed,
            reason=reason,
            blur=blur,
            gate=gate,
            is_reviewer=is_reviewer and not preview_as_doctor,
        )
    with right:
        if not passed:
            st.info("Resolve the image quality issue to enable analysis.")
            return
        if service is None:
            st.warning("Inference is unavailable until a trained model bundle is installed.")
            return
        active_track = get_track(track_id)
        cache_sig = f"{digest}:{active_track.track_id}"
        cached = st.session_state.get("derma_prediction")
        generated = cached is None or cached.get("digest") != cache_sig
        if generated:
            with st.spinner(f"Running quality-checked inference ({active_track.display_name.split('·')[0].strip()})…"):
                started = time.perf_counter()
                try:
                    result = service.predict(payload)
                except QualityGateError as exc:
                    st.error(f"Image rejected: {exc}")
                    return
                except Exception as exc:
                    st.error(f"Prediction could not be completed: {exc}")
                    return
                cached = {
                    "digest": cache_sig,
                    "result": result,
                    "elapsed": time.perf_counter() - started,
                    "image": sanitized,
                    "breakdown": getattr(service, "last_member_breakdown", None),
                    "embedding": extract_dinov2_query_embedding(sanitized, active_service=service),
                    "saliency": compute_case_saliency_report(sanitized, result, active_service=service),
                }
                st.session_state["derma_prediction"] = cached
        result, elapsed = cached["result"], cached["elapsed"]
        if cached.get("breakdown") is not None and hasattr(service, "last_member_breakdown"):
            service.last_member_breakdown = cached["breakdown"]
        query_embedding = cached.get("embedding")
        if query_embedding is None:
            query_embedding = extract_dinov2_query_embedding(sanitized, active_service=service)
            cached["embedding"] = query_embedding

        from skin_lesion.inference.ood_gate import check_dermoscopy_domain

        ood_check = check_dermoscopy_domain(query_embedding, get_visual_rag_index())
        if ood_check is not None and not ood_check.is_in_domain:
            st.session_state.pop("derma_prediction", None)
            st.markdown(
                f'<div class="risk-box"><strong>Out-of-Distribution Input Rejected</strong><br>'
                f'{html.escape(ood_check.reason or "Image does not match dermoscopic skin lesions.")}</div>',
                unsafe_allow_html=True,
            )
            st.info("Upload a close-up dermoscopic skin lesion image (JPEG/PNG) to run triage.")
            return

        saliency_report = cached.get("saliency")
        if saliency_report is None and "saliency" not in cached:
            saliency_report = compute_case_saliency_report(sanitized, result, active_service=service)
            cached["saliency"] = saliency_report
        active_context = current_context()
        if generated or active_context is None:
            set_upload_context(
                result,
                cached.get("image", sanitized),
                elapsed,
                digest,
                owner_user_id=user.user_id if user else None,
            )

        view = analysis_view(current_context()) or {
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "inconclusive": result.is_inconclusive,
            "risk_flags": list(result.risk_flags),
        }

        if is_reviewer and not preview_as_doctor:
            _render_reviewer_telemetry(result, elapsed, service, dimensions)
            _render_reviewer_saliency_inspector(saliency_report, result, key_prefix=digest[:12])
            _render_reviewer_visual_rag_inspector(result, query_embedding)
            _render_cross_model_comparison(payload)
        else:
            _render_doctor_result(result, view)
            _render_doctor_saliency_panel(saliency_report, result, key_prefix=digest[:12])
            _render_doctor_visual_rag_atlas(result, query_embedding)

        st.markdown("", unsafe_allow_html=True)
        if preview_as_doctor:
            st.caption("Preview mode active ('View as Doctor'). Disable preview toggle to save cases as ML Reviewer.")
            return

        consent_key = f"case_consent_{digest}"
        note_key = f"case_clinical_note_{digest}"
        if st.session_state.get("last_saved_digest") == digest:
            st.session_state.pop(consent_key, None)
            st.session_state.pop(note_key, None)
            st.session_state.pop("last_saved_digest", None)

        clinical_note: Optional[str] = None
        if role == "doctor":
            clinical_note = st.text_area(
                "Clinical note (optional · saved with case if consent is given)",
                placeholder="Record lesion location, clinical history, dermoscopic impression, or biopsy plan (up to 4,000 chars)…",
                max_chars=4000,
                key=note_key,
            )
        consent = st.checkbox(
            "I consent to saving this case to the audit history.",
            value=False,
            key=consent_key,
        )
        submitted = st.button(
            "Save case to audit history",
            disabled=not consent or history_manager is None,
            width="stretch",
        )
        if submitted:
            try:
                record = history_manager.save_prediction(
                    result,
                    sanitized,
                    consent_given=consent,
                    actor=user,
                    latency_s=elapsed,
                    clinical_note=clinical_note if role == "doctor" else None,
                )
                if record:
                    st.success(f"Case saved. It will expire after 90 days (ID {record.prediction_id[:10]}…).")
                    st.session_state["last_saved_digest"] = digest
                    set_upload_context(
                        result,
                        sanitized,
                        elapsed,
                        digest,
                        case_id=record.prediction_id,
                        owner_user_id=user.user_id if user else None,
                    )
                    st.rerun()
                else:
                    st.error("No case was saved because explicit consent was not provided.")
            except Exception as exc:
                st.error(f"Case could not be saved: {exc}")
