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
    get_prediction_service,
    get_track,
    is_track_bundle_available,
)
from skin_lesion.dataclasses import PredictionResult, UserRecord
from skin_lesion.exceptions import QualityGateError
from skin_lesion.inference.decision_policy import DecisionPolicy
from skin_lesion.inference.quality_gate import QualityGate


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
        return
    payload = file.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    try:
        with Image.open(io.BytesIO(payload)) as opened:
            opened.load()
            preview = opened.convert("RGB")
            dimensions, fmt = opened.size, (opened.format or file.type or "image").upper()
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
                }
                st.session_state["derma_prediction"] = cached
        result, elapsed = cached["result"], cached["elapsed"]
        if cached.get("breakdown") is not None and hasattr(service, "last_member_breakdown"):
            service.last_member_breakdown = cached["breakdown"]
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
            _render_cross_model_comparison(payload)
        else:
            _render_doctor_result(result, view)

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
