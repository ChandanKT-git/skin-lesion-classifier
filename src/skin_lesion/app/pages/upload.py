"""Upload, validate and predict using the configured PredictionService."""
import hashlib
import html
import io
import time

import streamlit as st
from PIL import Image

from skin_lesion.app.components import render_analysis_context, section
from skin_lesion.app.context import current_context, set_upload_context
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.exceptions import QualityGateError

RISK_LABELS = {"mel": "Melanoma", "bcc": "Basal cell carcinoma", "akiec": "Actinic keratoses / intraepithelial carcinoma"}


def render(service, history_manager, user=None) -> None:
    section("IMAGE WORKSPACE", "JPEG / PNG")
    st.markdown(
        '<p class="upload-instruction">Drop a dermoscopic image to begin quality validation and analysis.</p>',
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
        st.image(preview, use_container_width=True)
        st.caption(f"{dimensions[0]} × {dimensions[1]} px · {fmt} · {len(payload) / 1024:.0f} KB")
        if passed:
            if blur < gate.blur_warning_threshold:
                st.markdown(f'<div class="amber-box"><strong>Quality gate passed · sharpness {blur:.1f}</strong><br>Borderline focus. Review the preview; analysis is allowed to continue.</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="green-box">Quality gate passed · sharpness {blur:.1f}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="risk-box">Quality gate rejected · {reason or "Image validation failed"}</div>', unsafe_allow_html=True)
    with right:
        if not passed:
            st.info("Resolve the image quality issue to enable analysis.")
            return
        if service is None:
            st.warning("Inference is unavailable until a trained model bundle is installed.")
            return
        cached = st.session_state.get("derma_prediction")
        generated = cached is None or cached.get("digest") != digest
        if generated:
            with st.spinner("Running quality-checked DINOv2 inference…"):
                started = time.perf_counter()
                try:
                    result = service.predict(payload)
                except QualityGateError as exc:
                    st.error(f"Image rejected: {exc}")
                    return
                except Exception as exc:
                    st.error(f"Prediction could not be completed: {exc}")
                    return
                cached = {"digest": digest, "result": result, "elapsed": time.perf_counter() - started, "image": sanitized}
                st.session_state["derma_prediction"] = cached
        result, elapsed = cached["result"], cached["elapsed"]
        active_context = current_context()
        if generated or active_context is None:
            set_upload_context(result, cached.get("image", sanitized), elapsed, digest)
        predicted = html.escape(str(result.predicted_class))
        label = html.escape(RISK_LABELS.get(result.predicted_class, str(result.predicted_class).upper()))
        st.markdown('<div class="section-heading"><span>ANALYSIS RESULT</span></div>', unsafe_allow_html=True)
        result_heading = "TOP CLASS RANKING · INCONCLUSIVE" if result.is_inconclusive else "TOP PREDICTION"
        st.markdown(f'<div class="result-card"><div class="metric-label">{result_heading}</div><div class="result-class">{label}</div><div class="result-meta">{predicted} &nbsp;·&nbsp; {result.confidence:.1%} confidence</div></div>', unsafe_allow_html=True)
        meta1, meta2 = st.columns(2)
        meta1.metric("Model version", result.model_version or "Unavailable")
        meta2.metric("Processing time", f"{elapsed:.2f} s")
        if result.is_inconclusive:
            st.markdown('<div class="amber-box"><strong>Inconclusive result</strong> · human clinician review required.</div>', unsafe_allow_html=True)
        for flag in result.risk_flags:
            name = html.escape(RISK_LABELS.get(flag, str(flag).upper()))
            st.markdown(f'<div class="risk-box"><strong>High-risk signal · {name}</strong><br><span>Independent threshold alert. This is not a diagnosis.</span></div>', unsafe_allow_html=True)
        if not result.risk_flags:
            st.markdown('<div class="surface-card muted">No configured high-risk threshold was crossed. This does not rule out disease.</div>', unsafe_allow_html=True)
        section("CALIBRATED CLASS PROBABILITIES", "Model output · displayed without adjustment")
        for cls, probability in result.class_probabilities.items():
            value = max(0.0, min(1.0, float(probability)))
            width = value * 100
            color = "#F5F5F5" if cls == result.predicted_class else "#71717A"
            st.markdown(f'<div class="prob-row"><span>{html.escape(str(cls))}</span><div class="prob-track"><div class="prob-fill" style="width:{width:.3f}%;background:{color}"></div></div><b>{float(probability):.1%}</b></div>', unsafe_allow_html=True)
        st.markdown("", unsafe_allow_html=True)
        consent_key = f"case_consent_{digest}"
        if st.session_state.get("last_saved_digest") == digest:
            st.session_state.pop(consent_key, None)
            st.session_state.pop("last_saved_digest", None)
        consent = st.checkbox("I consent to saving this case to the audit history.", value=False, key=consent_key)
        submitted = st.button("Save case to audit history", disabled=not consent or history_manager is None, use_container_width=True)
        if submitted:
            try:
                record = history_manager.save_prediction(result, sanitized, consent_given=consent)
                if record:
                    st.success(f"Case saved. It will expire after 90 days (ID {record.prediction_id[:10]}…).")
                    st.session_state["last_saved_digest"] = digest
                    set_upload_context(result, sanitized, elapsed, digest, case_id=record.prediction_id)
                    st.rerun()
                else:
                    st.error("No case was saved because explicit consent was not provided.")
            except Exception as exc:
                st.error(f"Case could not be saved: {exc}")
