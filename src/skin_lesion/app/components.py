"""Shared visual primitives for the Streamlit dashboard."""
from pathlib import Path
from html import escape
import streamlit as st

CSS_PATH = Path(__file__).parent / "styles" / "theme.css"


def inject_theme() -> None:
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(f'<div class="metric-card"><div class="metric-label">{escape(str(label))}</div><div class="metric-value">{escape(str(value))}</div><div class="metric-note">{escape(str(note))}</div></div>', unsafe_allow_html=True)


def section(title: str, detail: str = "") -> None:
    st.markdown(f'<div class="section-heading"><span>{escape(str(title))}</span><small>{escape(str(detail))}</small></div>', unsafe_allow_html=True)


def render_page_header(
    title: str,
    description: str,
    model_version: str | None,
    model_available: bool,
    persona_label: str | None = None,
) -> None:
    """Consistent workspace title, persona indicator, model status, and persistent research disclaimer."""
    status_class = "online" if model_available else "offline"
    status_text = "Model ready" if model_available else "Model unavailable"
    eyebrow = f"DERMAAI / {persona_label.upper()}" if persona_label else "DERMAAI / WORKSPACE"
    st.markdown(
        '<div class="page-header"><div class="page-header-copy">'
        f'<div class="eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="page-title">{escape(title)}</h1>'
        f'<p class="page-subtitle">{escape(description)}</p></div>'
        f'<div class="model-status {status_class}"><span class="status-dot"></span>'
        f'<span><b>{status_text}</b><small>Version {escape(model_version or "Unavailable")}</small></span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="disclaimer"><strong>Research Prototype</strong>'
        ' <span>Not a Certified Diagnostic Device. Dermoscopic images only.</span></div>',
        unsafe_allow_html=True,
    )


RISK_LABELS = {
    "mel": "Melanoma",
    "bcc": "Basal cell carcinoma",
    "akiec": "Actinic keratoses / intraepithelial carcinoma",
}

CLASS_CLINICAL_LABELS = {
    "akiec": "Actinic keratoses / intraepithelial carcinoma (akiec)",
    "bcc": "Basal cell carcinoma (bcc)",
    "bkl": "Benign keratosis-like lesion (bkl)",
    "df": "Dermatofibroma (df)",
    "mel": "Melanoma (mel)",
    "nv": "Melanocytic nevus (nv)",
    "vasc": "Vascular lesion (vasc)",
}


def plain_language_takeaway(view: dict) -> str:
    """Deterministic clinical triage takeaway template ending with the non-diagnostic disclaimer."""
    predicted = str(view.get("predicted_class") or "")
    label = CLASS_CLINICAL_LABELS.get(predicted, predicted.upper())
    confidence = float(view.get("confidence") or 0.0)
    inconclusive = bool(view.get("inconclusive"))
    risk_flags = list(view.get("risk_flags") or [])

    parts = []
    if inconclusive:
        parts.append(
            f"Triage result is INCONCLUSIVE (top class {label} at {confidence:.1%} calibrated confidence "
            "did not reach the minimum certainty cutoff). Direct clinician evaluation is required."
        )
    else:
        parts.append(
            f"Top-ranked dermoscopic category is {label} at {confidence:.1%} calibrated confidence."
        )

    if risk_flags:
        flag_names = [RISK_LABELS.get(f, str(f).upper()) for f in risk_flags]
        parts.append(
            "Independent high-risk threshold crossed for: "
            + ", ".join(flag_names)
            + " — prioritize clinical inspection regardless of top-1 rank."
        )
    else:
        parts.append(
            "No independent high-risk threshold (melanoma, BCC, or AKIEC) was crossed, "
            "which does not rule out malignancy."
        )

    parts.append(
        "Research prototype output only — not a certified diagnostic device."
    )
    return " ".join(parts)


def render_analysis_context(context, *, compact: bool = False, show_image: bool = True) -> None:
    """Shared single-image / saved-case presentation, without computing metrics."""
    from skin_lesion.app.context import analysis_view

    analysis = analysis_view(context)
    if analysis is None:
        st.markdown(
            '<div class="empty-state context-empty"><b>No active image analysis</b>'
            '<span>Analyze an image in Upload &amp; Triage or select a saved case in Case History.</span></div>',
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        f'<div class="context-kicker">{analysis["source"]} · single-image output</div>',
        unsafe_allow_html=True,
    )
    columns = st.columns([1, 1.6] if show_image and analysis.get("image") is not None else [1])
    if show_image and analysis.get("image") is not None:
        with columns[0]:
            st.image(analysis["image"], use_container_width=True)
            st.caption(f"Case {analysis['case_id'][:12]}" if analysis.get("case_id") else "Session image · not saved")
        detail_col = columns[1]
    else:
        detail_col = columns[0]

    with detail_col:
        metric_cols = st.columns(3 if not compact else 2)
        metric_cols[0].metric("Top-ranked class", str(analysis["predicted_class"]).upper())
        metric_cols[1].metric("Confidence", f"{analysis['confidence']:.1%}")
        if not compact:
            metric_cols[2].metric("Model version", analysis.get("model_version") or "Unavailable")
        if analysis.get("inconclusive"):
            st.markdown('<div class="amber-box"><strong>Inconclusive</strong> · human clinician review required.</div>', unsafe_allow_html=True)
        if analysis.get("risk_flags"):
            labels = [RISK_LABELS.get(flag, str(flag)) for flag in analysis["risk_flags"]]
            st.error("Independent high-risk threshold alert: " + ", ".join(labels) + ". Not a diagnosis.")
        else:
            st.caption("No configured high-risk threshold was crossed. This does not rule out disease.")
        meta = [f"Quality gate: {'passed' if analysis.get('quality_gate_passed') else 'failed'}"]
        if analysis.get("blur_score") is not None:
            meta.append(f"Sharpness: {analysis['blur_score']:.1f}")
        if analysis.get("elapsed") is not None:
            meta.append(f"Inference: {analysis['elapsed']:.2f} s")
        if analysis.get("created_at"):
            meta.append(f"Analyzed: {analysis['created_at']:%Y-%m-%d %H:%M UTC}")
        st.caption(" · ".join(meta))

    if not compact:
        probability_chart(analysis["probabilities"])


def probability_chart(probabilities, *, height: int = 260) -> None:
    """Native Streamlit chart with tooltips, preserving the exact model values."""
    import pandas as pd

    ordered = sorted(probabilities.items(), key=lambda item: float(item[1]), reverse=True)
    frame = pd.DataFrame(
        {"Probability": [float(value) for _, value in ordered]},
        index=[str(label) for label, _ in ordered],
    )
    st.bar_chart(frame, height=height, use_container_width=True, color="#A1A1AA")
