"""DermaAI research workspace entry point."""
from __future__ import annotations

from html import escape
import streamlit as st

from skin_lesion.app import components
from skin_lesion.app.context import analysis_view, current_context
from skin_lesion.app.services import (
    find_bundle, get_history_manager, get_model_bundle, get_prediction_service,
)
from skin_lesion.app.pages import history, metrics, model_card, upload

PAGES = {
    "Upload & Triage": ("◫", "Analyze a dermoscopic image with the deployed research model."),
    "Metrics & Audit": ("▦", "Review pooled cross-validation evidence and audit metrics."),
    "Model Card": ("◇", "Model documentation, intended use, and limitations."),
    "Case History": ("▤", "Consent-based, time-limited saved cases."),
}


def main() -> None:
    st.set_page_config(
        page_title="DermaAI | Research Workspace", page_icon="D", layout="wide",
        initial_sidebar_state="expanded",
    )
    components.inject_theme()
    bundle_path = find_bundle()
    try:
        bundle = get_model_bundle(str(bundle_path)) if bundle_path else None
    except Exception:
        bundle = None
    model_version = bundle.model_version if bundle else None

    with st.sidebar:
        with st.container(key="derma_sidebar_layout"):
            st.markdown(
                '<div class="brand-lockup"><span class="brand-mark">D</span>'
                '<span class="brand-name">DERMAAI</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="brand-subtitle">DERMOSCOPY INTELLIGENCE</div>', unsafe_allow_html=True)
            st.markdown('<div class="nav-caption">WORKSPACE</div>', unsafe_allow_html=True)
            page = st.radio(
                "Workspace", list(PAGES), label_visibility="collapsed",
                format_func=lambda name: f"{PAGES[name][0]}    {name}",
                key="derma_navigation",
            )
            active = analysis_view(current_context())
            if active:
                st.markdown(
                    '<div class="sidebar-active"><div class="sidebar-active-label">Active analysis</div>'
                    f'<div class="sidebar-active-value">{escape(str(active["predicted_class"]).upper())} · {active["confidence"]:.1%}</div>'
                    f'<div class="sidebar-meta">{escape(str(active["source"]))} · {escape(str(active["model_version"] or "Unavailable"))}</div></div>',
                    unsafe_allow_html=True,
                )
            status_class = "online" if bundle else "offline"
            status_text = "Model available" if bundle else "Model unavailable"
            st.markdown(
                '<div class="sidebar-footer"><div class="sidebar-overline">SYSTEM STATUS</div>'
                f'<div class="sidebar-status"><span class="status-dot {status_class}"></span>{status_text}</div>'
                f'<div class="sidebar-meta">{escape(bundle_path.name if bundle_path else "No deployment bundle")}</div>'
                f'<div class="sidebar-meta">Version {escape(model_version or "Unavailable")}</div>'
                '<div class="sidebar-meta">Research mode</div></div>',
                unsafe_allow_html=True,
            )

    components.render_page_header(page, PAGES[page][1], model_version, bundle is not None)

    try:
        history_manager = get_history_manager()
    except Exception as exc:
        history_manager = None
        st.error(f"Persistence services could not initialize: {exc}")
    service = None
    if page == "Upload & Triage" and bundle_path:
        try:
            service = get_prediction_service(str(bundle_path))
        except Exception as exc:
            st.error(f"The configured model bundle could not be loaded: {exc}")
    elif page == "Upload & Triage" and not bundle_path:
        st.info("No trained model bundle was found in `artifacts/baseline/bundles/`. Train/export a deployment bundle to enable image inference. Evaluation, documentation, and saved case history remain available.")

    if page == "Upload & Triage":
        upload.render(service, history_manager)
    elif page == "Metrics & Audit":
        metrics.render(history_manager)
    elif page == "Model Card":
        model_card.render()
    else:
        history.render(history_manager)


if __name__ == "__main__":
    main()
