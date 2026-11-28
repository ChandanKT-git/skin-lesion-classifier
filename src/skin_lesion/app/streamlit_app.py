"""DermaAI research workspace entry point with dual-persona auth gate and multi-model track switcher."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Dict, List

import streamlit as st

from skin_lesion.app import components
from skin_lesion.app.auth import (
    ROLE_DISPLAY_LABELS,
    current_user,
    flush_pending_cookie_script,
    render_auth_gate,
    render_sidebar_user_card,
)
from skin_lesion.app.context import analysis_view, current_context
from skin_lesion.app.pages import history, metrics, model_card, upload
from skin_lesion.app.services import (
    MODEL_TRACKS,
    default_track_id_for_role,
    find_bundle,
    get_auth_config,
    get_available_tracks,
    get_history_manager,
    get_model_bundle,
    get_prediction_service,
    get_track,
    get_user_repository,
    is_track_bundle_available,
)
from skin_lesion.dataclasses import Role


@dataclass(frozen=True)
class PageSpec:
    page_id: str
    icon: str
    title: str
    description: str


PAGE_REGISTRY: Dict[Role, List[PageSpec]] = {
    "doctor": [
        PageSpec(
            "triage",
            "◫",
            "Upload & Triage",
            "Clinical dermoscopy triage support with high-risk alerts and plain-language summary.",
        ),
        PageSpec(
            "cases",
            "▤",
            "My Case History",
            "Your consent-saved clinical cases, notes, and 90-day retention status.",
        ),
        PageSpec(
            "evidence",
            "▦",
            "Model Evidence",
            "Summary of cross-validation sensitivity, specificity, and clinical operating limits.",
        ),
        PageSpec(
            "model_card",
            "◇",
            "Model Card",
            "Model documentation, intended use, and clinical limitations.",
        ),
    ],
    "ml_reviewer": [
        PageSpec(
            "triage",
            "◫",
            "Inference Lab",
            "Inspect QualityGate blur telemetry, DecisionPolicy threshold traces, and ViT vs. CNN ensemble breakdown.",
        ),
        PageSpec(
            "cases",
            "▤",
            "Review Queue",
            "Cross-case audit queue with failure-mode tagging, ground-truth review, and CSV export.",
        ),
        PageSpec(
            "evidence",
            "▦",
            "Metrics & Audit",
            "Full out-of-fold evaluation, 4-track architecture comparison, review analytics, and access log.",
        ),
        PageSpec(
            "model_card",
            "◇",
            "Model Card",
            "Model documentation, intended use, and clinical limitations.",
        ),
    ],
}

# Backwards-compatible mapping for any external callers referencing PAGES
PAGES = {spec.title: (spec.icon, spec.description) for spec in PAGE_REGISTRY["doctor"]}


def get_pages_for_role(role: Role) -> List[PageSpec]:
    return list(PAGE_REGISTRY.get(role, PAGE_REGISTRY["doctor"]))


def main() -> None:
    st.set_page_config(
        page_title="DermaAI | Research Workspace",
        page_icon="D",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    components.inject_theme()

    try:
        users_repo = get_user_repository()
        auth_cfg = get_auth_config()
    except Exception as exc:
        users_repo = None
        auth_cfg = {}
        st.error(f"Authentication services could not initialize: {exc}")

    user = current_user(users_repo, auth_cfg)
    if user is None:
        render_auth_gate(users_repo, auth_cfg)
        st.stop()
        return

    flush_pending_cookie_script()

    role_pages = get_pages_for_role(user.role)
    page_by_id = {spec.page_id: spec for spec in role_pages}
    page_ids = [spec.page_id for spec in role_pages]

    available_tracks = get_available_tracks(user.role)
    track_ids = [t.track_id for t in available_tracks]
    default_tid = default_track_id_for_role(user.role)
    track_state_key = f"derma_active_track_{user.role}"
    if st.session_state.get(track_state_key) not in track_ids:
        st.session_state[track_state_key] = default_tid if default_tid in track_ids else track_ids[0]

    with st.sidebar:
        with st.container(key="derma_sidebar_layout"):
            st.markdown(
                '<div class="brand-lockup"><span class="brand-mark">D</span>'
                '<span class="brand-name">DERMAAI</span></div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="brand-subtitle">DERMOSCOPY INTELLIGENCE</div>', unsafe_allow_html=True)
            render_sidebar_user_card(user, users_repo, auth_cfg)
            st.markdown('<div class="nav-caption">WORKSPACE</div>', unsafe_allow_html=True)
            selected_page_id = st.radio(
                "Workspace",
                page_ids,
                label_visibility="collapsed",
                format_func=lambda pid: f"{page_by_id[pid].icon}    {page_by_id[pid].title}",
                key=f"derma_navigation_{user.role}",
            )

            selector_caption = "CLINICAL ENGINE" if user.role == "doctor" else "MODEL TRACK SWITCHER"
            st.markdown(
                f'<div class="nav-caption" style="margin-top:8px">{selector_caption}</div>',
                unsafe_allow_html=True,
            )
            selected_track_id = st.selectbox(
                selector_caption,
                options=track_ids,
                format_func=lambda tid: (
                    MODEL_TRACKS[tid].doctor_label
                    if user.role == "doctor"
                    else getattr(MODEL_TRACKS[tid], "short_label", MODEL_TRACKS[tid].display_name)
                ),
                key=track_state_key,
                label_visibility="collapsed",
                help="Select the active model architecture for live image triage, OOF evaluation metrics, and Model Card inspection.",
            )
            active_track = get_track(selected_track_id)

            bundle_available = is_track_bundle_available(selected_track_id)
            bundle_path = find_bundle(selected_track_id)
            try:
                bundle = get_model_bundle(str(bundle_path) if bundle_path else None, track_id=selected_track_id)
            except Exception:
                bundle = None
            model_version = bundle.model_version if bundle else active_track.version_tag

            active = analysis_view(current_context())
            if active:
                st.markdown(
                    '<div class="sidebar-active"><div class="sidebar-active-label">Active analysis</div>'
                    f'<div class="sidebar-active-value">{escape(str(active["predicted_class"]).upper())} · {active["confidence"]:.1%}</div>'
                    f'<div class="sidebar-meta">{escape(str(active["source"]))} · {escape(str(active["model_version"] or "Unavailable"))}</div></div>',
                    unsafe_allow_html=True,
                )
            status_class = "online" if bundle is not None else "offline"
            status_text = "Model available" if bundle is not None else "Model unavailable"
            bundle_label = (
                "ViT-LoRA + ConvNeXt-Tiny"
                if active_track.is_ensemble
                else (bundle_path.name if bundle_path else "No deployment bundle")
            )
            st.markdown(
                '<div class="sidebar-footer"><div class="sidebar-overline">SYSTEM STATUS</div>'
                f'<div class="sidebar-status"><span class="status-dot {status_class}"></span>{status_text}</div>'
                f'<div class="sidebar-meta">{escape(active_track.architecture)}</div>'
                f'<div class="sidebar-meta">{escape(bundle_label)} · Version {escape(model_version or "Unavailable")}</div>'
                '<div class="sidebar-meta">Research mode</div></div>',
                unsafe_allow_html=True,
            )

    current_spec = page_by_id[selected_page_id]
    components.render_page_header(
        current_spec.title,
        current_spec.description,
        model_version,
        bundle is not None,
        persona_label=ROLE_DISPLAY_LABELS.get(user.role),
    )

    try:
        history_manager = get_history_manager()
    except Exception as exc:
        history_manager = None
        st.error(f"Persistence services could not initialize: {exc}")

    service = None
    if current_spec.page_id == "triage" and bundle_available:
        try:
            service = get_prediction_service(
                str(bundle_path) if bundle_path else None,
                track_id=selected_track_id,
            )
        except Exception as exc:
            st.error(f"The configured model track ({selected_track_id}) could not be loaded: {exc}")
    elif current_spec.page_id == "triage" and not bundle_available:
        st.info(
            f"No trained model bundle was found for track `{selected_track_id}`. "
            "Train/export a deployment bundle to enable image inference. "
            "Evaluation, documentation, and saved case history remain available."
        )

    if current_spec.page_id == "triage":
        upload.render(service, history_manager, user=user, track_id=selected_track_id)
    elif current_spec.page_id == "evidence":
        metrics.render(history_manager, user=user, users_repo=users_repo, track_id=selected_track_id)
    elif current_spec.page_id == "model_card":
        model_card.render(track_id=selected_track_id)
    else:
        history.render(history_manager, user=user)


if __name__ == "__main__":
    main()
