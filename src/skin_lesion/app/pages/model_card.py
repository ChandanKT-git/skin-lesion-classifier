"""Live model documentation with explicit deployed-bundle and artifact provenance."""
import json
import re

import streamlit as st

from skin_lesion.app.components import render_analysis_context, section
from skin_lesion.app.context import current_context
from skin_lesion.app.services import (
    ROOT, artifact_signature, find_bundle, get_model_bundle, get_track, load_cv_summary,
    load_evaluation_report, load_model_card,
)
from skin_lesion.config.manager import ConfigManager
from skin_lesion.evaluation.model_card import ModelCardGenerator, build_metadata


def _display(value):
    if value is None:
        return "Unavailable in current artifacts"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _split_card(markdown):
    title = "Model documentation"
    sections = []
    current_heading = None
    current_lines = []
    for line in markdown.splitlines():
        if line.startswith("# ") and current_heading is None:
            title = line[2:].strip()
        elif line.startswith("## "):
            if current_heading is not None:
                sections.append((current_heading, "\n".join(current_lines).strip()))
            current_heading = line[3:].strip()
            current_lines = []
        elif current_heading is not None:
            current_lines.append(line)
    if current_heading is not None:
        sections.append((current_heading, "\n".join(current_lines).strip()))
    return title, sections


def _card_body_for_comparison(markdown):
    # Generation time is volatile; all substantive content must still match.
    return re.sub(r"(?m)^(\| Card generated \| ).*( \|)$", r"\1<TIMESTAMP>\2", markdown).strip()


def render(track_id: str | None = None) -> None:
    active_track = get_track(track_id)
    track_cfg_path = ROOT / active_track.config_file
    config_path = (
        track_cfg_path
        if (track_cfg_path.is_file() and not active_track.is_ensemble)
        else ROOT / "configs" / "config.yaml"
    )
    config_manager = ConfigManager(config_path) if config_path.is_file() else None
    config = {}
    if config_manager:
        try:
            config = config_manager.load()
        except Exception as exc:
            config_manager = None
            st.warning(f"Configuration metadata is unavailable: {exc}")
    summary = load_cv_summary(track_id) or {}
    report = load_evaluation_report(track_id)
    bundle_path = find_bundle(track_id)
    try:
        bundle = get_model_bundle(str(bundle_path) if bundle_path else None, track_id=track_id)
    except Exception as exc:
        bundle = None
        st.warning(f"The selected bundle could not be read: {exc}")
    saved_card = load_model_card(track_id)

    st.caption(
        f"Active model track: **{active_track.display_name}** (`{active_track.version_tag}`). "
        "Deployment facts come from the selected bundle; evaluation results are attributed to the track's OOF report."
    )

    if bundle is None:
        st.warning("No readable deployed model bundle was found. Deployed model metadata is unavailable.")
        model_version = backbone = config_hash = class_order = input_size = deployment_fold = None
    else:
        model_version = bundle.model_version
        backbone = bundle.backbone_name
        config_hash = bundle.config_hash
        class_order = bundle.class_order
        input_size = bundle.input_size
        deployment_fold = bundle.metadata.get("deployment_fold")
        if summary:
            mismatches = []
            for key, actual in (("model_version", bundle.model_version), ("config_hash", bundle.config_hash)):
                if summary.get(key) and summary[key] != actual:
                    mismatches.append(key.replace("_", " "))
            if summary.get("deployed_fold_idx") is not None and deployment_fold is not None and summary["deployed_fold_idx"] != deployment_fold:
                mismatches.append("deployment fold")
            if mismatches:
                st.warning("The active bundle differs from `cv_summary.json` in " + ", ".join(mismatches) + ". Bundle metadata below is authoritative for inference.")
    config_matches_bundle = bool(bundle and config_manager and config_manager.config_hash == bundle.config_hash)
    if bundle and config_manager and not config_matches_bundle:
        st.warning("The current YAML config hash differs from the deployed bundle. Config-only training fields are omitted from the live card.")

    core = [
        ("Model version", model_version), ("Backbone", backbone),
        ("Classes", len(class_order) if class_order else None),
        ("Input dimensions", f"{input_size} × {input_size}" if input_size else None),
    ]
    cards = st.columns(4)
    for col, (label, value) in zip(cards, core):
        with col:
            st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{_display(value)}</div></div>', unsafe_allow_html=True)

    mapping = ", ".join(class_order) if class_order else None
    preprocessing = bundle.preprocessing_config if bundle else None
    technical = [
        ("Class mapping", mapping), ("Configuration SHA-256", config_hash),
        ("Checkpoint path", str(bundle_path.relative_to(ROOT)) if bundle_path else None),
        ("Deployment fold", deployment_fold), ("Temperature", bundle.temperature if bundle else None),
        ("Global inconclusive cutoff", bundle.global_confidence_threshold if bundle else None),
        ("High-risk thresholds", bundle.high_risk_thresholds if bundle else None),
        ("Preprocessing configuration", preprocessing),
        ("Current config hash", config_manager.config_hash if config_manager else None),
        ("Training imbalance strategy", config.get("training", {}).get("imbalance_strategy") if config_matches_bundle else None),
    ]
    with st.expander("Checkpoint and configuration details", expanded=False):
        st.dataframe([{"Field": label, "Value": _display(value)} for label, value in technical], hide_index=True, use_container_width=True)

    live_card = None
    class_mapping_matches = bool(report and bundle and set(report.get("class_order") or []) == set(bundle.class_order))
    class_mapping_mismatch = bool(report and bundle and report.get("class_order") and not class_mapping_matches)
    if class_mapping_mismatch:
        st.error("The OOF report class mapping differs from the active bundle. A combined card is withheld so pooled class metrics are not attached to different labels.")
    if report and config and config_manager and bundle and class_mapping_matches:
        try:
            card_metadata = build_metadata(config, config_manager.config_hash, summary, bundle)
            if card_metadata.get("n_folds") is None:
                fold_indices = (report.get("evaluation_metadata") or {}).get("fold_indices")
                if fold_indices:
                    card_metadata["n_folds"] = len(fold_indices)
            live_card = ModelCardGenerator(
                high_risk_classes=config.get("evaluation", {}).get("high_risk_classes", ["mel", "bcc", "akiec"])
            ).generate(report, card_metadata)
        except Exception as exc:
            st.warning(f"Could not generate current documentation from the available artifacts: {exc}")

    if live_card:
        documentation = live_card
        card_path = (
            ROOT / "artifacts" / "baseline" / "model_cards" / "model_card.md"
            if (ROOT / "artifacts" / "baseline" / "model_cards" / "model_card.md").is_file()
            else ROOT / "artifacts" / "model_cards" / "model_card.md"
        )
        source_signature = artifact_signature(card_path)
        if saved_card and _card_body_for_comparison(saved_card) == _card_body_for_comparison(live_card):
            documentation = saved_card
            source_text = "Saved model card matches the current report, config, and deployed bundle."
        else:
            source_text = "Rendered from current report, config, and deployed bundle; the saved Markdown card is stale or differs."
        if source_signature:
            from datetime import datetime
            modified = datetime.fromtimestamp(source_signature[1] / 1_000_000_000).astimezone().strftime("%Y-%m-%d %H:%M %Z")
            source_text += f" Saved artifact modified {modified}."
        st.caption(source_text)
        title, card_sections = _split_card(documentation)
        st.subheader(title)
        for heading, content in card_sections:
            expanded = heading.startswith("5.")
            with st.expander(heading, expanded=expanded):
                st.markdown(content)
    elif saved_card and not class_mapping_mismatch:
        st.warning("Current source artifacts are incomplete. The saved model card is available below as a historical document and may not describe the active bundle.")
        with st.expander("Saved model_card.md artifact", expanded=True):
            st.markdown(saved_card)
    elif class_mapping_mismatch:
        st.info("No model card is rendered because the current evaluation and deployment class mappings differ. Correct/regenerate the matching evaluation report to continue.")
    else:
        st.info("No complete model card is available. Provide a valid OOF report and deployed bundle, then run `python scripts/generate_model_card.py`.")

    st.markdown("---")
    section("IMAGE-SPECIFIC CONTEXT", "Current analysis · separate from permanent model documentation")
    render_analysis_context(current_context(), compact=False, show_image=False)
