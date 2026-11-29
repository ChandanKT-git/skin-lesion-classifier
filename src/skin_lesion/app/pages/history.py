"""Role-scoped SQLite case history (Doctor 'My Case History' & ML Reviewer 'Review Queue')."""
from __future__ import annotations

import csv
from datetime import datetime, time, timezone
from html import escape
import io
import json
from typing import Any, List, Optional, Sequence

import streamlit as st

from skin_lesion.app.auth import require_role
from skin_lesion.app.components import render_analysis_context, section
from skin_lesion.app.context import clear_context_if_case, set_history_context
from skin_lesion.app.pages.upload import (
    _render_doctor_saliency_panel,
    _render_doctor_visual_rag_atlas,
    _render_reviewer_saliency_inspector,
    _render_reviewer_visual_rag_inspector,
)
from skin_lesion.app.services import compute_case_saliency_report, extract_dinov2_query_embedding
from skin_lesion.dataclasses import HistoryRecord, PredictionResult, UserRecord
from skin_lesion.persistence.history import HistoryManager
from skin_lesion.persistence.repository import VALID_REVIEW_STATUSES, VALID_REVIEWER_LABELS

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
FAILURE_MODE_TAG_OPTIONS = [
    "mel_nv_confusion",
    "borderline_focus",
    "hair_occlusion",
    "ruler_or_ink_artifact",
    "vignette_border",
    "low_contrast_lesion",
    "rare_class_underconfidence",
    "out_of_distribution",
]


def _date_bound(value, end: bool = False) -> Optional[datetime]:
    if not value:
        return None
    return datetime.combine(value, time.max if end else time.min, tzinfo=timezone.utc)


def records_to_csv(records: Sequence[HistoryRecord]) -> str:
    """Serializes a list of ``HistoryRecord`` rows to CSV text (no image payloads)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "prediction_id",
        "created_at_utc",
        "owner_username",
        "predicted_class",
        "confidence",
        "inconclusive",
        "risk_flags",
        "quality_gate_passed",
        "blur_score",
        "latency_ms",
        "model_version",
        "config_hash",
        "review_status",
        "reviewer_label",
        "retention_expires_at_utc",
    ])
    for r in records:
        writer.writerow([
            r.prediction_id,
            r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "",
            r.owner_username or "",
            r.predicted_class,
            f"{r.confidence:.4f}",
            int(bool(r.inconclusive)),
            "|".join(r.risk_flags),
            int(bool(r.quality_gate_passed)),
            f"{r.blur_score:.2f}" if r.blur_score is not None else "",
            f"{r.latency_ms:.1f}" if r.latency_ms is not None else "",
            r.model_version,
            r.config_hash or "",
            r.review_status or "unreviewed",
            r.reviewer_label or "",
            r.retention_expires_at.strftime("%Y-%m-%d %H:%M:%S") if r.retention_expires_at else "",
        ])
    return buffer.getvalue()


def _activate_and_record_case_view(
    manager: HistoryManager,
    record: HistoryRecord,
    user: Optional[UserRecord],
    surface: str,
) -> None:
    active_context = st.session_state.get("derma_analysis")
    if (
        not active_context
        or active_context.get("source") != "history"
        or active_context.get("case_id") != record.prediction_id
    ):
        image = manager.load_image(record)
        set_history_context(record, image, owner_user_id=user.user_id if user else None)
        st.rerun()

    viewed_key = f"history_viewed_{user.role if user else 'anon'}_{record.prediction_id}"
    if not st.session_state.get(viewed_key):
        try:
            manager.record_view(record.prediction_id, actor=user, surface=surface)
            st.session_state[viewed_key] = True
        except Exception as exc:
            st.warning(f"Case audit event could not be recorded: {exc}")


def _render_audit_trail(manager: HistoryManager, prediction_id: str, user: Optional[UserRecord]) -> None:
    events = manager.list_audit_events(prediction_id, actor=user)
    with st.expander(f"Audit history · {len(events)} event(s)", expanded=True):
        if events:
            rows = []
            for e in events:
                actor_label = e.get("actor_username") or e.get("actor_user_id") or "system"
                if e.get("actor_role"):
                    actor_label = f"{actor_label} ({e['actor_role']})"
                rows.append({
                    "Event": e["event_type"],
                    "Actor": actor_label,
                    "Time": e["event_at"].strftime("%Y-%m-%d %H:%M:%S UTC") if e.get("event_at") else "—",
                    "Details": json.dumps(e["details"], sort_keys=True),
                })
            st.dataframe(rows, hide_index=True, width="stretch")
        else:
            st.caption("No audit events are recorded for this case yet.")


def _render_my_cases(manager: HistoryManager, user: Optional[UserRecord]) -> None:
    counts = manager.summary_counts(actor=user)
    section("MY CASE OVERVIEW", "Scoped to your account · 90-day retention")
    cards = st.columns(4)
    vals = [
        ("My saved cases", str(counts["total"])),
        ("High-risk flagged", str(counts["high_risk"])),
        ("Inconclusive", str(counts["inconclusive"])),
        ("Expiring ≤ 14 days", str(counts["expiring_soon"])),
    ]
    for col, (label, value) in zip(cards, vals):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )
    by_class = counts.get("by_class") or {}
    if by_class:
        st.caption(
            "My saved cases by predicted class · "
            + " · ".join(f"{cls} {n}" for cls, n in by_class.items())
        )

    with st.expander("Filters", expanded=True):
        search = st.text_input(
            "Search case ID or model version",
            placeholder="Enter a case ID or model version",
            key="doc_hist_search",
        )
        c1, c2, c3, c4 = st.columns(4)
        start = c1.date_input("From", value=None, key="doc_hist_start")
        end = c2.date_input("Through", value=None, key="doc_hist_end")
        cls = c3.selectbox("Predicted class", ["All"] + CLASSES, key="doc_hist_cls")
        min_conf, max_conf = c4.slider(
            "Confidence range", 0.0, 1.0, (0.0, 1.0), 0.01, key="doc_hist_conf"
        )
        c5, c6, c7 = st.columns(3)
        high_only = c5.checkbox("High-risk only", key="doc_hist_high")
        inc_only = c6.checkbox("Inconclusive only", key="doc_hist_inc")
        page_size = c7.selectbox("Rows per page", [10, 25, 50], index=1, key="doc_hist_psize")

    page_key = "history_page_doctor"
    sig_key = "history_filter_signature_doctor"
    if page_key not in st.session_state:
        st.session_state[page_key] = 0

    class_filter = None if cls == "All" else cls
    min_filter = min_conf if min_conf > 0 else None
    max_filter = max_conf if max_conf < 1 else None
    start_dt, end_dt = _date_bound(start), _date_bound(end, True)
    inconclusive_filter = True if inc_only else None

    filter_signature = (
        search.strip(),
        start,
        end,
        class_filter,
        min_conf,
        max_conf,
        high_only,
        inc_only,
        page_size,
    )
    if st.session_state.get(sig_key) != filter_signature:
        st.session_state[page_key] = 0
        st.session_state[sig_key] = filter_signature

    count = manager.count_history(
        class_filter=class_filter,
        min_confidence=min_filter,
        max_confidence=max_filter,
        start_date=start_dt,
        end_date=end_dt,
        inconclusive=inconclusive_filter,
        risk_only=high_only,
        search=search.strip() or None,
        actor=user,
    )
    records = manager.list_history(
        class_filter=class_filter,
        min_confidence=min_filter,
        max_confidence=max_filter,
        start_date=start_dt,
        end_date=end_dt,
        inconclusive=inconclusive_filter,
        risk_only=high_only,
        search=search.strip() or None,
        limit=page_size,
        offset=st.session_state[page_key] * page_size,
        actor=user,
    )
    total_pages = max(1, (count + page_size - 1) // page_size)
    prev_col, next_col, info_col = st.columns([1, 1, 4])
    if prev_col.button("← Previous", disabled=st.session_state[page_key] <= 0, key="doc_prev"):
        st.session_state[page_key] -= 1
        st.rerun()
    if next_col.button("Next →", disabled=st.session_state[page_key] + 1 >= total_pages, key="doc_next"):
        st.session_state[page_key] += 1
        st.rerun()
    info_col.caption(f"Page {st.session_state[page_key] + 1} of {total_pages} · {count} matching cases")

    if not records:
        st.markdown(
            '<div class="empty-state"><b>No saved cases in your history</b>'
            '<span>Cases appear here after you explicitly consent to save them in Upload &amp; Triage.</span></div>',
            unsafe_allow_html=True,
        )
        return

    table = []
    for record in records:
        note_snippet = (record.clinical_note_preview or "").strip()
        if len(note_snippet) > 48:
            note_snippet = note_snippet[:45] + "…"
        table.append({
            "Case ID": record.prediction_id[:12],
            "Timestamp": record.created_at.strftime("%Y-%m-%d %H:%M UTC"),
            "Class": record.predicted_class,
            "Confidence": f"{record.confidence:.1%}" + (" (Inconclusive)" if record.inconclusive else ""),
            "Risk Flags": ", ".join(record.risk_flags) if record.risk_flags else "—",
            "Clinical Note": note_snippet or "—",
            "Expires": record.retention_expires_at.strftime("%Y-%m-%d") if record.retention_expires_at else "—",
        })
    st.dataframe(table, hide_index=True, width="stretch")

    choices = {
        f"{r.created_at:%Y-%m-%d %H:%M} · {r.predicted_class} · {r.prediction_id[:10]}": r
        for r in records
    }
    chosen_label = st.selectbox("Open case details", ["Select a case…"] + list(choices), key="doc_open_case")
    if chosen_label == "Select a case…":
        return
    record = choices[chosen_label]
    _activate_and_record_case_view(manager, record, user, surface="my_case_history")

    section("CASE DETAILS")
    st.caption(
        f"Case ID · {record.prediction_id} · Created {record.created_at:%Y-%m-%d %H:%M UTC} · "
        f"Retention expires {record.retention_expires_at:%Y-%m-%d UTC}"
    )
    active_ctx = st.session_state.get("derma_analysis")
    render_analysis_context(active_ctx, compact=False, show_image=True)
    case_img = active_ctx.get("image") if isinstance(active_ctx, dict) else None
    if case_img is not None:
        pseudo_res = PredictionResult(
            predicted_class=record.predicted_class,
            confidence=record.confidence,
            class_probabilities=dict(record.probabilities),
            is_inconclusive=record.inconclusive,
            risk_flags=list(record.risk_flags),
            model_version=record.model_version,
            config_hash=record.config_hash or "",
            quality_gate_passed=record.quality_gate_passed,
            blur_score=record.blur_score or 0.0,
        )
        emb = extract_dinov2_query_embedding(case_img)
        sal = compute_case_saliency_report(case_img, pseudo_res, model_version=record.model_version)
        _render_doctor_saliency_panel(sal, pseudo_res, key_prefix=f"hist_doc_{record.prediction_id[:10]}")
        _render_doctor_visual_rag_atlas(pseudo_res, emb)

    section("CLINICAL NOTES", "Append-only clinical observations · predictions are never modified")
    notes = manager.list_reviews(record.prediction_id, actor=user)
    if notes:
        for n in notes:
            ts = n.created_at.strftime("%Y-%m-%d %H:%M UTC") if n.created_at else "—"
            author = escape(n.author_username or "doctor")
            safe_note = escape(n.clinical_notes or "").replace("\n", "<br>")
            st.markdown(
                f'<div class="surface-card" style="margin-bottom:6px">'
                f'<div class="doc-meta">@{author} · {escape(ts)}</div>'
                f'<div style="margin-top:4px">{safe_note}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("No clinical notes recorded for this case yet.")

    if user is not None and user.role == "doctor":
        with st.form(f"add_clinical_note_form_{record.prediction_id}", clear_on_submit=True):
            new_note = st.text_area(
                "Add follow-up clinical note",
                placeholder="Add dermoscopic observation, biopsy referral status, or patient follow-up note…",
                max_chars=4000,
            )
            add_note_btn = st.form_submit_button("Append clinical note")
        if add_note_btn:
            if not new_note or not new_note.strip():
                st.warning("Enter a clinical note before submitting.")
            else:
                try:
                    manager.add_clinical_note(user, record.prediction_id, new_note)
                    st.success("Clinical note appended to case.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save clinical note: {exc}")

    _render_audit_trail(manager, record.prediction_id, user)

    delete_key = f"confirm_delete_{record.prediction_id}"
    if st.checkbox(
        "I understand this permanently deletes this case and its saved image.",
        key=delete_key,
    ):
        if st.button("Delete case", type="primary", key=f"delete_{record.prediction_id}"):
            try:
                if manager.delete_record(record.prediction_id, actor=user):
                    clear_context_if_case(record.prediction_id)
                    st.success("Case and associated image deleted.")
                    st.session_state.pop(
                        f"history_viewed_{user.role if user else 'anon'}_{record.prediction_id}",
                        None,
                    )
                    st.rerun()
                else:
                    st.error("Case could not be deleted; it may already have expired.")
            except Exception as exc:
                st.error(f"Could not delete case: {exc}")


def _render_review_queue(manager: HistoryManager, user: UserRecord) -> None:
    counts = manager.summary_counts(actor=user)
    section("ML REVIEW QUEUE OVERVIEW", "Cross-case model audit · all consent-saved cases")
    cards = st.columns(4)
    vals = [
        ("Total saved cases", str(counts["total"])),
        ("Needs ML review", str(counts.get("unreviewed", 0))),
        ("High-risk flagged", str(counts["high_risk"])),
        ("Inconclusive", str(counts["inconclusive"])),
    ]
    for col, (label, value) in zip(cards, vals):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div></div>',
                unsafe_allow_html=True,
            )

    model_versions = manager.repository.distinct_model_versions()
    with st.expander("Review Queue Filters", expanded=True):
        search = st.text_input(
            "Search case ID, model version, or owner username",
            placeholder="e.g. demo_doctor or 1.0.0",
            key="rev_hist_search",
        )
        r1, r2, r3, r4 = st.columns(4)
        review_status_choice = r1.selectbox(
            "Review status",
            ["All", "unreviewed", *VALID_REVIEW_STATUSES],
            index=0,
            key="rev_hist_status",
        )
        inc_choice = r2.selectbox(
            "Inconclusive state",
            ["Any", "Inconclusive only", "Confident only"],
            index=0,
            key="rev_hist_inc",
        )
        risk_flags_selected = r3.multiselect(
            "High-risk flags",
            options=["mel", "bcc", "akiec"],
            default=[],
            key="rev_hist_risk_flags",
        )
        version_choice = r4.selectbox(
            "Model version",
            ["All", *model_versions],
            index=0,
            key="rev_hist_version",
        )

        r5, r6, r7, r8 = st.columns(4)
        start = r5.date_input("From", value=None, key="rev_hist_start")
        end = r6.date_input("Through", value=None, key="rev_hist_end")
        cls = r7.selectbox("Predicted class", ["All"] + CLASSES, key="rev_hist_cls")
        owner_filter = r8.text_input("Owner username", placeholder="Any owner", key="rev_hist_owner")

        r9, r10, r11 = st.columns(3)
        qg_warning_only = r9.checkbox("QualityGate borderline focus only (<35)", key="rev_hist_qgwarn")
        priority_sort = r10.checkbox("Prioritize unreviewed & high-risk first", value=True, key="rev_hist_prio")
        page_size = r11.selectbox("Rows per page", [10, 25, 50], index=1, key="rev_hist_psize")

    page_key = "history_page_ml_reviewer"
    sig_key = "history_filter_signature_ml_reviewer"
    if page_key not in st.session_state:
        st.session_state[page_key] = 0

    class_filter = None if cls == "All" else cls
    status_filter = None if review_status_choice == "All" else review_status_choice
    version_filter = None if version_choice == "All" else version_choice
    if inc_choice == "Inconclusive only":
        inc_filter: Optional[bool] = True
    elif inc_choice == "Confident only":
        inc_filter = False
    else:
        inc_filter = None
    start_dt, end_dt = _date_bound(start), _date_bound(end, True)
    owner_clean = owner_filter.strip() or None
    risk_flag_filter: Optional[List[str]] = list(risk_flags_selected) if risk_flags_selected else None

    filter_signature = (
        search.strip(),
        status_filter,
        inc_filter,
        tuple(risk_flags_selected),
        version_filter,
        start,
        end,
        class_filter,
        owner_clean,
        qg_warning_only,
        priority_sort,
        page_size,
    )
    if st.session_state.get(sig_key) != filter_signature:
        st.session_state[page_key] = 0
        st.session_state[sig_key] = filter_signature

    filter_kwargs: dict[str, Any] = {
        "class_filter": class_filter,
        "start_date": start_dt,
        "end_date": end_dt,
        "inconclusive": inc_filter,
        "search": search.strip() or None,
        "actor": user,
        "model_version": version_filter,
        "risk_flag": risk_flag_filter,
        "review_status": status_filter,
        "owner_username": owner_clean,
        "quality_warning": qg_warning_only,
    }
    count = manager.count_history(**filter_kwargs)
    records = manager.list_history(
        **filter_kwargs,
        limit=page_size,
        offset=st.session_state[page_key] * page_size,
        priority_sort=priority_sort,
    )
    total_pages = max(1, (count + page_size - 1) // page_size)
    prev_col, next_col, info_col, csv_col = st.columns([1, 1, 3, 1.5])
    if prev_col.button("← Previous", disabled=st.session_state[page_key] <= 0, key="rev_prev"):
        st.session_state[page_key] -= 1
        st.rerun()
    if next_col.button("Next →", disabled=st.session_state[page_key] + 1 >= total_pages, key="rev_next"):
        st.session_state[page_key] += 1
        st.rerun()
    info_col.caption(f"Page {st.session_state[page_key] + 1} of {total_pages} · {count} matching cases")
    if records:
        all_matching = manager.list_history(**filter_kwargs, limit=max(count, 1), offset=0, priority_sort=priority_sort)
        csv_col.download_button(
            "Export filtered CSV",
            data=records_to_csv(all_matching),
            file_name="dermaai_review_queue.csv",
            mime="text/csv",
            width="stretch",
        )

    if not records:
        st.markdown(
            '<div class="empty-state"><b>No cases match the active review filters</b>'
            '<span>Adjust filters above or save cases with consent in the workspace.</span></div>',
            unsafe_allow_html=True,
        )
        return

    table = []
    for record in records:
        table.append({
            "Case ID": record.prediction_id[:12],
            "Timestamp": record.created_at.strftime("%Y-%m-%d %H:%M UTC"),
            "Owner": f"@{record.owner_username}" if record.owner_username else "unattributed",
            "Pred Class": record.predicted_class,
            "Conf": f"{record.confidence:.1%}" + (" (INC)" if record.inconclusive else ""),
            "Risk Flags": ", ".join(record.risk_flags) if record.risk_flags else "—",
            "Review Status": record.review_status or "unreviewed",
            "Reviewer Label": record.reviewer_label or "—",
            "Blur": f"{record.blur_score:.1f}" if record.blur_score is not None else "—",
            "Model": record.model_version,
            "Config": (record.config_hash[:10] + "…") if record.config_hash else "—",
        })
    st.dataframe(table, hide_index=True, width="stretch")

    choices = {
        f"[{r.review_status or 'unreviewed'}] {r.created_at:%Y-%m-%d %H:%M} · "
        f"@{r.owner_username or 'anon'} · {r.predicted_class} · {r.prediction_id[:10]}": r
        for r in records
    }
    chosen_label = st.selectbox("Inspect & adjudicate case", ["Select a case…"] + list(choices), key="rev_open_case")
    if chosen_label == "Select a case…":
        return
    record = choices[chosen_label]
    _activate_and_record_case_view(manager, record, user, surface="ml_review_queue")

    section("CASE TELEMETRY & INSPECTION")
    st.caption(
        f"Case ID · {record.prediction_id} · Owner @{record.owner_username or 'unattributed'} · "
        f"Model {record.model_version} · Config hash `{record.config_hash or 'unavailable'}` · "
        f"Blur {f'{record.blur_score:.2f}' if record.blur_score is not None else 'unavailable'} · "
        f"Latency {f'{record.latency_ms:.1f} ms' if record.latency_ms is not None else 'unavailable'}"
    )
    active_ctx = st.session_state.get("derma_analysis")
    render_analysis_context(active_ctx, compact=False, show_image=True)
    case_img = active_ctx.get("image") if isinstance(active_ctx, dict) else None
    if case_img is not None:
        pseudo_res = PredictionResult(
            predicted_class=record.predicted_class,
            confidence=record.confidence,
            class_probabilities=dict(record.probabilities),
            is_inconclusive=record.inconclusive,
            risk_flags=list(record.risk_flags),
            model_version=record.model_version,
            config_hash=record.config_hash or "",
            quality_gate_passed=record.quality_gate_passed,
            blur_score=record.blur_score or 0.0,
        )
        emb = extract_dinov2_query_embedding(case_img)
        sal = compute_case_saliency_report(case_img, pseudo_res, model_version=record.model_version)
        _render_reviewer_saliency_inspector(sal, pseudo_res, key_prefix=f"hist_rev_{record.prediction_id[:10]}")
        _render_reviewer_visual_rag_inspector(pseudo_res, emb)

    all_reviews = manager.list_reviews(record.prediction_id, actor=user)
    clinical_notes = [rv for rv in all_reviews if rv.review_kind == "clinical_note"]
    ml_reviews = [rv for rv in all_reviews if rv.review_kind == "ml_review"]

    col_notes, col_form = st.columns([1, 1.2], gap="large")
    with col_notes:
        section("DOCTOR CLINICAL NOTES (READ-ONLY)")
        if clinical_notes:
            for n in clinical_notes:
                ts = n.created_at.strftime("%Y-%m-%d %H:%M UTC") if n.created_at else "—"
                safe_note = escape(n.clinical_notes or "").replace("\n", "<br>")
                st.markdown(
                    f'<div class="surface-card" style="margin-bottom:6px">'
                    f'<div class="doc-meta">@{escape(n.author_username or "doctor")} · {escape(ts)}</div>'
                    f'<div style="margin-top:4px">{safe_note}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No clinical notes were attached by the submitting doctor.")

        section("ML ADJUDICATION HISTORY")
        if ml_reviews:
            for mr in reversed(ml_reviews):
                ts = mr.created_at.strftime("%Y-%m-%d %H:%M UTC") if mr.created_at else "—"
                tags = escape(", ".join(mr.failure_mode_tags) if mr.failure_mode_tags else "none")
                safe_fnotes = escape(mr.failure_mode_notes or "").replace("\n", "<br>")
                st.markdown(
                    f'<div class="telemetry-card" style="margin-bottom:6px">'
                    f'<div class="doc-meta">@{escape(mr.author_username or "reviewer")} · {escape(ts)} · '
                    f'status=<b>{escape(str(mr.review_status))}</b> · label=<b>{escape(str(mr.reviewer_label or "—"))}</b></div>'
                    f'<div class="doc-meta">Tags: {tags}</div>'
                    f'<div style="margin-top:4px">{safe_fnotes}</div></div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("This case has not been adjudicated by an ML Reviewer yet.")

    with col_form:
        section("SUBMIT ML AUDIT REVIEW", "Appends a new review record without overwriting the prediction")
        latest_ml = ml_reviews[-1] if ml_reviews else None
        default_status_idx = (
            list(VALID_REVIEW_STATUSES).index(latest_ml.review_status)
            if (latest_ml and latest_ml.review_status in VALID_REVIEW_STATUSES)
            else 0
        )
        label_options = ["(Unassigned)", *VALID_REVIEWER_LABELS]
        default_label_idx = (
            label_options.index(latest_ml.reviewer_label)
            if (latest_ml and latest_ml.reviewer_label in label_options)
            else 0
        )
        with st.form(f"ml_review_form_{record.prediction_id}", clear_on_submit=False):
            sel_status = st.selectbox(
                "Review verdict / status",
                options=list(VALID_REVIEW_STATUSES),
                index=default_status_idx,
            )
            sel_label = st.selectbox(
                "Reviewer reference / ground-truth label",
                options=label_options,
                index=default_label_idx,
            )
            sel_tags = st.multiselect(
                "Failure mode / artifact tags",
                options=FAILURE_MODE_TAG_OPTIONS,
                default=[t for t in (latest_ml.failure_mode_tags if latest_ml else []) if t in FAILURE_MODE_TAG_OPTIONS],
            )
            sel_notes = st.text_area(
                "Failure mode & calibration notes",
                value=(latest_ml.failure_mode_notes or "") if latest_ml else "",
                max_chars=4000,
                placeholder="Document calibration error, hair/ruler artifact, or reason for disagreement…",
            )
            submit_review_btn = st.form_submit_button("Submit ML audit review", width="stretch")
        if submit_review_btn:
            try:
                manager.submit_review(
                    actor=user,
                    prediction_id=record.prediction_id,
                    review_status=sel_status,
                    reviewer_label=None if sel_label == "(Unassigned)" else sel_label,
                    failure_mode_tags=sel_tags,
                    failure_mode_notes=sel_notes,
                )
                st.success("ML audit review recorded.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not submit review: {exc}")

    _render_audit_trail(manager, record.prediction_id, user)


def render(manager: Optional[HistoryManager], user: Optional[UserRecord] = None) -> None:
    if user is not None:
        require_role(user, "doctor", "ml_reviewer")
    if manager is None:
        st.info("Case history is unavailable because persistence services did not initialize.")
        return
    if user is not None and user.role == "ml_reviewer":
        _render_review_queue(manager, user)
    else:
        _render_my_cases(manager, user)
