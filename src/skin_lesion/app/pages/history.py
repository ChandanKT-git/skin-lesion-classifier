"""Paginated, consent-based SQLite case history."""
from datetime import datetime, time, timezone
import json
import streamlit as st

from skin_lesion.app.components import render_analysis_context, section
from skin_lesion.app.context import clear_context_if_case, set_history_context

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def _date_bound(value, end=False):
    if not value: return None
    return datetime.combine(value, time.max if end else time.min, tzinfo=timezone.utc)


def render(manager, user=None) -> None:
    if manager is None:
        st.info("Case history is unavailable because persistence services did not initialize.")
        return
    total = manager.count_history()
    db = manager.repository.db.get_connection()
    all_risk = int(db.execute("SELECT COUNT(*) FROM predictions WHERE risk_flags_json != '[]'").fetchone()[0])
    inconclusive_count = manager.count_history(inconclusive=True)
    section("AUDIT OVERVIEW", "Only explicitly consented cases · 90-day retention")
    cards = st.columns(4)
    vals = [("Saved cases", str(total)), ("High-risk flagged", str(all_risk) if all_risk is not None else "—"), ("Inconclusive", str(inconclusive_count) if inconclusive_count is not None else "—"), ("Retention", "90 days")]
    for col, (label, value) in zip(cards, vals):
        with col: st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)
    class_counts = db.execute("SELECT predicted_class, COUNT(*) AS n FROM predictions GROUP BY predicted_class ORDER BY predicted_class").fetchall()
    if class_counts:
        st.caption("Saved cases by predicted class · " + " · ".join(f"{row['predicted_class']} {row['n']}" for row in class_counts))
    with st.expander("Filters", expanded=True):
        search = st.text_input("Search case ID or model version", placeholder="Enter a case ID or model version")
        c1,c2,c3,c4 = st.columns(4)
        start = c1.date_input("From", value=None); end = c2.date_input("Through", value=None)
        cls = c3.selectbox("Predicted class", ["All"] + CLASSES)
        min_conf, max_conf = c4.slider("Confidence range", 0.0, 1.0, (0.0, 1.0), .01)
        c5,c6,c7 = st.columns(3)
        high_only = c5.checkbox("High-risk only"); inc_only = c6.checkbox("Inconclusive only")
        page_size = c7.selectbox("Rows per page", [10, 25, 50], index=1)
    page_key = "history_page"
    if "history_page" not in st.session_state: st.session_state[page_key] = 0
    class_filter = None if cls == "All" else cls
    min_filter, max_filter = (min_conf if min_conf > 0 else None), (max_conf if max_conf < 1 else None)
    start_dt, end_dt = _date_bound(start), _date_bound(end, True)
    inconclusive_filter = True if inc_only else None
    filter_signature = (search.strip(), start, end, class_filter, min_conf, max_conf, high_only, inc_only, page_size)
    if st.session_state.get("history_filter_signature") != filter_signature:
        st.session_state[page_key] = 0
        st.session_state["history_filter_signature"] = filter_signature
    count = manager.count_history(class_filter=class_filter, min_confidence=min_filter, max_confidence=max_filter, start_date=start_dt, end_date=end_dt, inconclusive=inconclusive_filter, risk_only=high_only, search=search.strip() or None)
    records = manager.list_history(class_filter=class_filter, min_confidence=min_filter, max_confidence=max_filter, start_date=start_dt, end_date=end_dt, inconclusive=inconclusive_filter, risk_only=high_only, search=search.strip() or None, limit=page_size, offset=st.session_state[page_key]*page_size)
    total_pages = max(1, (count + page_size - 1)//page_size)
    prev_col,next_col,info_col = st.columns([1,1,4])
    if prev_col.button("← Previous", disabled=st.session_state[page_key] <= 0): st.session_state[page_key] -= 1; st.rerun()
    if next_col.button("Next →", disabled=st.session_state[page_key]+1 >= total_pages): st.session_state[page_key] += 1; st.rerun()
    info_col.caption(f"Page {st.session_state[page_key]+1} of {total_pages} · {count} matching cases")
    if not records:
        st.markdown('<div class="empty-state"><b>No saved cases found</b><span>Cases appear here only after explicit consent to save.</span></div>', unsafe_allow_html=True)
        return
    table=[]
    for record in records:
        table.append({"Case ID":record.prediction_id[:12], "Timestamp":record.created_at.strftime("%Y-%m-%d %H:%M UTC"), "Class":record.predicted_class, "Confidence":f"{record.confidence:.1%}", "Risk":", ".join(record.risk_flags) if record.risk_flags else "—", "Model":record.model_version, "Expires":record.retention_expires_at.strftime("%Y-%m-%d") if record.retention_expires_at else "—"})
    st.dataframe(table, hide_index=True, use_container_width=True)
    choices = {f"{r.created_at:%Y-%m-%d %H:%M} · {r.predicted_class} · {r.prediction_id[:10]}":r for r in records}
    chosen_label = st.selectbox("Open case details", ["Select a case…"] + list(choices))
    if chosen_label == "Select a case…": return
    record = choices[chosen_label]
    active_context = st.session_state.get("derma_analysis")
    if not active_context or active_context.get("source") != "history" or active_context.get("case_id") != record.prediction_id:
        image = manager.load_image(record)
        set_history_context(record, image)
        st.rerun()
    else:
        image = active_context.get("image")
    viewed_key = f"history_viewed_{record.prediction_id}"
    if not st.session_state.get(viewed_key):
        try:
            manager.repository.record_audit_event(record.prediction_id, "viewed", {"surface":"case_history"})
            st.session_state[viewed_key] = True
        except Exception as exc:
            st.warning(f"Case audit event could not be recorded: {exc}")
    section("CASE DETAILS")
    st.caption(f"Case ID · {record.prediction_id}")
    render_analysis_context(st.session_state.get("derma_analysis"), compact=False, show_image=True)
    st.caption(f"Created: {record.created_at:%Y-%m-%d %H:%M UTC} · Expires: {record.retention_expires_at:%Y-%m-%d UTC}")
    events = manager.repository.list_audit_events(record.prediction_id)
    with st.expander(f"Audit history · {len(events)} event(s)", expanded=True):
        if events:
            st.dataframe([{"Event": e["event_type"], "Time": e["event_at"], "Details": json.dumps(e["details"], sort_keys=True)} for e in events], hide_index=True, use_container_width=True)
        else:
            st.caption("No audit events are recorded for this case yet.")
    delete_key=f"confirm_delete_{record.prediction_id}"
    if st.checkbox("I understand this permanently deletes this case and its saved image.", key=delete_key):
        if st.button("Delete case", type="primary", key=f"delete_{record.prediction_id}"):
            if manager.delete_record(record.prediction_id):
                clear_context_if_case(record.prediction_id)
                st.success("Case and associated image deleted.")
                st.session_state.pop(f"history_viewed_{record.prediction_id}", None)
                st.rerun()
            else: st.error("Case could not be deleted; it may already have expired.")
