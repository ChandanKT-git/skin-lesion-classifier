"""Artifact-backed pooled OOF evaluation and current-case audit views."""
from datetime import datetime
import json

from typing import Optional

import numpy as np
import streamlit as st

from skin_lesion.app.auth import require_role
from skin_lesion.app.components import CLASS_CLINICAL_LABELS, render_analysis_context, section
from skin_lesion.app.context import analysis_view, current_context
from skin_lesion.app.services import (
    MODEL_TRACKS,
    REVIEWER_TRACK_IDS,
    ROOT,
    artifact_signature,
    evaluation_report_path,
    find_bundle,
    get_model_bundle,
    get_track,
    load_all_track_evaluations,
    load_cv_summary,
    load_evaluation_report,
)

DISPLAY_CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def confusion_matrix_data(report, normalized=False):
    """Validate and reorder OOF counts; derive row percentages only from those counts."""
    report_order = report.get("class_order")
    if not isinstance(report_order, list) or len(report_order) != len(DISPLAY_CLASS_ORDER):
        raise ValueError("Evaluation report must provide all seven class labels in class_order.")
    if len(set(report_order)) != len(report_order) or set(report_order) != set(DISPLAY_CLASS_ORDER):
        raise ValueError("Evaluation report class_order does not match the seven supported classes.")
    try:
        raw = np.asarray(report.get("confusion_matrix"), dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("Evaluation report confusion_matrix is missing or invalid.") from exc
    if raw.shape != (7, 7) or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Evaluation report confusion_matrix must be a finite, non-negative 7 by 7 matrix.")
    if not np.allclose(raw, np.round(raw), atol=1e-9):
        raise ValueError("Raw confusion matrix contains non-integer counts.")
    sample_count = report.get("sample_count")
    if isinstance(sample_count, int) and int(raw.sum()) != sample_count:
        raise ValueError(f"Confusion matrix total ({int(raw.sum())}) does not match sample_count ({sample_count}).")

    indices = [report_order.index(label) for label in DISPLAY_CLASS_ORDER]
    raw = raw[np.ix_(indices, indices)].astype(np.int64)
    row_totals = raw.sum(axis=1, keepdims=True)
    normalized_percent = np.divide(
        raw * 100.0, row_totals, out=np.zeros_like(raw, dtype=float), where=row_totals > 0
    )

    saved_normalized = report.get("row_normalized_confusion_matrix")
    saved_consistent = None
    if saved_normalized is not None:
        try:
            saved = np.asarray(saved_normalized, dtype=float)
            expected_saved = np.divide(
                np.asarray(report["confusion_matrix"], dtype=float),
                np.asarray(report["confusion_matrix"], dtype=float).sum(axis=1, keepdims=True),
                out=np.zeros_like(np.asarray(report["confusion_matrix"], dtype=float)),
                where=np.asarray(report["confusion_matrix"], dtype=float).sum(axis=1, keepdims=True) > 0,
            )
            saved_consistent = saved.shape == expected_saved.shape and np.allclose(saved, expected_saved, atol=1e-7)
        except (KeyError, TypeError, ValueError):
            saved_consistent = False
    return DISPLAY_CLASS_ORDER.copy(), (normalized_percent if normalized else raw), normalized_percent, saved_consistent


def _confusion_heatmap(raw_counts, row_percent, normalized):
    import plotly.graph_objects as go

    values = row_percent if normalized else raw_counts
    max_value = 100.0 if normalized else max(float(np.max(values)), 1.0)
    text = [[f"{value:.1f}%" for value in row] for row in row_percent] if normalized else [[f"{int(value):,}" for value in row] for row in raw_counts]
    annotations = []
    for row_idx, row in enumerate(values):
        for col_idx, value in enumerate(row):
            intensity = float(value) / max_value if max_value else 0.0
            annotations.append({
                "x": col_idx, "y": row_idx, "text": text[row_idx][col_idx],
                "showarrow": False,
                "font": {"family": "Inter, sans-serif", "size": 12, "color": "#FFFFFF" if intensity >= 0.52 else "#102A43"},
            })

    customdata = np.empty((7, 7, 4), dtype=object)
    for row_idx, true_class in enumerate(DISPLAY_CLASS_ORDER):
        for col_idx, predicted_class in enumerate(DISPLAY_CLASS_ORDER):
            customdata[row_idx, col_idx] = [true_class, predicted_class, int(raw_counts[row_idx, col_idx]), float(row_percent[row_idx, col_idx])]
    figure = go.Figure(go.Heatmap(
        z=values,
        x=list(range(7)), y=list(range(7)),
        customdata=customdata,
        colorscale=[
            [0.0, "#EFF6FF"], [0.18, "#DBEAFE"], [0.42, "#93C5FD"],
            [0.68, "#3B82F6"], [1.0, "#1E3A8A"],
        ],
        zmin=0, zmax=max_value,
        colorbar={
            "title": {"text": "Row %" if normalized else "Count", "font": {"color": "#CBD5E1"}},
            "tickfont": {"color": "#CBD5E1"}, "outlinecolor": "#334155", "thickness": 14,
        },
        hovertemplate=(
            "True class: %{customdata[0]}<br>Predicted class: %{customdata[1]}"
            "<br>Count: %{customdata[2]:,.0f}<br>Row-normalized: %{customdata[3]:.1f}%<extra></extra>"
        ),
        showscale=True,
    ))
    for idx, value in enumerate(values.diagonal()):
        intensity = float(value) / max_value if max_value else 0.0
        figure.add_shape(
            type="rect", x0=idx - 0.47, x1=idx + 0.47, y0=idx - 0.47, y1=idx + 0.47,
            line={"color": "#FFFFFF" if intensity >= 0.52 else "#1E3A8A", "width": 2.2},
        )
    figure.update_layout(
        height=610, margin={"l": 72, "r": 24, "t": 18, "b": 72},
        paper_bgcolor="#141414", plot_bgcolor="#141414",
        font={"family": "Inter, Geist, sans-serif", "color": "#E2E8F0", "size": 12},
        annotations=annotations,
        xaxis={"tickmode": "array", "tickvals": list(range(7)), "ticktext": DISPLAY_CLASS_ORDER,
               "title": "Predicted class", "side": "bottom", "showgrid": False, "zeroline": False,
               "tickfont": {"size": 12, "color": "#CBD5E1"}},
        yaxis={"tickmode": "array", "tickvals": list(range(7)), "ticktext": DISPLAY_CLASS_ORDER,
               "title": "Actual class", "autorange": "reversed", "showgrid": False, "zeroline": False,
               "tickfont": {"size": 12, "color": "#CBD5E1"}},
        hoverlabel={"bgcolor": "#0F172A", "bordercolor": "#60A5FA", "font": {"color": "#F8FAFC", "size": 12}},
    )
    return figure


def _plot_curves(report, key, heading, xname, yname):
    curves = report.get(key) or {}
    available = [(name, data) for name, data in curves.items() if data.get(xname) and data.get(yname)]
    if not available:
        st.info(f"{heading} are not present in the OOF evaluation artifact.")
        return
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4), facecolor="#141414")
    ax.set_facecolor("#141414")
    greys = ["#FFFFFF", "#D4D4D8", "#A1A1AA", "#71717A", "#52525B", "#3F3F46", "#27272A"]
    for i, (name, curve) in enumerate(available):
        auc = curve.get("auc")
        label = f"{name}" + (f" · {auc:.3f}" if isinstance(auc, (float, int)) else "")
        ax.plot(curve[xname], curve[yname], color=greys[i % len(greys)], lw=1.6, label=label)
    if key == "roc_curves":
        ax.plot([0, 1], [0, 1], color="#52525B", ls="--", lw=1)
    ax.set_xlabel(xname.upper(), color="#A1A1AA")
    ax.set_ylabel(yname.upper(), color="#A1A1AA")
    ax.tick_params(colors="#A1A1AA")
    ax.grid(color="#292929", linewidth=.6)
    for spine in ax.spines.values():
        spine.set_color("#292929")
    ax.legend(frameon=False, labelcolor="#D4D4D8", ncol=4, fontsize=8)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _ci_bounds(value):
    if isinstance(value, dict) and value.get("lower") is not None and value.get("upper") is not None:
        return value["lower"], value["upper"]
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return value[0], value[1]
    return None


def _render_doctor_evidence_summary(report, summary, bundle) -> None:
    """Renders a clinician-oriented summary of high-risk sensitivity, specificity, and operating limits."""
    per_recall = report.get("per_class_recall") or {}
    recalls_ci = report.get("per_class_recall_95_ci") or {}
    high = (report.get("high_risk_vs_benign_sensitivity_at_90_specificity") or {}).get("pooled_outer_test") or {}

    section("HIGH-RISK CLINICAL SENSITIVITY SUMMARY", "Pooled 5-fold out-of-fold evaluation · 95% lesion-bootstrap CIs")
    rows = []
    for cls in ("mel", "bcc", "akiec"):
        rec = per_recall.get(cls)
        ci = _ci_bounds(recalls_ci.get(cls))
        rows.append({
            "High-Risk Category": CLASS_CLINICAL_LABELS.get(cls, cls.upper()),
            "Sensitivity (Recall)": f"{rec:.1%}" if isinstance(rec, (int, float)) else "Unavailable",
            "95% Confidence Interval": f"{ci[0]:.1%} – {ci[1]:.1%}" if ci else "Unavailable",
            "Specificity Constraint": "≥ 80.0% per-class",
        })
    st.dataframe(rows, hide_index=True, use_container_width=True)

    if isinstance(high.get("sensitivity"), (int, float)):
        st.caption(
            f"Composite high-risk vs. benign sensitivity at 90% validation specificity: "
            f"{high['sensitivity']:.1%} (measured outer-fold specificity {high.get('specificity', 0):.1%})."
        )

    section("CLINICAL OPERATING SCOPE & LIMITATIONS")
    st.markdown(
        '<div class="surface-card">'
        '<ul style="margin:0;padding-left:18px">'
        '<li><b>Intended Use:</b> Research triage decision-support on dermatoscopic images across 7 HAM10000 categories.</li>'
        '<li><b>Independent High-Risk Escalation:</b> Melanoma, BCC, and AKIEC trigger independent threshold alerts even when a benign lesion class ranks first.</li>'
        '<li><b>Inconclusive Referral:</b> Predictions below the global confidence floor require direct clinician examination.</li>'
        '<li><b>Out-of-Scope Inputs:</b> Not validated for macroscopic smartphone photos, mucosal/nail lesions, or non-dermoscopic clinical photography.</li>'
        '</ul></div>',
        unsafe_allow_html=True,
    )
    if bundle:
        st.caption(
            f"Active deployed checkpoint: Version `{bundle.model_version}` · Backbone `{bundle.backbone_name}` · "
            "Detailed technical ROC/PR curves, confusion matrices, and review analytics are scoped to the ML Reviewer persona."
        )


def _render_reviewer_analytics_and_access_log(history_manager, users_repo) -> None:
    if history_manager is not None:
        section(
            "SAVED-CASE REVIEW ANALYTICS",
            "Adjudicated saved cases · not validated ground truth · never mixed with pooled OOF metrics",
        )
        try:
            analytics = history_manager.repository.review_analytics()
            a1, a2, a3, a4 = st.columns(4)
            by_status = analytics.get("by_review_status") or {}
            a1.metric("Total saved cases", str(analytics.get("total_cases", 0)))
            a2.metric("Unreviewed", str(by_status.get("unreviewed", 0)))
            a3.metric("Confirmed / Disagree", f"{by_status.get('confirmed', 0)} / {by_status.get('disagree', 0)}")
            agree_rate = analytics.get("label_agreement_rate")
            a4.metric(
                "Reviewer vs. Top-1 agreement",
                f"{agree_rate:.1%} (n={analytics.get('label_compared', 0)})" if agree_rate is not None else "—",
            )
            tag_counts = analytics.get("failure_mode_tag_counts") or {}
            version_counts = analytics.get("by_model_version") or {}
            tcol1, tcol2 = st.columns(2)
            with tcol1:
                st.caption("Failure-mode tag frequency across adjudicated cases")
                if tag_counts:
                    st.dataframe(
                        [{"Failure Mode Tag": k, "Cases": v} for k, v in tag_counts.items()],
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No failure-mode tags recorded yet.")
            with tcol2:
                st.caption("Saved cases by model version")
                if version_counts:
                    st.dataframe(
                        [{"Model Version": k, "Saved Cases": v} for k, v in version_counts.items()],
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No saved cases recorded yet.")
        except Exception as exc:
            st.warning(f"Review analytics could not be loaded: {exc}")

    if users_repo is not None:
        with st.expander("Workspace Authentication & Access Log (latest 200 events)", expanded=False):
            try:
                auth_events = users_repo.list_auth_events(limit=200)
                if auth_events:
                    st.dataframe(
                        [
                            {
                                "Event ID": e["event_id"],
                                "Event": e["event_type"],
                                "Username": f"@{e['username']}" if e.get("username") else "—",
                                "Time": e["event_at"].strftime("%Y-%m-%d %H:%M:%S UTC") if e.get("event_at") else "—",
                                "Details": json.dumps(e["details"], sort_keys=True),
                            }
                            for e in auth_events
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("No authentication events recorded yet.")
            except Exception as exc:
                st.warning(f"Access log is unavailable: {exc}")


def _render_cross_track_benchmark_table(active_track_id: Optional[str]) -> None:
    all_reports = load_all_track_evaluations()
    if len(all_reports) < 2:
        return
    section(
        "CROSS-ARCHITECTURE OOF BENCHMARK (ALL 4 TRACKS)",
        "Pooled 5-fold out-of-fold comparison across 10,015 HAM10000 images · zero lesion leakage",
    )
    rows = []
    for tid in REVIEWER_TRACK_IDS:
        rep = all_reports.get(tid)
        if not rep:
            continue
        track = MODEL_TRACKS[tid]
        cm = np.asarray(rep.get("confusion_matrix") or [[0]], dtype=float)
        top1_acc = float(np.trace(cm) / cm.sum()) if cm.size == 49 and cm.sum() > 0 else None
        per_rec = rep.get("per_class_recall") or {}
        bal_acc = float(np.mean(list(per_rec.values()))) if per_rec else None
        hr = (rep.get("high_risk_vs_benign_sensitivity_at_90_specificity") or {}).get("pooled_outer_test") or {}
        melnv = rep.get("mel_nv_confusion") or {}
        marker = "★ ACTIVE" if tid == active_track_id else ""
        rows.append({
            "Active": marker,
            "Track": track.display_name.split("·")[0].strip(),
            "Architecture": track.architecture,
            "Top-1 Acc": f"{top1_acc:.2%}" if top1_acc is not None else "—",
            "Balanced Acc": f"{bal_acc:.2%}" if bal_acc is not None else "—",
            "Macro F1": f"{rep['macro_f1']:.4f}" if isinstance(rep.get("macro_f1"), (int, float)) else "—",
            "HR Sens @ 90% Spec": f"{hr['sensitivity']:.2%}" if isinstance(hr.get("sensitivity"), (int, float)) else "—",
            "Mel Recall": f"{per_rec['mel']:.2%}" if isinstance(per_rec.get("mel"), (int, float)) else "—",
            "BCC Recall": f"{per_rec['bcc']:.2%}" if isinstance(per_rec.get("bcc"), (int, float)) else "—",
            "AKIEC Recall": f"{per_rec['akiec']:.2%}" if isinstance(per_rec.get("akiec"), (int, float)) else "—",
            "Mel↔Nevus Conf": (
                f"{melnv['bidirectional_confusion_rate']:.2%}"
                if isinstance(melnv.get("bidirectional_confusion_rate"), (int, float))
                else "—"
            ),
            "ECE (Calibrated)": (
                f"{rep['ece_after_temperature_scaling']:.4f}"
                if isinstance(rep.get("ece_after_temperature_scaling"), (int, float))
                else "—"
            ),
        })
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)


def render(history_manager=None, user=None, users_repo=None, track_id: Optional[str] = None) -> None:
    if user is not None:
        require_role(user, "doctor", "ml_reviewer")
    is_doctor = user is not None and user.role == "doctor"

    context = current_context()
    section("CURRENT ANALYSIS", "Individual result · not a dataset metric")
    render_analysis_context(context, compact=False, show_image=True)
    analysis = analysis_view(context)
    if not is_doctor and analysis and analysis.get("config_hash"):
        with st.expander("Analysis metadata"):
            st.write({
                "source": analysis.get("source"), "model_version": analysis.get("model_version"),
                "configuration_hash": analysis.get("config_hash"),
                "quality_gate_passed": analysis.get("quality_gate_passed"),
                "sharpness_score": analysis.get("blur_score"),
                "inference_seconds": analysis.get("elapsed"),
            })
    if analysis and analysis.get("case_id") and history_manager is not None:
        section("CASE AUDIT EVENTS", "Persisted case activity")
        try:
            events = history_manager.list_audit_events(analysis["case_id"], actor=user)
            if events:
                st.dataframe(
                    [
                        {
                            "Event": e["event_type"],
                            "Actor": e.get("actor_username") or e.get("actor_role") or "system",
                            "Time": e["event_at"],
                            "Details": json.dumps(e["details"], sort_keys=True),
                        }
                        for e in events
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("No audit events are recorded for this case yet.")
        except Exception as exc:
            st.warning(f"Case audit events are unavailable: {exc}")

    active_track = get_track(track_id)
    if not is_doctor:
        _render_cross_track_benchmark_table(active_track.track_id)

    section(
        f"GLOBAL MODEL EVALUATION · {active_track.display_name.split('·')[0].strip().upper()}",
        f"Pooled out-of-fold results for track '{active_track.track_id}'",
    )
    report = load_evaluation_report(active_track.track_id)
    summary = load_cv_summary(active_track.track_id)
    report_path = evaluation_report_path(active_track.track_id)
    if report is None:
        st.info(f"The pooled evaluation report is missing or invalid (`{report_path.relative_to(ROOT)}`). Generate it with `python scripts/evaluate.py` after producing OOF predictions.")
        return

    sample_count = report.get("sample_count")
    sample_label = f"{sample_count:,}" if isinstance(sample_count, int) else "sample count unavailable"
    scope = (summary or {}).get("oof_run_scope") or report.get("oof_run_scope")
    fold_count = (summary or {}).get("n_folds_executed")
    provenance = f"{scope} · {fold_count} folds (from cv_summary.json)" if scope and fold_count is not None else (scope or "scope metadata unavailable")
    section("POOLED CROSS-VALIDATION", f"{sample_label} held-out samples · {provenance}")
    signature = artifact_signature(report_path)
    if signature:
        modified = datetime.fromtimestamp(signature[1] / 1_000_000_000).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        st.caption(f"Source: `{report_path.relative_to(ROOT)}` · modified {modified} · {signature[2]:,} bytes")
    report_meta = report.get("evaluation_metadata") or {}
    if report_meta:
        versions = ", ".join(report_meta.get("model_versions", [])) or "unavailable"
        st.caption(f"OOF source: `{report_meta.get('source_oof', 'unavailable')}` · model versions: {versions} · report config hash: {report_meta.get('config_hash', 'unavailable')}")
    else:
        st.caption("This legacy report has no embedded OOF source/config provenance. Fold scope is read from `cv_summary.json` and is not linked by a run ID.")
    st.markdown("<div class='amber-box'>These pooled outer-fold results summarize cross-validation. They do not represent the selected deployment checkpoint's individual performance.</div>", unsafe_allow_html=True)

    high = (report.get("high_risk_vs_benign_sensitivity_at_90_specificity") or {}).get("pooled_outer_test") or {}
    roc_values = [v.get("auc") for v in (report.get("roc_curves") or {}).values() if isinstance(v, dict) and isinstance(v.get("auc"), (float, int))]
    macro_roc = float(np.mean(roc_values)) if roc_values else None
    per_recall = report.get("per_class_recall") or {}
    high_risk_recalls = [per_recall[c] for c in ("mel", "bcc", "akiec") if isinstance(per_recall.get(c), (float, int))]
    mean_high_risk_recall = float(np.mean(high_risk_recalls)) if high_risk_recalls else None
    metrics = [
        ("Macro F1", report.get("macro_f1")), ("Weighted F1", report.get("weighted_f1")),
        ("Mean high-risk class recall", mean_high_risk_recall),
        ("High-risk sensitivity · 90% spec", high.get("sensitivity")),
        ("Melanoma recall", per_recall.get("mel")), ("BCC recall", per_recall.get("bcc")),
        ("AKIEC recall", per_recall.get("akiec")), ("Macro ROC-AUC", macro_roc),
        ("ECE · calibrated", report.get("ece_after_temperature_scaling")),
    ]
    available = [(label, value) for label, value in metrics if isinstance(value, (int, float))]
    for row in range(0, len(available), 4):
        cols = st.columns(min(4, len(available) - row))
        for col, (label, value) in zip(cols, available[row:row + 4]):
            with col:
                st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value:.3f}</div></div>', unsafe_allow_html=True)
    if not available:
        st.info("No top-level metrics are available in this report.")

    bundle_path = find_bundle(active_track.track_id)
    try:
        bundle = get_model_bundle(str(bundle_path) if bundle_path else None, track_id=active_track.track_id)
    except Exception as exc:
        bundle = None
        if not is_doctor:
            st.warning(f"The selected bundle metadata could not be read: {exc}")

    if is_doctor:
        _render_doctor_evidence_summary(report, summary, bundle)
        return

    section("DEPLOYED CHECKPOINT", "Single-fold bundle currently selected by the inference service · separate from pooled OOF")
    if bundle:
        deployed_fold = bundle.metadata.get("deployment_fold")
        st.caption(f"Version {bundle.model_version} · fold {deployed_fold if deployed_fold is not None else 'unavailable in bundle metadata'} · backbone {bundle.backbone_name} · config `{bundle.config_hash}`")
        st.caption("Pooled OOF metrics do not represent this checkpoint's individual performance.")
        bundle_validation = bundle.metadata.get("validation_metrics") or {}
        if bundle_validation:
            st.caption("Bundle-recorded selected-fold validation metrics (selection data; not an independent test estimate):")
            validation_values = [(name.replace("_", " ").title(), value) for name, value in bundle_validation.items() if isinstance(value, (int, float))]
            if validation_values:
                st.dataframe([{"Metric": name, "Value": value} for name, value in validation_values], hide_index=True, use_container_width=True)
        else:
            st.caption("No selected-fold validation metrics are embedded in this bundle.")
        report_config_hash = report_meta.get("config_hash")
        if report_config_hash and report_config_hash != bundle.config_hash:
            st.warning("The OOF evaluation artifact was generated with a different configuration hash than the deployed bundle. OOF metrics remain valid for their recorded evaluation run, but do not describe this bundle specifically.")
        if summary:
            mismatches = []
            if summary.get("model_version") and summary["model_version"] != bundle.model_version:
                mismatches.append("model version")
            if summary.get("config_hash") and summary["config_hash"] != bundle.config_hash:
                mismatches.append("configuration hash")
            if summary.get("deployed_fold_idx") is not None and deployed_fold is not None and summary["deployed_fold_idx"] != deployed_fold:
                mismatches.append("deployment fold")
            if mismatches:
                st.warning("The deployed bundle differs from cv_summary.json in " + ", ".join(mismatches) + ". Bundle metadata above is authoritative for inference.")
    else:
        st.info("No readable deployed model bundle is available; deployed checkpoint metadata cannot be shown.")
    if summary:
        st.caption(f"CV training summary: {summary.get('n_folds_executed', 'Unavailable')} folds executed · selected fold {summary.get('deployed_fold_idx', 'Unavailable')}.")
    else:
        st.info("`cv_summary.json` is missing or invalid; CV training summary metadata is unavailable.")

    section("CONFUSION MATRIX", "Pooled OOF predictions · actual classes are rows · predicted classes are columns")
    matrix_view = st.radio(
        "Matrix values", ["Raw Counts", "Row-Normalized (%)"], horizontal=True,
        key="matrix_view", label_visibility="collapsed",
    )
    normalized = matrix_view == "Row-Normalized (%)"
    raw_matrix = report.get("confusion_matrix")
    st.caption("Each diagonal cell is a correct classification. Off-diagonal cells show the classes the model confused. Row percentages divide each count by the number of samples in that actual class.")
    try:
        matrix_order, displayed_matrix, row_percent, saved_consistent = confusion_matrix_data(report, normalized=normalized)
        raw_counts = displayed_matrix if not normalized else confusion_matrix_data(report, normalized=False)[1]
        if saved_consistent is False:
            st.warning("The saved normalized matrix does not match its raw counts. This view uses percentages recomputed from the validated raw matrix.")
        st.plotly_chart(
            _confusion_heatmap(raw_counts, row_percent, normalized),
            use_container_width=True, key="oof_confusion_heatmap",
            config={"displayModeBar": False, "responsive": True},
        )
        st.caption("Blue intensity encodes count or row percentage. The outlined diagonal emphasizes correct classifications; labels and hover details retain exact values.")
    except ValueError as exc:
        st.info(f"A trustworthy seven-class confusion matrix is unavailable: {exc} Regenerate it with `python scripts/evaluate.py`.")
        matrix_order = report.get("class_order")
        raw_counts = report.get("confusion_matrix")

    per_precision = report.get("per_class_precision") or {}
    per_f1 = report.get("per_class_f1") or {}
    support = report.get("per_class_support") or {}
    recalls_ci = report.get("per_class_recall_95_ci") or {}
    specificity = {}
    if raw_matrix and matrix_order:
        try:
            cm = np.asarray(raw_matrix, dtype=float)
            if cm.shape == (len(matrix_order), len(matrix_order)):
                for i, cls in enumerate(matrix_order):
                    tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
                    fp = cm[:, i].sum() - cm[i, i]
                    denom = tn + fp
                    specificity[cls] = tn / denom if denom else None
        except (TypeError, ValueError):
            pass
    classes = [c for c in ("mel", "bcc", "akiec") if matrix_order and c in matrix_order]
    classes.extend(c for c in (matrix_order or []) if c not in classes)
    section("PER-CLASS PERFORMANCE", "Specificity derived from the report's raw confusion matrix")
    rows = []
    for cls in classes:
        ci = _ci_bounds(recalls_ci.get(cls))
        rows.append({
            "Class": cls, "Precision": per_precision.get(cls), "Recall": per_recall.get(cls),
            "Recall 95% CI": f"{ci[0]:.3f}–{ci[1]:.3f}" if ci else "Unavailable",
            "Specificity": specificity.get(cls), "F1": per_f1.get(cls), "Support": support.get(cls),
        })
    if rows:
        st.dataframe(rows, hide_index=True, use_container_width=True)
    else:
        st.info("Per-class rows require a class_order in the evaluation report.")

    section("DISCRIMINATION AND CALIBRATION")
    left, right = st.columns(2)
    with left:
        _plot_curves(report, "roc_curves", "ROC curves", "fpr", "tpr")
    with right:
        _plot_curves(report, "pr_curves", "Precision-recall curves", "recall", "precision")
    before, after = report.get("ece_before_temperature_scaling"), report.get("ece_after_temperature_scaling")
    if isinstance(before, (int, float)) and isinstance(after, (int, float)):
        st.markdown(f"**Expected calibration error:** {before:.4f} before temperature scaling → {after:.4f} after scaling.")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(4.8, 2.3), facecolor="#141414")
        ax.set_facecolor("#141414")
        ax.bar(["Before", "After"], [before, after], color=["#71717A", "#F5F5F5"], width=.48)
        ax.set_ylabel("ECE · lower is better", color="#A1A1AA")
        ax.tick_params(colors="#A1A1AA")
        ax.grid(axis="y", color="#292929", linewidth=.6)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_color("#292929")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=False)
        plt.close(fig)
        st.caption("Only aggregate ECE is included; confidence-bin data for a reliability diagram is not in this artifact.")
    else:
        st.info("Calibration ECE values are unavailable in this report.")
    brier = report.get("brier_score")
    if isinstance(brier, (float, int)):
        st.caption(f"Brier score: {brier:.4f}")

    risk = (report.get("high_risk_vs_benign_sensitivity_at_90_specificity") or {}).get("pooled_outer_test") or {}
    if risk:
        section("HIGH-RISK SENSITIVITY AT 90% VALIDATION SPECIFICITY")
        st.write(f"Pooled outer-test sensitivity: {risk.get('sensitivity', 'Unavailable')} · measured specificity: {risk.get('specificity', 'Unavailable')} · positives: {risk.get('high_risk_support', 'Unavailable')} · negatives: {risk.get('benign_support', 'Unavailable')}")
    melnv = report.get("mel_nv_confusion") or {}
    section("MELANOMA ↔ NEVUS REVIEW")
    if isinstance(melnv.get("mel_to_nv_rate"), (int, float)) and isinstance(melnv.get("nv_to_mel_rate"), (int, float)):
        st.write(f"Melanoma predicted as nevus: {melnv.get('mel_to_nv_count', 'Unavailable')} / {melnv.get('mel_support', 'Unavailable')} ({melnv['mel_to_nv_rate']:.1%}) · Nevus predicted as melanoma: {melnv.get('nv_to_mel_count', 'Unavailable')} / {melnv.get('nv_support', 'Unavailable')} ({melnv['nv_to_mel_rate']:.1%})")
    else:
        st.info("Directional melanoma-nevus confusion data is unavailable.")
    st.info("False-negative melanoma image gallery is unavailable: this OOF report has aggregate metrics but no row-level image IDs and authorized image mapping.")
    mel_ci = _ci_bounds(recalls_ci.get("mel"))
    if mel_ci:
        st.caption(f"Melanoma recall bootstrap 95% CI: {mel_ci[0]:.4f}–{mel_ci[1]:.4f} · {report.get('bootstrap_method', 'method unavailable')}")

    _render_reviewer_analytics_and_access_log(history_manager, users_repo)
