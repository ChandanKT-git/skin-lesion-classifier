"use client";

import Image from "next/image";
import { ChangeEvent, DragEvent, FormEvent, useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  BookOpen,
  ChartNoAxesCombined,
  Check,
  CircleAlert,
  Download,
  FileImage,
  FolderClock,
  ImagePlus,
  Layers3,
  Search,
  ShieldAlert,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { WorkspaceHeader } from "@/components/workspace-header";

type Role = "doctor" | "ml_reviewer";
type Section = "analysis" | "cases" | "evidence" | "model_card";
type ModelCardTab = "overview" | "performance" | "calibration" | "policy" | "dataset" | "limitations";
type WorkspaceData = {
  user: { user_id: string; username: string; role: Role; display_name: string | null; is_demo: boolean };
  tracks: { id: string; label: string; architecture: string; available: boolean }[];
  default_track_id: string;
};
type JsonObject = Record<string, unknown>;
type CaseRecord = {
  prediction_id: string;
  created_at: string;
  predicted_class: string;
  confidence: number;
  inconclusive: boolean;
  risk_flags: string[];
  quality_gate_passed: boolean;
  probabilities: Record<string, number>;
  owner_username: string | null;
  model_version: string;
  config_hash: string | null;
  blur_score: number | null;
  latency_ms: number | null;
  review_status: string | null;
  reviewer_label: string | null;
  retention_expires_at: string | null;
  clinical_note_preview: string | null;
};
type CaseList = { cases: CaseRecord[]; total: number; page: number; page_size: number; pages: number; summary: JsonObject };
type CaseDetails = { case: CaseRecord; reviews: JsonObject[]; audit_events: JsonObject[]; image_url: string | null };
type SaliencyClassMap = {
  target_class: string;
  target_index: number;
  target_probability: number;
  role_label: string;
  focus_area_ratio: number;
  peak_xy: { x: number; y: number };
  spatial_cosine_similarity: number | null;
  hotspot_iou: number | null;
  fused_overlay_url: string;
  vit_overlay_url: string | null;
  cnn_overlay_url: string | null;
};
type SaliencyPayload = {
  available: boolean;
  reason?: string;
  method?: string;
  is_ensemble?: boolean;
  vit_grid_size?: number[] | null;
  cnn_grid_size?: number[] | null;
  crop_image_url?: string;
  primary?: SaliencyClassMap;
  secondary?: SaliencyClassMap | null;
};
type Analysis = {
  analysis_id: string | null;
  dimensions: { width: number; height: number };
  quality: { passed: boolean; blur_score: number; blur_threshold: number; blur_warning_threshold: number; warning: boolean };
  result: {
    predicted_class: string;
    confidence: number;
    class_probabilities: Record<string, number>;
    is_inconclusive: boolean;
    risk_flags: string[];
    model_version: string;
    config_hash: string;
  };
  clinical_summary?: string;
  saliency?: SaliencyPayload;
  visual_rag?: JsonObject;
  decision_trace: { rules: { rule: string; target: string; probability: number; operator: string; threshold: number; triggered: boolean; effect: string }[] } | null;
  latency_ms: number;
  model_track: string;
  ensemble_breakdown: JsonObject | null;
  saved_case: CaseRecord | null;
};
type ImageQualityCheck = {
  status: "checking" | "passed" | "warning" | "rejected" | "error";
  passed: boolean;
  reason: string | null;
  dimensions: { width: number; height: number } | null;
  blur_score: number | null;
  blur_threshold: number;
  blur_warning_threshold: number;
  warning: boolean;
  file_size_bytes: number;
  content_type: string;
};
type TrackComparison = { track_id: string; label: string; model_version?: string; predicted_class?: string; confidence?: number; inconclusive?: boolean; risk_flags?: string[]; class_probabilities?: Record<string, number>; latency_ms?: number; error?: string | null };

const classLabels: Record<string, string> = {
  akiec: "Actinic keratoses / intraepithelial carcinoma",
  bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis-like lesion",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic nevus",
  vasc: "Vascular lesion",
};
const reviewTags = ["mel_nv_confusion", "borderline_focus", "hair_occlusion", "ruler_or_ink_artifact", "vignette_border", "low_contrast_lesion", "rare_class_underconfidence", "out_of_distribution"];
const statuses = ["confirmed", "disagree", "uncertain", "excluded"];

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...init, cache: "no-store" });
  const data = await response.json().catch(() => ({})) as JsonObject;
  if (!response.ok) {
    const detail = data.detail;
    throw new Error(typeof detail === "string" ? detail : detail ? JSON.stringify(detail) : `Request failed (${response.status}).`);
  }
  return data as T;
}

function formatPercent(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "Unavailable";
}

function formatNumber(value: unknown, digits = 3) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "Unavailable";
}

function className(code: string) {
  return classLabels[code] ? `${classLabels[code]} (${code})` : code.toUpperCase();
}

function MetricCard({ label, value, detail }: { label: string; value: string; detail?: string }) {
  return <article className="ws-metric-card"><span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}</article>;
}

function ConfusionMatrix({ report }: { report: JsonObject }) {
  const classes = Array.isArray(report.class_order) ? report.class_order as string[] : [];
  const matrix = Array.isArray(report.confusion_matrix) ? report.confusion_matrix as number[][] : [];
  if (!classes.length || !matrix.length) return <section className="ws-panel ws-confusion-panel"><div className="ws-confusion-heading"><div><h3>Confusion matrix</h3><p>The OOF report does not contain a confusion matrix for this track.</p></div></div></section>;
  const max = Math.max(1, ...matrix.flat().map((n) => Number(n) || 0));
  return (
    <section className="ws-panel ws-confusion-panel"><div className="ws-confusion-heading"><div><h3>Confusion matrix</h3><p>Correct classifications appear on the diagonal. Darker cells indicate more cases.</p></div><span>POOLED OOF COUNTS</span></div><div className="ws-table-wrap"><table className="ws-confusion-table"><caption>Actual classes are rows; predicted classes are columns.</caption><thead><tr><th>Actual / Predicted</th>{classes.map((name) => <th key={name}>{name.toUpperCase()}</th>)}</tr></thead><tbody>{matrix.map((row, r) => <tr key={classes[r]}><th>{classes[r].toUpperCase()}</th>{row.map((value, c) => <td key={`${r}-${c}`} className={r === c ? "is-diagonal" : ""} style={{ backgroundColor: `rgba(57,127,120,${.05 + .68 * ((Number(value) || 0) / max)})` }} title={`${classes[r]} predicted ${classes[c]}: ${value}`}>{Number(value).toLocaleString()}</td>)}</tr>)}</tbody></table></div></section>
  );
}

function CurvePlot({ title, curves, xKey, yKey }: { title: string; curves: unknown; xKey: string; yKey: string }) {
  const entries = curves && typeof curves === "object" ? Object.entries(curves as JsonObject) : [];
  const available = entries.flatMap(([name, raw]) => {
    if (!raw || typeof raw !== "object") return [];
    const curve = raw as JsonObject;
    const xs = curve[xKey];
    const ys = curve[yKey];
    if (!Array.isArray(xs) || !Array.isArray(ys) || xs.length < 2 || ys.length < 2) return [];
    const length = Math.min(xs.length, ys.length, 180);
    const path = Array.from({ length }, (_, i) => {
      const index = Math.floor(i * (xs.length - 1) / (length - 1));
      const x = Math.max(0, Math.min(1, Number(xs[index]) || 0)) * 220 + 8;
      const y = 128 - Math.max(0, Math.min(1, Number(ys[index]) || 0)) * 112;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return [{ name, path, auc: curve.auc }];
  });
  return <section className="ws-panel"><h3>{title}</h3>{available.length ? <><div className="ws-curve-grid">{available.map((curve) => <div className="ws-curve" key={curve.name}><div><strong>{curve.name}</strong><small>AUC {formatNumber(curve.auc)}</small></div><svg viewBox="0 0 240 145" role="img" aria-label={`${title}: ${curve.name}`}><path d="M8 128H228M8 16V128" className="ws-curve-axis" />{xKey === "fpr" && <path d="M8 128L228 16" className="ws-curve-baseline" />}<path d={curve.path} className="ws-curve-line" /></svg></div>)}</div><p className="ws-muted">Curves show pooled out-of-fold evaluation, not an individual image result.</p></> : <p className="ws-muted">No curve data is present in this evaluation artifact.</p>}</section>;
}

export function WorkspaceClient({ initialData }: { initialData: WorkspaceData }) {
  const { user, tracks, default_track_id: defaultTrack } = initialData;
  const [section, setSection] = useState<Section>("analysis");
  const [track, setTrack] = useState(defaultTrack);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [qualityCheck, setQualityCheck] = useState<ImageQualityCheck | null>(null);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [viewAsDoctor, setViewAsDoctor] = useState(false);
  const [comparisons, setComparisons] = useState<TrackComparison[] | null>(null);
  const [compareBusy, setCompareBusy] = useState(false);
  const [compareError, setCompareError] = useState("");
  const [clinicalNote, setClinicalNote] = useState("");
  const [consent, setConsent] = useState(false);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [saveBusy, setSaveBusy] = useState(false);
  const [error, setError] = useState("");
  const [fileError, setFileError] = useState("");
  const inputRef = useRef<HTMLInputElement>(null);
  const scrollToCaseOnLoad = useRef(false);
  const caseRequestId = useRef(0);
  const [resultDetails, setResultDetails] = useState<CaseDetails | null>(null);
  const [metrics, setMetrics] = useState<JsonObject | null>(null);
  const [modelCard, setModelCard] = useState<JsonObject | null>(null);
  const [cases, setCases] = useState<CaseList | null>(null);
  const [casesLoading, setCasesLoading] = useState(false);
  const [dataBusy, setDataBusy] = useState(false);
  const [dataError, setDataError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);
  const [page, setPage] = useState(1);
  const [filters, setFilters] = useState({ search: "", class_filter: "", review_status: "", owner_username: "", risk_only: false, inconclusive: "", quality_warning: false, start_date: "", end_date: "", min_confidence: "", max_confidence: "", model_version: "", risk_flag: "", priority_sort: true });
  const [appliedFilters, setAppliedFilters] = useState(filters);
  const [clinicalText, setClinicalText] = useState("");
  const [deleteConfirmed, setDeleteConfirmed] = useState(false);
  const [reviewStatus, setReviewStatus] = useState("uncertain");
  const [reviewLabel, setReviewLabel] = useState("");
  const [failureTags, setFailureTags] = useState<string[]>([]);
  const [reviewNotes, setReviewNotes] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [dragging, setDragging] = useState(false);

  const nav = user.role === "doctor"
    ? [
      { id: "analysis" as const, title: "Upload & Triage", description: "Upload a dermoscopic image to run AI-based classification and clinical triage.", icon: ImagePlus },
      { id: "cases" as const, title: "My Case History", description: "Your consent-saved clinical cases.", icon: FolderClock },
      { id: "evidence" as const, title: "Model Evidence", description: "Cross-validation sensitivity and operating limits.", icon: ChartNoAxesCombined },
      { id: "model_card" as const, title: "Model Card", description: "Model documentation and intended use.", icon: BookOpen },
    ]
    : [
      { id: "analysis" as const, title: "Inference Lab", description: "QualityGate and DecisionPolicy telemetry.", icon: ImagePlus },
      { id: "cases" as const, title: "Review Queue", description: "Cross-case audit and adjudication.", icon: FolderClock },
      { id: "evidence" as const, title: "Metrics & Audit", description: "OOF evaluation, track comparison, review analytics.", icon: ChartNoAxesCombined },
      { id: "model_card" as const, title: "Model Card", description: "Model documentation and intended use.", icon: BookOpen },
    ];
  const activeNav = nav.find((item) => item.id === section) ?? nav[0];
  const canSelectTrack = section === "analysis" || section === "evidence" || section === "model_card";

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    const frame = requestAnimationFrame(() => setPreviewUrl(url));
    return () => { cancelAnimationFrame(frame); URL.revokeObjectURL(url); };
  }, [file]);

  useEffect(() => {
    if (!file) return;
    const controller = new AbortController();
    const check = async () => {
      try {
        const result = await apiJson<Omit<ImageQualityCheck, "status">>("/api/images/quality-check", {
          method: "POST",
          headers: { "content-type": file.type },
          body: file,
          signal: controller.signal,
        });
        if (!controller.signal.aborted) setQualityCheck({ ...result, status: result.passed ? (result.warning ? "warning" : "passed") : "rejected" });
      } catch (checkError) {
        if (!controller.signal.aborted) {
          const detail = checkError instanceof Error ? checkError.message : "Image quality could not be checked.";
          const endpointMissing = /not found|404/i.test(detail);
          setQualityCheck({
            status: "error", passed: false,
            reason: endpointMissing
              ? "The quality-check route is not loaded in the running Python API. Restart the API; the image itself has not been rejected."
              : detail,
            dimensions: null, blur_score: null, blur_threshold: 0, blur_warning_threshold: 0,
            warning: false, file_size_bytes: file.size, content_type: file.type,
          });
        }
      }
    };
    void check();
    return () => controller.abort();
  }, [file]);

  useEffect(() => {
    if (section !== "cases" && section !== "evidence" && section !== "model_card") return;
    const controller = new AbortController();
    const load = async () => {
      if (section === "cases") setCasesLoading(true);
      try {
        if (section === "cases") {
          const params = new URLSearchParams({ page: String(page), page_size: "25" });
          if (appliedFilters.search) params.set("search", appliedFilters.search);
          if (appliedFilters.class_filter) params.set("class_filter", appliedFilters.class_filter);
          if (appliedFilters.review_status) params.set("review_status", appliedFilters.review_status);
          if (user.role === "ml_reviewer" && appliedFilters.owner_username) params.set("owner_username", appliedFilters.owner_username);
          if (appliedFilters.start_date) params.set("start_date", appliedFilters.start_date);
          if (appliedFilters.end_date) params.set("end_date", appliedFilters.end_date);
          if (appliedFilters.min_confidence) params.set("min_confidence", appliedFilters.min_confidence);
          if (appliedFilters.max_confidence) params.set("max_confidence", appliedFilters.max_confidence);
          if (appliedFilters.model_version) params.set("model_version", appliedFilters.model_version);
          if (appliedFilters.risk_flag) params.set("risk_flag", appliedFilters.risk_flag);
          if (appliedFilters.risk_only) params.set("risk_only", "true");
          if (appliedFilters.inconclusive) params.set("inconclusive", appliedFilters.inconclusive);
          if (user.role === "ml_reviewer" && appliedFilters.quality_warning) params.set("quality_warning", "true");
          if (user.role === "ml_reviewer" && appliedFilters.priority_sort) params.set("priority_sort", "true");
          const result = await apiJson<CaseList>(`/api/cases?${params}`, { signal: controller.signal });
          setCases(result);
          setDataError("");
        } else if (section === "evidence") {
          const result = await apiJson<JsonObject>(`/api/metrics?track_id=${encodeURIComponent(track)}`, { signal: controller.signal });
          setMetrics(result);
          setDataError("");
        } else {
          const result = await apiJson<JsonObject>(`/api/model-card?track_id=${encodeURIComponent(track)}`, { signal: controller.signal });
          setModelCard(result);
          setDataError("");
        }
      } catch (loadError) {
        if (!controller.signal.aborted) setDataError(loadError instanceof Error ? loadError.message : "Workspace data could not be loaded.");
      } finally {
        if (!controller.signal.aborted && section === "cases") setCasesLoading(false);
      }
    };
    void load();
    return () => controller.abort();
  }, [section, track, page, appliedFilters, user.role, refreshKey]);

  useEffect(() => {
    if (section !== "cases" || !resultDetails || !scrollToCaseOnLoad.current) return;
    const frame = requestAnimationFrame(() => {
      document.getElementById("case-details-panel")?.scrollIntoView({ behavior: "smooth", block: "start" });
      scrollToCaseOnLoad.current = false;
    });
    return () => cancelAnimationFrame(frame);
  }, [resultDetails, section]);

  function selectFile(event: ChangeEvent<HTMLInputElement>) {
    const selected = event.target.files?.[0];
    if (selected) acceptFile(selected);
    event.target.value = "";
  }

  function acceptFile(selected: File | null) {
    setFileError("");
    setError("");
    setAnalysis(null);
    setQualityCheck(null);
    setComparisons(null);
    setCompareError("");
    setConsent(false);
    setActionMessage("");
    setClinicalNote("");
    if (!selected) { setFile(null); return; }
    if (!new Set(["image/jpeg", "image/png"]).has(selected.type)) {
      setFile(null);
      setFileError("Only JPEG and PNG dermoscopic images are supported.");
      return;
    }
    if (selected.size > 20_000_000) {
      setFile(null);
      setFileError("The image must be no larger than 20 MB.");
      return;
    }
    setFile(selected);
  }

  async function runAnalysis() {
    if (!file || !tracks.find((item) => item.id === track)?.available) return;
    setAnalysisBusy(true);
    setError("");
    setAnalysis(null);
    setComparisons(null);
    try {
      const result = await apiJson<Analysis>("/api/predictions/analyze", {
        method: "POST",
        headers: {
          "content-type": file.type,
          "x-dermaai-track": track,
          "x-dermaai-filename": encodeURIComponent(file.name),
          "x-dermaai-clinical-note": encodeURIComponent(user.role === "doctor" ? clinicalNote : ""),
        },
        body: file,
      });
      setAnalysis(result);
      if (result.saved_case) setActionMessage("Case saved");
    } catch (runError) {
      setError(runError instanceof Error ? runError.message : "Analysis could not be completed.");
    } finally {
      setAnalysisBusy(false);
    }
  }

  async function compareTracks() {
    if (!file) return;
    setCompareBusy(true);
    setCompareError("");
    try {
      const result = await apiJson<{ comparisons: TrackComparison[] }>("/api/predictions/compare", {
        method: "POST",
        headers: { "content-type": file.type },
        body: file,
      });
      setComparisons(result.comparisons);
    } catch (compareFailure) {
      setCompareError(compareFailure instanceof Error ? compareFailure.message : "Model comparison could not be completed.");
    } finally {
      setCompareBusy(false);
    }
  }

  async function saveAnalysis() {
    if (!analysis?.analysis_id || !consent) return;
    setSaveBusy(true);
    setActionMessage("");
    setError("");
    try {
      const result = await apiJson<{ saved_case: CaseRecord }>(`/api/predictions/${encodeURIComponent(analysis.analysis_id)}/save`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ clinical_note: user.role === "doctor" ? clinicalNote : null }),
      });
      setAnalysis({ ...analysis, saved_case: result.saved_case, analysis_id: null });
      setActionMessage("Case saved");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Case could not be saved.");
    } finally {
      setSaveBusy(false);
    }
  }

  async function openCase(caseId: string) {
    const requestId = ++caseRequestId.current;
    scrollToCaseOnLoad.current = true;
    setDataBusy(true);
    setActionMessage("");
    setDataError("");
    try {
      const detail = await apiJson<CaseDetails>(`/api/cases/${encodeURIComponent(caseId)}`);
      if (requestId !== caseRequestId.current) return;
      setResultDetails(detail);
      setClinicalText("");
      setDeleteConfirmed(false);
      setReviewStatus("uncertain");
      setReviewLabel("");
      setFailureTags([]);
      setReviewNotes("");
    } catch (openError) {
      if (requestId !== caseRequestId.current) return;
      scrollToCaseOnLoad.current = false;
      setDataError(openError instanceof Error ? openError.message : "Case details could not be loaded.");
    } finally {
      if (requestId === caseRequestId.current) setDataBusy(false);
    }
  }

  async function submitClinicalNote(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!resultDetails) return;
    setDataBusy(true);
    setActionMessage("");
    try {
      await apiJson(`/api/cases/${encodeURIComponent(resultDetails.case.prediction_id)}/notes`, {
        method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ clinical_notes: clinicalText }),
      });
      setRefreshKey((value) => value + 1);
      await openCase(resultDetails.case.prediction_id);
      setActionMessage("Clinical note appended to the case audit record.");
    } catch (noteError) {
      setDataError(noteError instanceof Error ? noteError.message : "Clinical note could not be saved.");
    } finally { setDataBusy(false); }
  }

  async function deleteCase() {
    if (!resultDetails || !deleteConfirmed) return;
    setDataBusy(true);
    try {
      await apiJson(`/api/cases/${encodeURIComponent(resultDetails.case.prediction_id)}`, { method: "DELETE" });
      setResultDetails(null);
      setActionMessage("Case deleted.");
      setRefreshKey((value) => value + 1);
    } catch (deleteError) {
      setDataError(deleteError instanceof Error ? deleteError.message : "Case could not be deleted.");
    } finally { setDataBusy(false); }
  }

  async function submitReview(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!resultDetails) return;
    setDataBusy(true);
    try {
      await apiJson(`/api/cases/${encodeURIComponent(resultDetails.case.prediction_id)}/reviews`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ review_status: reviewStatus, reviewer_label: reviewLabel || null, failure_mode_tags: failureTags, failure_mode_notes: reviewNotes || null }),
      });
      setRefreshKey((value) => value + 1);
      await openCase(resultDetails.case.prediction_id);
      setActionMessage("ML audit review appended to the case.");
    } catch (reviewError) {
      setDataError(reviewError instanceof Error ? reviewError.message : "Review could not be submitted.");
    } finally { setDataBusy(false); }
  }

  function toggleReviewTag(tag: string) {
    setFailureTags((current) => current.includes(tag) ? current.filter((item) => item !== tag) : [...current, tag]);
  }

  const exportParams = new URLSearchParams();
  Object.entries(appliedFilters).forEach(([key, value]) => {
    if (typeof value === "string" && value) exportParams.set(key, value);
    if (typeof value === "boolean" && value) exportParams.set(key, "true");
  });
  const title = section === "analysis" ? nav[0].title : section === "cases" ? nav[1].title : section === "evidence" ? nav[2].title : nav[3].title;
  const activeTrack = tracks.find((item) => item.id === track);
  const imageDimensions = analysis?.dimensions ?? qualityCheck?.dimensions ?? null;
  const qualityLabel = analysis
    ? (analysis.quality.warning ? "Passed - focus advisory" : "Passed")
    : qualityCheck?.status === "checking"
      ? "Checking..."
      : qualityCheck?.passed
        ? (qualityCheck.warning ? "Passed - focus advisory" : "Passed")
        : qualityCheck?.status === "rejected"
          ? "Review advised"
          : "Checked during analysis";

  return (
    <>
    <WorkspaceHeader user={user} />
    <main className="workspace-app">
      <div className="workspace-layout">
        <nav className="workspace-sidebar" aria-label="Workspace sections">
          <div className="workspace-sidebar-label">WORKSPACE</div>
          {nav.map(({ id, title: label, icon: Icon }) => <button className={`workspace-nav-item${section === id ? " is-active" : ""}`} key={id} onClick={() => setSection(id)} type="button" aria-current={section === id ? "page" : undefined}><Icon size={19} strokeWidth={1.8} />{label}</button>)}
          {canSelectTrack && <div className="ws-track-selector"><div className="ws-track-heading"><span className="ws-track-icon"><Layers3 size={19} /></span><span><strong>{user.role === "doctor" ? "Model bundle" : "Model track"}</strong><small>Active inference configuration</small></span></div><label className="ws-track-label" htmlFor="active-track">SELECTED TRACK</label><select id="active-track" value={track} onChange={(event) => setTrack(event.target.value)}>{tracks.map((item) => <option key={item.id} value={item.id} disabled={!item.available}>{item.label}{item.available ? "" : " · unavailable"}</option>)}</select><div className={`ws-track-status${activeTrack?.available ? " is-ready" : " is-unavailable"}`}><span />{activeTrack?.available ? "Ready for analysis" : "Bundle unavailable"}</div></div>}
        </nav>

        <section className="workspace-content" aria-live="polite">
          <div className="workspace-heading-row"><div><span className="section-kicker">{section === "analysis" ? "DERMOSCOPY ANALYSIS" : `DERMOSCOPY WORKSPACE · ${user.role === "doctor" ? "DOCTOR" : "ML REVIEWER"}`}</span><h1>{title}</h1><p>{activeNav.description}</p></div>{user.role === "ml_reviewer" && section === "analysis" && <label className="ws-check-filter"><input type="checkbox" checked={viewAsDoctor} onChange={(event) => setViewAsDoctor(event.target.checked)} /> View as Doctor</label>}</div>
          {section === "analysis" && <>
            <div className="ws-upload-layout">
              <section className="ws-panel ws-image-panel"><h3><UploadCloud size={18} /> Image analysis</h3>
                {!file ? <button className={`workspace-dropzone${dragging ? " is-dragging" : ""}`} type="button" onClick={() => inputRef.current?.click()} onDragOver={(event: DragEvent<HTMLButtonElement>) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event: DragEvent<HTMLButtonElement>) => { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files?.[0] ?? null); }}><span className="workspace-upload-icon"><UploadCloud size={31} /></span><strong>Choose or drop a dermoscopic image</strong><span>JPEG or PNG &middot; up to 20 MB &middot; minimum 224 &times; 224 px</span><span className="workspace-choose-button"><FileImage size={16} /> Browse files</span></button> : <div className="ws-selected-block"><div className="ws-selected-layout"><div className="workspace-selected-image">{previewUrl && <Image src={previewUrl} alt="Selected dermoscopic image preview" width={720} height={500} unoptimized />}<button className="workspace-remove-image" type="button" aria-label="Replace image" onClick={() => inputRef.current?.click()}><X size={18} /></button></div><div className="workspace-selected-info"><FileImage size={19} /><span><strong>{file.name}</strong><small>{(file.size / (1024 * 1024)).toFixed(2)} MB &middot; {file.type || "Unknown format"}</small></span></div><button type="button" className="ws-secondary-button ws-replace-button" onClick={() => inputRef.current?.click()}>Replace image</button><div className="ws-image-facts"><div><span>Format</span><strong>{file.type === "image/png" ? "PNG" : file.type === "image/jpeg" ? "JPEG" : "Unknown"}</strong><span className={`ws-fact-status ${file.type === "image/png" || file.type === "image/jpeg" ? "passed" : "pending"}`} aria-label={file.type === "image/png" || file.type === "image/jpeg" ? "Valid format" : "Format pending"}>{file.type === "image/png" || file.type === "image/jpeg" ? <Check size={17} /> : <CircleAlert size={16} />}</span></div><div><span>Size</span><strong>{(file.size / (1024 * 1024)).toFixed(2)} MB</strong><span className={`ws-fact-status ${file.size <= 20_000_000 ? "passed" : "pending"}`} aria-label={file.size <= 20_000_000 ? "Size accepted" : "Size pending"}>{file.size <= 20_000_000 ? <Check size={17} /> : <CircleAlert size={16} />}</span></div><div><span>Resolution</span><strong>{imageDimensions ? `${imageDimensions.width} x ${imageDimensions.height}` : "Pending check"}</strong><span className={`ws-fact-status ${imageDimensions ? "passed" : "pending"}`} aria-label={imageDimensions ? "Resolution checked" : "Resolution pending"}>{imageDimensions ? <Check size={17} /> : <span>Pending</span>}</span></div><div><span>Quality gate</span><strong>{qualityLabel}</strong><span className={`ws-fact-status ${analysis?.quality.passed || qualityCheck?.passed ? "passed" : qualityCheck?.status === "rejected" ? "rejected" : "pending"}`} aria-label={analysis?.quality.passed || qualityCheck?.passed ? "Quality check passed" : qualityCheck?.status === "rejected" ? "Quality review advised" : "Quality check pending"}>{analysis?.quality.passed || qualityCheck?.passed ? <Check size={17} /> : qualityCheck?.status === "rejected" ? <CircleAlert size={16} /> : <span>Pending</span>}</span></div></div></div></div>}
                <input ref={inputRef} className="workspace-file-input" type="file" accept="image/jpeg,image/png" onChange={selectFile} />
                {fileError && <p className="workspace-file-error" role="alert">{fileError}</p>}
                {user.role === "doctor" && <label className="ws-field-label" htmlFor="clinical-note">Clinical note <span>(optional; saved only if you consent)</span></label>}
                {user.role === "doctor" && <textarea id="clinical-note" className="ws-textarea" rows={4} maxLength={4000} value={clinicalNote} onChange={(event) => setClinicalNote(event.target.value)} placeholder="Add lesion location, clinical history, relevant notes (e.g., duration, changes, prior biopsy)..." />}
                <div className="workspace-analysis-footer"><span><Activity size={17} /> Image is processed for this analysis. Saving a case is optional.</span><button type="button" disabled={!file || analysisBusy || !tracks.find((item) => item.id === track)?.available} className="button button-primary workspace-analyze-button" onClick={() => void runAnalysis()}>{analysisBusy ? "Analyzing..." : "Analyze image"} <ArrowRight size={17} /></button></div>
              </section>
              <section className="ws-panel ws-results-panel"><div className="ws-results-heading"><h3><ChartNoAxesCombined size={18} /> Analysis results</h3>{analysis && <span className="ws-analysis-complete">Analysis complete</span>}</div>{analysis ? <><AnalysisResultView analysis={analysis} user={user} previewAsDoctor={viewAsDoctor} consent={consent} setConsent={setConsent} onSave={() => void saveAnalysis()} saving={saveBusy}  />{error && <p className="workspace-file-error" role="alert">{error}</p>}</> : analysisBusy ? <div className="ws-results-empty"><Activity size={30} /><h3>Analysis in progress</h3><p>The configured model is processing this image. Results will appear here when inference completes.</p></div> : error ? <div className="ws-results-empty"><ShieldAlert size={30} /><h3>Analysis could not be completed</h3><p role="alert">{error}</p></div> : <div className="ws-results-empty"><div className="ws-results-illustration" aria-hidden="true"><div className="ws-preview-window"><div className="ws-preview-topbar"><i /><i /><i /></div><span className="ws-preview-lesion" /><span className="ws-preview-copy"><i /><i /><i /></span></div></div><h3>Your analysis will appear here</h3><p>Upload a dermoscopic image and click &quot;Analyze image&quot; to view classification results, calibrated confidence, and clinical triage information.</p><aside className="ws-research-note"><ShieldAlert size={21} /><span><strong>Research use only</strong><small>This tool supports research and clinician review. It does not provide a diagnosis or replace professional judgment.</small></span></aside></div>}</section>
            </div>
            {user.role === "ml_reviewer" && !viewAsDoctor && analysis && file && <div className="ws-panel ws-comparison"><h3>Compare all available model tracks</h3><p className="ws-muted">Each available reviewer track runs the same image through its configured Python inference pipeline. This can take several minutes.</p><button type="button" className="ws-secondary-button" disabled={compareBusy} onClick={() => void compareTracks()}>{compareBusy ? "Running model tracksâ€¦" : "Run 4-track comparison on this image"}</button>{compareError && <p className="workspace-file-error" role="alert">{compareError}</p>}{comparisons && <div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Model track</th><th>Version</th><th>Top class</th><th>Confidence</th><th>Inconclusive</th><th>Risk flags</th><th>p(mel)</th><th>p(bcc)</th><th>p(akiec)</th><th>Latency</th></tr></thead><tbody>{comparisons.map((item) => <tr key={item.track_id}><th>{item.label}</th>{item.error ? <td colSpan={9}>{item.error}</td> : <><td>{item.model_version}</td><td>{item.predicted_class?.toUpperCase()}</td><td>{formatPercent(item.confidence)}</td><td>{item.inconclusive ? "Yes" : "No"}</td><td>{item.risk_flags?.join(", ") || "â€”"}</td><td>{formatPercent(item.class_probabilities?.mel)}</td><td>{formatPercent(item.class_probabilities?.bcc)}</td><td>{formatPercent(item.class_probabilities?.akiec)}</td><td>{formatNumber(item.latency_ms, 1)} ms</td></>}</tr>)}</tbody></table>{comparisons.length === 0 && <p className="ws-muted">No trained reviewer model bundles are available.</p>}</div>}</div>}
          </>}

          {section === "cases" && <>
            <div className="workspace-section-title"><div><span className="workspace-eyebrow">{user.role === "doctor" ? "PERSONAL CASE HISTORY" : "CROSS-CASE AUDIT QUEUE"}</span><h2>{user.role === "doctor" ? "Your saved cases" : "Consent-saved cases"}</h2></div>{user.role === "ml_reviewer" && <a className="ws-secondary-button" href={`/api/cases/export.csv?${exportParams.toString()}`}><Download size={16} /> Export filtered CSV</a>}</div>
            <p className="workspace-description">{user.role === "doctor" ? "Only cases saved to your account are shown. Records follow the configured retention period." : "Review and adjudicate saved cases. Clinical notes are read-only; review entries append to the audit record."}</p>
            <div className="ws-case-summary">{cases?.summary && Object.entries(cases.summary).filter(([key, value]) => typeof value === "number" && ["total", "high_risk", "inconclusive", "unreviewed"].includes(key)).map(([key, value]) => <span key={key}><strong>{value as number}</strong>{key.replaceAll("_", " ")}</span>)}</div>
            <div className="ws-filters">
              <label><span>Search</span><span className="ws-search"><Search size={15} /><input value={filters.search} onChange={(event) => setFilters({ ...filters, search: event.target.value })} placeholder="Case ID, class, notesâ€¦" /></span></label>
              <label><span>Class</span><select value={filters.class_filter} onChange={(event) => setFilters({ ...filters, class_filter: event.target.value })}><option value="">All classes</option>{["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"].map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
              <label><span>From</span><input type="date" value={filters.start_date} onChange={(event) => setFilters({ ...filters, start_date: event.target.value })} /></label>
              <label><span>Through</span><input type="date" value={filters.end_date} onChange={(event) => setFilters({ ...filters, end_date: event.target.value })} /></label>
              <label><span>Confidence minimum</span><input type="number" min="0" max="1" step="0.01" value={filters.min_confidence} onChange={(event) => setFilters({ ...filters, min_confidence: event.target.value })} /></label>
              <label><span>Confidence maximum</span><input type="number" min="0" max="1" step="0.01" value={filters.max_confidence} onChange={(event) => setFilters({ ...filters, max_confidence: event.target.value })} /></label>
              <label><span>Model version</span><input value={filters.model_version} onChange={(event) => setFilters({ ...filters, model_version: event.target.value })} placeholder="Any model" /></label>
              <label><span>Risk flag</span><select value={filters.risk_flag} onChange={(event) => setFilters({ ...filters, risk_flag: event.target.value })}><option value="">Any risk flag</option>{["mel", "bcc", "akiec"].map((item) => <option key={item} value={item}>{item.toUpperCase()}</option>)}</select></label>
              {user.role === "ml_reviewer" && <label><span>Review status</span><select value={filters.review_status} onChange={(event) => setFilters({ ...filters, review_status: event.target.value })}><option value="">All statuses</option><option value="unreviewed">Unreviewed</option>{statuses.map((value) => <option key={value}>{value}</option>)}</select></label>}
              {user.role === "ml_reviewer" && <label><span>Owner</span><input value={filters.owner_username} onChange={(event) => setFilters({ ...filters, owner_username: event.target.value })} placeholder="Username" /></label>}
              <label><span>Result</span><select value={filters.inconclusive} onChange={(event) => setFilters({ ...filters, inconclusive: event.target.value })}><option value="">All results</option><option value="true">Inconclusive only</option><option value="false">Confident only</option></select></label>
              <label className="ws-check-filter"><input type="checkbox" checked={filters.risk_only} onChange={(event) => setFilters({ ...filters, risk_only: event.target.checked })} /> High-risk only</label>
              {user.role === "ml_reviewer" && <label className="ws-check-filter"><input type="checkbox" checked={filters.quality_warning} onChange={(event) => setFilters({ ...filters, quality_warning: event.target.checked })} /> Quality warning</label>}
              {user.role === "ml_reviewer" && <label className="ws-check-filter"><input type="checkbox" checked={filters.priority_sort} onChange={(event) => setFilters({ ...filters, priority_sort: event.target.checked })} /> Prioritize unreviewed &amp; high-risk</label>}
              <button className="ws-secondary-button" type="button" onClick={() => { setPage(1); setAppliedFilters({ ...filters }); }}>Apply filters</button>
            </div>
            {dataError && <p className="workspace-file-error" role="alert">{dataError}</p>}
            {dataBusy && <p className="ws-muted">Loading caseâ€¦</p>}
            {casesLoading ? <div className="ws-queue-loading" role="status" aria-live="polite"><span><Activity size={16} /> Loading case queue</span>{[0, 1, 2].map((row) => <i key={row} />)}</div> : <div className="ws-case-list">{cases?.cases.map((record) => <button type="button" className={`ws-case-row${resultDetails?.case.prediction_id === record.prediction_id ? " selected" : ""}`} key={record.prediction_id} onClick={() => void openCase(record.prediction_id)}><span className="ws-case-class"><strong>{className(record.predicted_class)}</strong><small>{new Date(record.created_at).toLocaleString()} Â· {record.prediction_id.slice(0, 12)}</small></span><span className="ws-case-confidence">{formatPercent(record.confidence)}{record.inconclusive && <small>Inconclusive</small>}</span><span className="ws-case-flags">{record.risk_flags.length ? record.risk_flags.map((flag) => <b key={flag}>{flag.toUpperCase()}</b>) : <small>No risk flag</small>}</span>{user.role === "ml_reviewer" && <span className="ws-status-badge">{record.review_status || "unreviewed"}</span>}<ArrowRight size={16} /></button>)}</div>}
            {cases && <div className="ws-pagination"><button className="ws-secondary-button" disabled={page <= 1} onClick={() => setPage((current) => Math.max(1, current - 1))}>Previous</button><span>Page {cases.page} of {cases.pages} Â· {cases.total} case(s)</span><button className="ws-secondary-button" disabled={page >= cases.pages} onClick={() => setPage((current) => current + 1)}>Next</button></div>}
            {cases && cases.cases.length === 0 && <div className="ws-empty"><FolderClock size={26} /><strong>No saved cases match these filters</strong><span>Cases appear here after explicit consent to save an analysis.</span></div>}
            {resultDetails && <CaseDetailView details={resultDetails} user={user} onNote={submitClinicalNote} clinicalText={clinicalText} setClinicalText={setClinicalText} onDelete={() => void deleteCase()} deleteConfirmed={deleteConfirmed} setDeleteConfirmed={setDeleteConfirmed} reviewStatus={reviewStatus} setReviewStatus={setReviewStatus} reviewLabel={reviewLabel} setReviewLabel={setReviewLabel} failureTags={failureTags} toggleReviewTag={toggleReviewTag} reviewNotes={reviewNotes} setReviewNotes={setReviewNotes} onReview={submitReview} busy={dataBusy} message={actionMessage} />}
          </>}

          {section === "evidence" && <MetricsView data={metrics} role={user.role} error={dataError} analysis={analysis} imageName={file?.name ?? null} />}
          {section === "model_card" && <ModelCardView data={modelCard} error={dataError} />}
        </section>
      </div>
    </main>
    </>
  );
}

function SaliencyPanel({ saliency, role, previewAsDoctor }: { saliency?: SaliencyPayload | null; role: Role; previewAsDoctor: boolean }) {
  const [targetSlot, setTargetSlot] = useState<"primary" | "secondary">("primary");
  if (!saliency || !saliency.available || !saliency.primary || !saliency.crop_image_url) return null;

  const isReviewer = role === "ml_reviewer" && !previewAsDoctor;
  const activeMap = targetSlot === "secondary" && saliency.secondary ? saliency.secondary : saliency.primary;
  const secondaryLabel = saliency.secondary
    ? (saliency.secondary.role_label === "competing_high_risk"
      ? `High-risk alert: ${className(saliency.secondary.target_class)} (${formatPercent(saliency.secondary.target_probability)})`
      : `Differential #2: ${className(saliency.secondary.target_class)} (${formatPercent(saliency.secondary.target_probability)})`)
    : null;

  return (
    <section className="ws-saliency" aria-label="Grad-CAM spatial attribution">
      <div className="ws-saliency-header">
        <div>
          <h4>{isReviewer ? "Grad-CAM spatial attribution & ViT/CNN branch decomposition" : "Visual focus & dermoscopic saliency (Grad-CAM)"}</h4>
          <p>
            {isReviewer
              ? (saliency.is_ensemble
                ? "DINOv2-LoRA (16×16 patch Grad-CAM + Token-CAM) · ConvNeXt-Tiny (7×7 Stage-3 Grad-CAM) · 0.50/0.50 late fusion."
                : `Class-discriminative spatial activation (${saliency.method ?? "Grad-CAM"}).`)
              : "Highlights spatial regions contributing most to the model's score on the 224×224 analysis field. Not a lesion segmentation boundary."}
          </p>
        </div>
        <span className="ws-saliency-badge">{saliency.is_ensemble ? "ViT + CNN Grad-CAM" : "Grad-CAM"}</span>
      </div>

      {saliency.secondary && secondaryLabel && (
        <div className="ws-saliency-tabs" role="tablist" aria-label="Attributed class selector">
          <button
            type="button"
            role="tab"
            aria-selected={activeMap === saliency.primary}
            className={activeMap === saliency.primary ? "is-active" : ""}
            onClick={() => setTargetSlot("primary")}
          >
            Primary: {className(saliency.primary.target_class)} ({formatPercent(saliency.primary.target_probability)})
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeMap === saliency.secondary}
            className={activeMap === saliency.secondary ? "is-active" : ""}
            onClick={() => setTargetSlot("secondary")}
          >
            {secondaryLabel}
          </button>
        </div>
      )}

      {isReviewer && (
        <div className="ws-saliency-metrics">
          <div><span>Attributed class</span><strong>{activeMap.target_class.toUpperCase()} ({formatPercent(activeMap.target_probability)})</strong></div>
          <div><span>Hotspot area (&ge;0.50)</span><strong>{formatPercent(activeMap.focus_area_ratio)}</strong></div>
          <div>
            <span>{saliency.is_ensemble ? "ViT–CNN spatial cosine" : "Native grid"}</span>
            <strong>
              {saliency.is_ensemble && activeMap.spatial_cosine_similarity !== null
                ? formatNumber(activeMap.spatial_cosine_similarity, 4)
                : (saliency.vit_grid_size ? `${saliency.vit_grid_size[0]}×${saliency.vit_grid_size[1]} patches` : saliency.cnn_grid_size ? `${saliency.cnn_grid_size[0]}×${saliency.cnn_grid_size[1]} cells` : "224×224")}
            </strong>
          </div>
          <div>
            <span>{saliency.is_ensemble ? "ViT–CNN hotspot IoU" : "Peak (x, y)"}</span>
            <strong>
              {saliency.is_ensemble && activeMap.hotspot_iou !== null
                ? formatNumber(activeMap.hotspot_iou, 4)
                : `(${activeMap.peak_xy.x.toFixed(2)}, ${activeMap.peak_xy.y.toFixed(2)})`}
            </strong>
          </div>
        </div>
      )}

      {isReviewer && saliency.is_ensemble && activeMap.vit_overlay_url && activeMap.cnn_overlay_url ? (
        <div className="ws-saliency-grid is-three">
          <figure className="ws-saliency-card">
            <Image src={activeMap.vit_overlay_url} alt={`DINOv2-LoRA 16x16 patch Grad-CAM for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption><strong>DINOv2-LoRA (ViT branch)</strong><small>16×16 patch Grad-CAM + Token-CAM</small></figcaption>
          </figure>
          <figure className="ws-saliency-card">
            <Image src={activeMap.cnn_overlay_url} alt={`ConvNeXt-Tiny 7x7 spatial Grad-CAM for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption><strong>ConvNeXt-Tiny (CNN branch)</strong><small>7×7 Stage-3 spatial Grad-CAM</small></figcaption>
          </figure>
          <figure className="ws-saliency-card">
            <Image src={activeMap.fused_overlay_url} alt={`Late-fusion consensus Grad-CAM for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption><strong>Late-Fusion Consensus (0.50 / 0.50)</strong><small>Peak ({activeMap.peak_xy.x.toFixed(2)}, {activeMap.peak_xy.y.toFixed(2)}) &middot; contour &ge; 55%</small></figcaption>
          </figure>
        </div>
      ) : (
        <div className="ws-saliency-grid is-two">
          <figure className="ws-saliency-card">
            <Image src={saliency.crop_image_url} alt="Evaluated 224x224 center-cropped dermoscopic field" width={224} height={224} unoptimized />
            <figcaption><strong>Evaluated 224 &times; 224 field</strong><small>Center-cropped dermoscopic input</small></figcaption>
          </figure>
          <figure className="ws-saliency-card">
            <Image src={activeMap.fused_overlay_url} alt={`Grad-CAM focus overlay for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption>
              <strong>{saliency.is_ensemble ? "ViT + CNN consensus focus map" : "Grad-CAM focus overlay"}</strong>
              <small>{className(activeMap.target_class)} &middot; hotspot covers {formatPercent(activeMap.focus_area_ratio)} of field</small>
            </figcaption>
          </figure>
        </div>
      )}

      <p className="ws-saliency-note">
        {isReviewer
          ? "Shortcut & artifact check: confirm high-activation regions (white contour ≥ 55%) center on pigmented lesion structures rather than vignette borders, ruler marks, or hair occlusion."
          : (saliency.is_ensemble && activeMap.spatial_cosine_similarity !== null
            ? `Architectural consensus: ${activeMap.spatial_cosine_similarity >= 0.7 ? "High spatial agreement" : "Complementary spatial focus"} (${formatPercent(activeMap.spatial_cosine_similarity)} overlap) between ViT and CNN branches.`
            : "White contour outlines the highest-contributing spatial region (≥ 55% normalized activation).")}
      </p>
    </section>
  );
}

function AnalysisResultView({ analysis, user, previewAsDoctor, consent, setConsent, onSave, saving }: { analysis: Analysis; user: WorkspaceData["user"]; previewAsDoctor: boolean; consent: boolean; setConsent: (value: boolean) => void; onSave: () => void; saving: boolean }) {
  const result = analysis.result;
  const ranked = Object.entries(result.class_probabilities).sort((a, b) => b[1] - a[1]);
  const visualRag = analysis.visual_rag;
  const neighbors = Array.isArray(visualRag?.neighbors) ? visualRag.neighbors as JsonObject[] : [];
  const triageLabel = result.is_inconclusive ? "Inconclusive" : result.risk_flags.length ? "High-risk flag" : "No flags triggered";
  return <aside className="ws-result-panel">
    <div className="ws-outcome-row">
      <article className="ws-predicted-card"><div className="ws-outcome-mark"><Activity size={22} /></div><div><span>Predicted class</span><h3>{className(result.predicted_class)}</h3><small>{formatPercent(result.confidence)} calibrated confidence</small></div></article>
      <article className={`ws-triage-card${result.is_inconclusive || result.risk_flags.length ? " needs-review" : ""}`}><div className="ws-outcome-mark"><ShieldAlert size={22} /></div><div><span>Triage</span><strong>{triageLabel}</strong><small>{result.is_inconclusive ? "Clinician review required" : result.risk_flags.length ? `${result.risk_flags.length} independent threshold(s) crossed` : "No configured escalation threshold crossed"}</small></div></article>
    </div>
    {result.is_inconclusive && <div className="ws-result-warning"><strong>Inconclusive result.</strong> Direct clinician evaluation is required.</div>}
    {result.risk_flags.length > 0 && <div className="ws-risk-alert">{result.risk_flags.map((flag) => <div key={flag}><strong>High-risk flag: {className(flag)} ({formatPercent(result.class_probabilities[flag])})</strong><span>This independent threshold is shown regardless of the top-ranked class. It is not a diagnosis.</span></div>)}</div>}
    <div className="ws-results-data-grid">
      <section className="ws-probability-panel"><h4>Class probabilities <span>(calibrated)</span></h4><div className="ws-probabilities">{ranked.map(([code, value]) => <div className="ws-probability" key={code}><span>{code.toUpperCase()}</span><div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div><strong>{formatPercent(value)}</strong></div>)}</div></section>
      <aside className="ws-result-stat-list">
        <div><span>Calibrated confidence</span><strong>{formatNumber(result.confidence, 3)}</strong></div>
        <div><span>Risk flags</span><strong>{result.risk_flags.length ? result.risk_flags.map((flag) => flag.toUpperCase()).join(", ") : "None"}</strong></div>
        <div><span>Inconclusive status</span><strong>{result.is_inconclusive ? "Inconclusive" : "Not inconclusive"}</strong></div>
      </aside>
    </div>
    {analysis.clinical_summary && <div className="ws-summary"><strong>Clinical triage summary</strong><p>{analysis.clinical_summary}</p></div>}
    {analysis.quality.warning && <p className="ws-quality-warning">Borderline focus: review the dermoscopic preview carefully. This image passed the configured blur floor.</p>}

    {user.role === "ml_reviewer" && !previewAsDoctor && analysis.decision_trace && <details className="ws-trace"><summary>DecisionPolicy rule trace</summary>{analysis.decision_trace.rules.map((rule, index) => <p key={`${rule.rule}-${index}`}><strong>{rule.rule}</strong> / {rule.target}: {rule.probability.toFixed(4)} {rule.operator} {rule.threshold.toFixed(4)} / {rule.triggered ? "Triggered" : "Not triggered"} / {rule.effect}</p>)}</details>}
    {user.role === "ml_reviewer" && !previewAsDoctor && analysis.ensemble_breakdown && <details className="ws-trace"><summary>ViT and CNN ensemble telemetry</summary><pre>{JSON.stringify(analysis.ensemble_breakdown, null, 2)}</pre></details>}
    <SaliencyPanel saliency={analysis.saliency} role={user.role} previewAsDoctor={previewAsDoctor} />
    {visualRag?.available === true ? <section className="ws-visual-rag"><div className="ws-rag-heading"><div><h4>Similar HAM10000 reference lesions</h4><p>DINOv2 nearest neighbors are research references, not diagnoses or independent evidence.</p></div></div><div className="ws-rag-summary">Top similarity {formatNumber(visualRag.top_similarity)} &middot; neighborhood agreement {String(visualRag.agreement_count)}/{neighbors.length} &middot; {visualRag.is_ood_low_density ? "low-density OOD advisory" : "reference density available"}</div>{visualRag.has_high_risk_neighbor === true && <p className="ws-result-warning">Similar reference cases include high-risk labels: {Array.isArray(visualRag.high_risk_neighbor_classes) ? visualRag.high_risk_neighbor_classes.join(", ") : "see references"}.</p>}<div className="ws-rag-grid">{neighbors.map((neighbor) => <article className="ws-rag-card" key={String(neighbor.image_id)}>{neighbor.image_available === true && <Image src={`/api/reference-atlas/${encodeURIComponent(String(neighbor.image_id))}`} alt={`HAM10000 reference lesion ${String(neighbor.image_id)}`} width={180} height={130} unoptimized />}<strong>#{String(neighbor.rank)} &middot; {className(String(neighbor.dx))}</strong><span>{String(neighbor.similarity_tier)} ({formatPercent(neighbor.cosine_similarity)})</span><small>{String(neighbor.dx_type_label)} &middot; lesion {String(neighbor.lesion_id)}</small>{user.role === "ml_reviewer" && <small>OOF: {String(neighbor.oof_predicted_class ?? "Unavailable")} &middot; confidence {formatPercent(neighbor.oof_confidence)} &middot; fold {String(neighbor.oof_fold ?? "Unavailable")}</small>}</article>)}</div>{Boolean(visualRag.counterfactual_neighbor) && <details className="ws-trace"><summary>Counterfactual nearest class: {String(visualRag.counterfactual_target_class ?? "competing class")}</summary><pre>{JSON.stringify(visualRag.counterfactual_neighbor, null, 2)}</pre></details>}</section> : <p className="ws-muted">{String(visualRag?.reason ?? "Visual reference search is unavailable.")}</p>}
    <div className="ws-result-actions">{analysis.saved_case ? <p className="ws-saved-message">Case saved</p> : analysis.analysis_id && <div className="ws-save-case"><label><input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} /> I consent to saving this case to the audit history.</label><button type="button" className="button button-primary" disabled={!consent || saving} onClick={onSave}>{saving ? "Saving..." : "Save Case"}</button><small>Image and analysis details are persisted only after you provide consent.</small></div>}</div>
  </aside>;
}

function MetricsView({ data, role, error, analysis, imageName }: { data: JsonObject | null; role: Role; error: string; analysis: Analysis | null; imageName: string | null }) {
  if (error) return <p className="workspace-file-error" role="alert">{error}</p>;
  if (!data) return <WorkspaceLoading title="Preparing model evaluation" description="Loading the pooled evaluation results for this model track." />;
  const report = data.report && typeof data.report === "object" ? data.report as JsonObject : null;
  if (!report) return <div className="ws-empty"><ChartNoAxesCombined size={26} /><strong>No pooled evaluation report is available for this track.</strong><span>Metrics are not generated from an individual image.</span></div>;
  const recalls = report.per_class_recall as Record<string, number> | undefined;
  const precision = report.per_class_precision as Record<string, number> | undefined;
  const f1 = report.per_class_f1 as Record<string, number> | undefined;
  const classOrder = Array.isArray(report.class_order) ? report.class_order as string[] : Object.keys(recalls ?? {});
  const sampleCount = typeof report.sample_count === "number" ? report.sample_count.toLocaleString() : "Unavailable";
  const high = ((report.high_risk_vs_benign_sensitivity_at_90_specificity as JsonObject | undefined)?.pooled_outer_test as JsonObject | undefined) ?? {};
  const melNevus = (report.mel_nv_confusion && typeof report.mel_nv_confusion === "object" ? report.mel_nv_confusion : {}) as JsonObject;
  const summary = (data.cv_summary && typeof data.cv_summary === "object" ? data.cv_summary : {}) as JsonObject;
  const evaluationScope = String(summary.oof_run_scope ?? "Unavailable").replaceAll("_", " ");
  const bootstrapMethod = String(report.bootstrap_method ?? "Unavailable").replaceAll("_", " ").replace(/^lesion id/i, "Lesion ID");
  const crossTracks = data.cross_track_reports && typeof data.cross_track_reports === "object" ? data.cross_track_reports as Record<string, JsonObject> : {};
  const analytics = data.review_analytics && typeof data.review_analytics === "object" ? data.review_analytics as JsonObject : null;
  const authEvents = Array.isArray(data.auth_events) ? data.auth_events as JsonObject[] : [];
  return <div className="ws-metrics-view"><div className="workspace-section-title"><div><span className="workspace-eyebrow">MODEL EVIDENCE · {String(data.track_id).toUpperCase()}</span><h2>Metrics &amp; audit</h2></div><span className="ws-data-source">{sampleCount} held-out samples</span></div><p className="workspace-description">Image-specific inference appears below when available. Cross-validation scores and the confusion matrix summarize the evaluation dataset.</p>
    <ImageEvidenceSummary analysis={analysis} imageName={imageName} />
    <div className="ws-evidence-subheading"><h3>Dataset evaluation metrics</h3><p>These pooled out-of-fold values describe held-out dataset performance, not the currently uploaded image.</p></div>
    <div className="ws-metric-grid"><MetricCard label="Macro F1" value={formatNumber(report.macro_f1)} /><MetricCard label="Weighted F1" value={formatNumber(report.weighted_f1)} /><MetricCard label="Calibrated ECE" value={formatNumber(report.ece_after_temperature_scaling)} /><MetricCard label="High-risk sensitivity" value={formatPercent(high.sensitivity)} detail="At 90% validation specificity" /></div>
    <ConfusionMatrix report={report} />
    <div className="ws-panel"><h3>Per-class performance</h3><div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th><th>Recall 95% CI</th></tr></thead><tbody>{classOrder.map((code) => { const support = report.per_class_support as Record<string, number> | undefined; const ci = report.per_class_recall_95_ci as Record<string, number[] | {lower:number;upper:number}> | undefined; const interval = ci?.[code]; const ciText = Array.isArray(interval) ? `${formatPercent(interval[0])}â€“${formatPercent(interval[1])}` : interval && "lower" in interval ? `${formatPercent(interval.lower)}â€“${formatPercent(interval.upper)}` : "Unavailable"; return <tr key={code}><th>{className(code)}</th><td>{formatPercent(precision?.[code])}</td><td>{formatPercent(recalls?.[code])}</td><td>{formatPercent(f1?.[code])}</td><td>{support?.[code] ?? "Unavailable"}</td><td>{ciText}</td></tr>; })}</tbody></table></div></div>
    <section className="ws-panel ws-provenance-panel"><div className="ws-provenance-heading"><div><h3>Evaluation provenance</h3><p>Training and evaluation details for this report.</p></div><span>{evaluationScope === "full five fold" ? "Full five-fold evaluation" : evaluationScope}</span></div><div className="ws-provenance-grid"><div><small>Evaluation scope</small><strong>{evaluationScope === "full five fold" ? "Full five-fold evaluation" : evaluationScope}</strong></div><div><small>Folds executed</small><strong>{String(summary.n_folds_executed ?? "Unavailable")}</strong></div><div><small>Bootstrap method</small><strong>{bootstrapMethod}</strong></div></div></section>
    <div className="ws-two-panels"><CurvePlot title="ROC curves (pooled OOF)" curves={report.roc_curves} xKey="fpr" yKey="tpr" /><CurvePlot title="Precision-recall curves (pooled OOF)" curves={report.pr_curves} xKey="recall" yKey="precision" /></div>
    <div className="ws-panel"><h3>Calibration</h3><div className="ws-metric-grid"><MetricCard label="ECE before temperature scaling" value={formatNumber(report.ece_before_temperature_scaling)} /><MetricCard label="ECE after temperature scaling" value={formatNumber(report.ece_after_temperature_scaling)} /></div><p className="ws-muted">Calibration values come from the evaluation report&apos;s pooled out-of-fold predictions.</p></div>
    <div className="ws-evidence-detail-grid">
      <section className="ws-panel ws-evidence-detail-card"><div className="ws-evidence-detail-heading"><div><h3>High-risk sensitivity at 90% specificity</h3><p>Held-out performance at the selected operating point.</p></div></div><div className="ws-metric-grid"><MetricCard label="Sensitivity" value={formatPercent(high.sensitivity)} /><MetricCard label="Measured specificity" value={formatPercent(high.specificity)} /><MetricCard label="High-risk support" value={typeof high.high_risk_support === "number" ? high.high_risk_support.toLocaleString() : "Unavailable"} /><MetricCard label="Benign support" value={typeof high.benign_support === "number" ? high.benign_support.toLocaleString() : "Unavailable"} /></div><p className="ws-muted">This evaluation operating point is separate from the deployed checkpoint thresholds.</p></section>
      <section className="ws-panel ws-evidence-detail-card"><div className="ws-evidence-detail-heading"><div><h3>Melanoma and nevus review</h3><p>How often these two classes were confused in held-out predictions.</p></div></div><div className="ws-metric-grid"><MetricCard label="Combined confusion rate" value={formatPercent(melNevus.rate)} /><MetricCard label="Melanoma samples" value={typeof melNevus.mel_support === "number" ? melNevus.mel_support.toLocaleString() : "Unavailable"} /><MetricCard label="Nevus samples" value={typeof melNevus.nv_support === "number" ? melNevus.nv_support.toLocaleString() : "Unavailable"} /></div><div className="ws-directional-confusion"><div><span>Melanoma predicted as nevus</span><strong>{formatPercent(melNevus.mel_to_nv_rate)} <small>{typeof melNevus.mel_to_nv_count === "number" ? `(${melNevus.mel_to_nv_count.toLocaleString()} cases)` : ""}</small></strong></div><div><span>Nevus predicted as melanoma</span><strong>{formatPercent(melNevus.nv_to_mel_rate)} <small>{typeof melNevus.nv_to_mel_count === "number" ? `(${melNevus.nv_to_mel_count.toLocaleString()} cases)` : ""}</small></strong></div></div></section>
    </div>
    {role === "ml_reviewer" && <>
      {Object.keys(crossTracks).length > 0 && <div className="ws-panel"><h3>Cross-architecture OOF comparison</h3><div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Track</th><th>Macro F1</th><th>Weighted F1</th><th>Calibrated ECE</th><th>Samples</th></tr></thead><tbody>{Object.entries(crossTracks).map(([id, item]) => <tr key={id}><th>{id}{id === data.track_id ? " Â· active" : ""}</th><td>{formatNumber(item.macro_f1)}</td><td>{formatNumber(item.weighted_f1)}</td><td>{formatNumber(item.ece_after_temperature_scaling)}</td><td>{typeof item.sample_count === "number" ? item.sample_count.toLocaleString() : "Unavailable"}</td></tr>)}</tbody></table></div></div>}
      {analytics && <div className="ws-panel"><h3>Saved-case review analytics</h3><div className="ws-metric-grid"><MetricCard label="Saved cases" value={String(analytics.total_cases ?? 0)} /><MetricCard label="Unreviewed" value={String((analytics.by_review_status as JsonObject | undefined)?.unreviewed ?? 0)} /><MetricCard label="Label agreement" value={formatPercent(analytics.label_agreement_rate)} /></div><p><strong>By status:</strong> {JSON.stringify(analytics.by_review_status ?? {})}</p><p><strong>Failure-mode tag counts:</strong> {JSON.stringify(analytics.failure_mode_tag_counts ?? {})}</p><p><strong>Saved cases by model:</strong> {JSON.stringify(analytics.by_model_version ?? {})}</p></div>}
      <div className="ws-panel"><h3>Authentication &amp; access log Â· latest {authEvents.length}</h3><div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Event</th><th>Username</th><th>Time</th><th>Details</th></tr></thead><tbody>{authEvents.map((event, index) => <tr key={String(event.event_id ?? index)}><td>{String(event.event_type ?? "")}</td><td>{String(event.username ?? "â€”")}</td><td>{String(event.event_at ?? "")}</td><td>{JSON.stringify(event.details ?? {})}</td></tr>)}</tbody></table></div></div>
    </>}
  </div>;
}

function ImageEvidenceSummary({ analysis, imageName }: { analysis: Analysis | null; imageName: string | null }) {
  if (!analysis) return <section className="ws-current-evidence is-empty"><div className="ws-current-evidence-heading"><span className="ws-evidence-icon"><FileImage size={18} /></span><div><h3>Current image evidence</h3><p>{imageName ? `Selected image: ${imageName}.` : "No image has been analyzed in this session yet."} Run analysis from Upload &amp; Triage to populate image-specific results.</p></div></div><span className="ws-evidence-pending">Waiting for analysis</span></section>;
  const probabilities = Object.entries(analysis.result.class_probabilities).sort((a, b) => b[1] - a[1]);
  return <section className="ws-current-evidence"><div className="ws-current-evidence-heading"><span className="ws-evidence-icon"><FileImage size={18} /></span><div><h3>Current image evidence</h3><p>{imageName ? `Latest completed inference for ${imageName}.` : "Latest completed inference from this session."}</p></div><span className="ws-evidence-complete">Analysis complete</span></div><div className="ws-current-evidence-summary"><div><span>Predicted class</span><strong>{className(analysis.result.predicted_class)}</strong></div><div><span>Calibrated confidence</span><strong>{formatPercent(analysis.result.confidence)}</strong></div><div><span>Quality gate</span><strong className={analysis.quality.passed ? "pass" : "review"}>{analysis.quality.passed ? "Passed" : "Review advised"}</strong></div><div><span>Risk flags</span><strong>{analysis.result.risk_flags.length ? analysis.result.risk_flags.map((flag) => flag.toUpperCase()).join(", ") : "None"}</strong></div><div><span>Inconclusive</span><strong>{analysis.result.is_inconclusive ? "Yes" : "No"}</strong></div><div><span>Inference latency</span><strong>{formatNumber(analysis.latency_ms, 1)} ms</strong></div></div><h4>Image class probabilities</h4><div className="ws-current-probabilities">{probabilities.map(([label, value]) => <div className="ws-probability" key={label}><span>{label.toUpperCase()}</span><div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div><strong>{formatPercent(value)}</strong></div>)}</div><small className="ws-evidence-note">These values describe this image only. Model confidence is not a diagnosis.</small></section>;
}

function ModelCardView({ data, error }: { data: JsonObject | null; error: string }) {
  const [tab, setTab] = useState<ModelCardTab>("overview");
  if (error) return <p className="workspace-file-error" role="alert">{error}</p>;
  if (!data) return <WorkspaceLoading title="Loading model card" description="Retrieving model documentation and bundle details for this track." />;

  const track = (data.track && typeof data.track === "object" ? data.track : {}) as JsonObject;
  const bundle = (data.bundle && typeof data.bundle === "object" ? data.bundle : {}) as JsonObject;
  const report = (data.report && typeof data.report === "object" ? data.report : {}) as JsonObject;
  const summary = (data.cv_summary && typeof data.cv_summary === "object" ? data.cv_summary : {}) as JsonObject;
  const classOrder = Array.isArray(report.class_order) ? report.class_order as string[] : [];
  const displayClassOrder = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"].filter((code) => classOrder.includes(code));
  const supports = (report.per_class_support && typeof report.per_class_support === "object" ? report.per_class_support : {}) as Record<string, number>;
  const recalls = (report.per_class_recall && typeof report.per_class_recall === "object" ? report.per_class_recall : {}) as Record<string, number>;
  const precisions = (report.per_class_precision && typeof report.per_class_precision === "object" ? report.per_class_precision : {}) as Record<string, number>;
  const confusion = Array.isArray(report.confusion_matrix) ? report.confusion_matrix as number[][] : [];
  const normalizedConfusion = Array.isArray(report.row_normalized_confusion_matrix) ? report.row_normalized_confusion_matrix as number[][] : [];
  const evaluatedCount = typeof report.sample_count === "number" ? report.sample_count : 0;
  const accuracy = confusion.length && evaluatedCount ? confusion.reduce((sum, row, index) => sum + (Number(row[index]) || 0), 0) / evaluatedCount : null;
  const macroRecall = classOrder.length ? classOrder.reduce((sum, key) => sum + (recalls[key] ?? 0), 0) / classOrder.length : null;
  const macroPrecision = classOrder.length ? classOrder.reduce((sum, key) => sum + (precisions[key] ?? 0), 0) / classOrder.length : null;
  const inputSize = Array.isArray(bundle.input_size) ? `${bundle.input_size.join(" x ")} px` : typeof bundle.input_size === "number" ? `${bundle.input_size} x ${bundle.input_size} px` : "Unavailable";
  const modelVersion = String(bundle.model_version ?? track.version_tag ?? "Unavailable");
  const backbone = String(bundle.backbone_name ?? "Unavailable");
  const temperature = typeof bundle.temperature === "number" ? bundle.temperature : null;
  const tabs: [ModelCardTab, string][] = [
    ["overview", "Overview"], ["performance", "Performance"], ["calibration", "Calibration"],
    ["policy", "Decision Policy"], ["dataset", "Dataset"], ["limitations", "Limitations"],
  ] as const;
  const activePanel = tab === "overview" ? <ModelCardOverview track={track} bundle={bundle} report={report} summary={summary} classOrder={classOrder} displayClassOrder={displayClassOrder} supports={supports} accuracy={accuracy} macroRecall={macroRecall} macroPrecision={macroPrecision} normalizedConfusion={normalizedConfusion} temperature={temperature} modelVersion={modelVersion} inputSize={inputSize} backbone={backbone} available={data.bundle_available === true} onTab={setTab} />
    : tab === "performance" ? <ModelCardPerformance report={report} classOrder={classOrder} supports={supports} recalls={recalls} precisions={precisions} accuracy={accuracy} macroRecall={macroRecall} macroPrecision={macroPrecision} />
    : tab === "calibration" ? <ModelCardCalibration report={report} temperature={temperature} />
    : tab === "policy" ? <ModelCardPolicy bundle={bundle} />
    : tab === "dataset" ? <ModelCardDataset report={report} classOrder={classOrder} supports={supports} summary={summary} />
    : <ModelCardLimitations />;

  return <div className="ws-model-card-page"><header className="ws-model-card-header"><div><span className="workspace-eyebrow">MODEL CARD</span><h2>DermaAI Classification Model</h2><p>A calibrated, seven-class dermoscopic lesion classifier for research and clinician decision support.</p></div><div className={`ws-model-version${data.bundle_available ? " ready" : " unavailable"}`}><BookOpen size={20} /><span><strong>Model version {modelVersion}</strong><small>{data.bundle_available ? "Configured bundle available" : "Configured bundle unavailable"}</small></span></div></header>
    <nav className="ws-model-card-tabs" aria-label="Model card sections" role="tablist">{tabs.map(([id, label]) => <button key={id} type="button" role="tab" aria-selected={tab === id} className={tab === id ? "active" : ""} onClick={() => setTab(id)}>{label}</button>)}</nav>
    <div role="tabpanel" className="ws-model-card-content">{activePanel}</div>
  </div>;
}

function ModelCardOverview({ track, bundle, report, summary, classOrder, displayClassOrder, supports, accuracy, macroRecall, macroPrecision, normalizedConfusion, temperature, modelVersion, inputSize, backbone, available, onTab }: { track: JsonObject; bundle: JsonObject; report: JsonObject; summary: JsonObject; classOrder: string[]; displayClassOrder: string[]; supports: Record<string, number>; accuracy: number | null; macroRecall: number | null; macroPrecision: number | null; normalizedConfusion: number[][]; temperature: number | null; modelVersion: string; inputSize: string; backbone: string; available: boolean; onTab: (tab: ModelCardTab) => void }) {
  return <>
    <div className="ws-model-overview-top">
      <section className="ws-model-card-section"><h3><Layers3 size={19} /> Model at a Glance</h3><dl className="ws-model-facts"><div><dt>Backbone</dt><dd>{backbone}</dd></div><div><dt>Task</dt><dd>Image classification with {classOrder.length || 7} classes</dd></div><div><dt>Input size</dt><dd>{inputSize}</dd></div><div><dt>Model size</dt><dd>{String(bundle.parameter_count ?? "Not reported")}</dd></div><div><dt>Calibration</dt><dd>{temperature !== null ? `Temperature scaling (T = ${temperature.toFixed(2)})` : "Calibrated probabilities; temperature unavailable"}</dd></div><div><dt>Version</dt><dd>{modelVersion}</dd></div><div><dt>Track</dt><dd>{String(track.doctor_label ?? track.display_name ?? track.track_id ?? "Configured model")}</dd></div></dl><div className={`ws-model-availability${available ? " available" : " unavailable"}`}><span />{available ? "Inference bundle ready" : "Inference bundle unavailable"}</div></section>
      <section className="ws-model-card-section"><h3><BookOpen size={19} /> Seven Lesion Classes <small>(HAM10000)</small></h3><div className="ws-model-class-grid">{displayClassOrder.map((code) => <article key={code}><span className={`ws-class-monogram ws-class-${code}`}>{code.toUpperCase()}</span><span><strong>{code.toUpperCase()}</strong><small>{classLabels[code] ?? "Lesion class"}</small><em>{typeof supports[code] === "number" ? `${supports[code].toLocaleString()} evaluated images` : "Support unavailable"}</em></span></article>)}</div></section>
    </div>
    <div className="ws-model-overview-middle">
      <section className="ws-model-card-section"><h3><ChartNoAxesCombined size={19} /> Overall Performance <small>(held-out test set)</small></h3><div className="ws-model-performance-strip"><MetricCard label="Accuracy" value={accuracy === null ? "Unavailable" : formatNumber(accuracy)} /><MetricCard label="Macro F1" value={formatNumber(report.macro_f1)} /><MetricCard label="Macro recall" value={macroRecall === null ? "Unavailable" : formatNumber(macroRecall)} /><MetricCard label="Macro precision" value={macroPrecision === null ? "Unavailable" : formatNumber(macroPrecision)} /></div><p className="ws-model-caption">Pooled out-of-fold evaluation across {typeof report.sample_count === "number" ? report.sample_count.toLocaleString() : "the available"} images.</p></section>
      <section className="ws-model-card-section"><h3><ChartNoAxesCombined size={19} /> Confusion Matrix <small>(normalized)</small></h3><ModelCardConfusionMatrix classes={classOrder} matrix={normalizedConfusion} /></section>
      <section className="ws-model-card-section"><h3><Activity size={19} /> Calibration <small>(reliability summary)</small></h3><div className="ws-model-calibration-metrics"><MetricCard label="ECE before scaling" value={formatNumber(report.ece_before_temperature_scaling)} /><MetricCard label="ECE after scaling" value={formatNumber(report.ece_after_temperature_scaling)} /><MetricCard label="Temperature" value={temperature === null ? "Unavailable" : temperature.toFixed(2)} /></div><p className="ws-model-caption">Reliability curve bins are not included in this evaluation artifact.</p></section>
    </div>
    <div className="ws-model-overview-bottom">
      <section className="ws-model-card-section"><h3><ShieldAlert size={19} /> Decision Policy</h3><p>Uses calibrated confidence and independent class risk thresholds to identify high-risk and inconclusive cases.</p><dl className="ws-model-facts compact"><div><dt>Confidence threshold</dt><dd>{formatPercent(bundle.global_confidence_threshold)}</dd></div><div><dt>High-risk classes</dt><dd>Melanoma, basal cell carcinoma, actinic keratosis</dd></div></dl><button type="button" className="ws-secondary-button" onClick={() => onTab("policy")}>View policy details <ArrowRight size={15} /></button></section>
      <section className="ws-model-card-section"><h3><FileImage size={19} /> Dataset</h3><ul className="ws-model-list"><li>Source: HAM10000</li><li>Total evaluated images: {typeof report.sample_count === "number" ? report.sample_count.toLocaleString() : "Unavailable"}</li><li>Lesion classes: {classOrder.length || "Unavailable"}</li><li>Evaluation folds: {String(summary.n_folds_executed ?? "Unavailable")}</li></ul><button type="button" className="ws-secondary-button" onClick={() => onTab("dataset")}>View dataset details <ArrowRight size={15} /></button></section>
      <section className="ws-model-card-section"><h3><ShieldAlert size={19} /> Intended Use and Limitations</h3><ul className="ws-model-list"><li>Research and clinician decision support only.</li><li>Not a diagnostic device and does not replace professional judgment.</li><li>Population and device performance may vary.</li><li>Seven-class output does not identify every possible lesion.</li></ul><button type="button" className="ws-secondary-button" onClick={() => onTab("limitations")}>View full limitations <ArrowRight size={15} /></button></section>
    </div>
  </>;
}

function ModelCardConfusionMatrix({ classes, matrix }: { classes: string[]; matrix: number[][] }) {
  if (!classes.length || !matrix.length) return <p className="ws-muted">Normalized confusion data is unavailable for this model track.</p>;
  return <div className="ws-model-confusion-wrap"><table className="ws-model-confusion"><thead><tr><th>Actual / predicted</th>{classes.map((code) => <th key={code}>{code.toUpperCase()}</th>)}</tr></thead><tbody>{matrix.map((row, r) => <tr key={classes[r]}><th>{classes[r].toUpperCase()}</th>{row.map((value, c) => <td key={`${r}-${c}`} className={r === c ? "diagonal" : ""} style={{ backgroundColor: `rgba(39, 151, 128, ${Math.max(.04, Math.min(.78, Number(value) || 0))})` }} title={`${classes[r]} predicted ${classes[c]}: ${formatPercent(value)}`}>{formatPercent(value)}</td>)}</tr>)}</tbody></table></div>;
}

function ModelCardPerformance({ report, classOrder, supports, recalls, precisions, accuracy, macroRecall, macroPrecision }: { report: JsonObject; classOrder: string[]; supports: Record<string, number>; recalls: Record<string, number>; precisions: Record<string, number>; accuracy: number | null; macroRecall: number | null; macroPrecision: number | null }) {
  const f1 = (report.per_class_f1 && typeof report.per_class_f1 === "object" ? report.per_class_f1 : {}) as Record<string, number>;
  return <><div className="ws-model-performance-strip"><MetricCard label="Accuracy" value={accuracy === null ? "Unavailable" : formatNumber(accuracy)} /><MetricCard label="Macro F1" value={formatNumber(report.macro_f1)} /><MetricCard label="Weighted F1" value={formatNumber(report.weighted_f1)} /><MetricCard label="Macro recall" value={macroRecall === null ? "Unavailable" : formatNumber(macroRecall)} /><MetricCard label="Macro precision" value={macroPrecision === null ? "Unavailable" : formatNumber(macroPrecision)} /></div><section className="ws-model-card-section"><h3>Per-class performance</h3><div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead><tbody>{classOrder.map((code) => <tr key={code}><th>{className(code)}</th><td>{formatPercent(precisions[code])}</td><td>{formatPercent(recalls[code])}</td><td>{formatPercent(f1[code])}</td><td>{supports[code]?.toLocaleString() ?? "Unavailable"}</td></tr>)}</tbody></table></div></section><div className="ws-two-panels"><CurvePlot title="ROC curves (pooled OOF)" curves={report.roc_curves} xKey="fpr" yKey="tpr" /><CurvePlot title="Precision-recall curves (pooled OOF)" curves={report.pr_curves} xKey="recall" yKey="precision" /></div></>;
}

function ModelCardCalibration({ report, temperature }: { report: JsonObject; temperature: number | null }) {
  return <section className="ws-model-card-section"><h3>Calibration and reliability</h3><p>Post-hoc temperature scaling is applied to improve confidence calibration. Values below come from the selected model&apos;s pooled out-of-fold evaluation.</p><div className="ws-model-calibration-metrics"><MetricCard label="ECE before scaling" value={formatNumber(report.ece_before_temperature_scaling)} /><MetricCard label="ECE after scaling" value={formatNumber(report.ece_after_temperature_scaling)} /><MetricCard label="Bundle temperature" value={temperature === null ? "Unavailable" : temperature.toFixed(3)} /></div><div className="ws-model-calibration-note"><strong>Reliability plot unavailable</strong><span>This evaluation artifact contains aggregate calibration error but does not include reliability-bin observations.</span></div></section>;
}

function ModelCardPolicy({ bundle }: { bundle: JsonObject }) {
  const thresholds = bundle.high_risk_thresholds && typeof bundle.high_risk_thresholds === "object" ? bundle.high_risk_thresholds as Record<string, number> : {};
  return <section className="ws-model-card-section"><h3>Decision policy</h3><p>Calibrated probabilities are combined with a global confidence threshold and independent high-risk class thresholds.</p><div className="ws-model-policy-grid"><MetricCard label="Global confidence threshold" value={formatPercent(bundle.global_confidence_threshold)} /><MetricCard label="Temperature scaling" value={typeof bundle.temperature === "number" ? bundle.temperature.toFixed(3) : "Unavailable"} /></div><h4>High-risk class thresholds</h4>{Object.entries(thresholds).length ? <div className="ws-model-threshold-list">{Object.entries(thresholds).map(([code, value]) => <div key={code}><span>{className(code)}</span><strong>{formatPercent(value)}</strong></div>)}</div> : <p className="ws-muted">Threshold details are unavailable for this bundle.</p>}<p className="ws-model-caption">Low confidence may produce an inconclusive status. This policy is research triage support and is not a diagnosis.</p></section>;
}

function ModelCardDataset({ report, classOrder, supports, summary }: { report: JsonObject; classOrder: string[]; supports: Record<string, number>; summary: JsonObject }) {
  const count = typeof report.sample_count === "number" ? report.sample_count : 0;
  return <section className="ws-model-card-section"><h3>HAM10000 dataset profile</h3><div className="ws-model-dataset-summary"><MetricCard label="Evaluated images" value={count ? count.toLocaleString() : "Unavailable"} /><MetricCard label="Lesion classes" value={String(classOrder.length || "Unavailable")} /><MetricCard label="Evaluation folds" value={String(summary.n_folds_executed ?? "Unavailable")} /></div><div className="ws-model-class-distribution">{classOrder.map((code) => { const support = supports[code] ?? 0; const share = count ? support / count : 0; return <div key={code}><span>{code.toUpperCase()}</span><div><i style={{ width: `${share * 100}%` }} /></div><strong>{support.toLocaleString()}</strong><small>{formatPercent(share)}</small></div>; })}</div><p className="ws-model-caption">The dataset is class-imbalanced. Results should be interpreted in the context of its population and collection setting.</p></section>;
}

function ModelCardLimitations() {
  return <section className="ws-model-card-section"><h3>Intended use and limitations</h3><p>This model is a research prototype for dermoscopic image triage and clinician review.</p><ul className="ws-model-limitations"><li>It is not a certified diagnostic device and must not be used to diagnose, rule out, or delay treatment.</li><li>Every case requires review by a qualified clinician.</li><li>The model returns one of seven HAM10000 classes and may not recognize lesions outside those classes.</li><li>HAM10000 class balance and collection sites may not represent other populations or devices.</li><li>Performance on darker skin tones and unrepresented demographic groups has not been established.</li></ul></section>;
}

function WorkspaceLoading({ title, description }: { title: string; description: string }) {
  return <div className="ws-loading-panel" role="status" aria-live="polite"><div className="ws-loading-heading"><span className="ws-loading-icon"><Activity size={20} /></span><span><strong>{title}</strong><small>{description}</small></span></div><div className="ws-loading-skeletons" aria-hidden="true"><i /><i /><i /><i /></div><div className="ws-loading-lines" aria-hidden="true"><i /><i /><i /></div></div>;
}
function CaseDetailView({ details, user, onNote, clinicalText, setClinicalText, onDelete, deleteConfirmed, setDeleteConfirmed, reviewStatus, setReviewStatus, reviewLabel, setReviewLabel, failureTags, toggleReviewTag, reviewNotes, setReviewNotes, onReview, busy, message }: {
  details: CaseDetails; user: WorkspaceData["user"]; onNote: (event: FormEvent<HTMLFormElement>) => void;
  clinicalText: string; setClinicalText: (value: string) => void; onDelete: () => void;
  deleteConfirmed: boolean; setDeleteConfirmed: (value: boolean) => void;
  reviewStatus: string; setReviewStatus: (value: string) => void; reviewLabel: string; setReviewLabel: (value: string) => void;
  failureTags: string[]; toggleReviewTag: (tag: string) => void; reviewNotes: string; setReviewNotes: (value: string) => void;
  onReview: (event: FormEvent<HTMLFormElement>) => void; busy: boolean; message: string;
}) {
  const record = details.case;
  const [caseSaliencyState, setCaseSaliencyState] = useState<{ caseId: string; payload: SaliencyPayload } | null>(null);
  useEffect(() => {
    if (!details.image_url) return;
    const controller = new AbortController();
    const targetCaseId = record.prediction_id;
    apiJson<SaliencyPayload>(`/api/cases/${encodeURIComponent(targetCaseId)}/saliency`, { signal: controller.signal })
      .then((payload) => { if (!controller.signal.aborted) setCaseSaliencyState({ caseId: targetCaseId, payload }); })
      .catch(() => {});
    return () => controller.abort();
  }, [record.prediction_id, details.image_url]);
  const caseSaliency = caseSaliencyState?.caseId === record.prediction_id ? caseSaliencyState.payload : null;
  const notes = details.reviews.filter((review) => review.review_kind === "clinical_note");
  const reviewEntries = details.reviews.filter((review) => review.review_kind === "ml_review");
  const probabilityEntries = Object.entries(record.probabilities).sort((a, b) => b[1] - a[1]);
  return <section id="case-details-panel" className="ws-case-detail">
    <header className="ws-case-detail-header"><div className="ws-case-detail-heading"><span className="workspace-eyebrow">CASE DETAILS</span><h3>{className(record.predicted_class)}</h3><span className="ws-case-id">Case ID: {record.prediction_id}</span><small>Analyzed {new Date(record.created_at).toLocaleString()} {record.retention_expires_at ? ` · retained until ${new Date(record.retention_expires_at).toLocaleDateString()}` : ""}</small></div><div className="ws-case-detail-actions">{user.role === "doctor" && <><label className="ws-consent"><input type="checkbox" checked={deleteConfirmed} onChange={(event) => setDeleteConfirmed(event.target.checked)} /> Confirm deletion</label><button className="ws-danger-button" type="button" disabled={!deleteConfirmed || busy} onClick={onDelete}><Trash2 size={16} /> Delete case</button></>}</div></header>
    <div className="ws-case-overview-grid">
      <section className="ws-case-card ws-case-photo-card"><h4><FileImage size={17} /> Saved image</h4>{details.image_url ? <Image className="ws-case-image" src={details.image_url} alt="Saved dermoscopic case image" width={720} height={460} unoptimized /> : <p className="ws-muted">The image was not retained with this case.</p>}</section>
      <section className="ws-case-card ws-case-telemetry"><h4><Activity size={17} /> Prediction &amp; telemetry</h4><dl><div><dt>Model</dt><dd>{record.model_version}</dd></div><div><dt>Configuration</dt><dd>{record.config_hash ?? "Unavailable"}</dd></div><div><dt>Quality gate</dt><dd><span className={record.quality_gate_passed ? "ws-case-good" : "ws-case-bad"}>{record.quality_gate_passed ? "Passed" : "Rejected"}</span>{record.blur_score !== null && ` (blur ${record.blur_score.toFixed(2)})`}</dd></div><div><dt>Latency</dt><dd>{record.latency_ms !== null ? `${record.latency_ms.toFixed(1)} ms` : "Unavailable"}</dd></div><div><dt>Risk flags</dt><dd>{record.risk_flags.length ? record.risk_flags.map((flag) => flag.toUpperCase()).join(", ") : "None"}</dd></div></dl></section>
      <section className="ws-case-card ws-case-probabilities"><h4><ChartNoAxesCombined size={17} /> Class probabilities <small>(calibrated)</small></h4>{probabilityEntries.map(([label, value]) => <div className="ws-probability" key={label}><span>{label.toUpperCase()}</span><div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div><strong>{formatPercent(value)}</strong></div>)}</section>
      <aside className="ws-case-status-cards"><div><span>Calibrated confidence</span><strong>{formatPercent(record.confidence)}</strong></div><div className={record.risk_flags.length ? "risk" : "safe"}><span>Risk flag</span><strong>{record.risk_flags.length ? record.risk_flags.map((flag) => flag.toUpperCase()).join(", ") : "None"}</strong></div><div className={record.inconclusive ? "risk" : "safe"}><span>Inconclusive status</span><strong>{record.inconclusive ? "Inconclusive" : "Not inconclusive"}</strong></div></aside>
    </div>
    <SaliencyPanel saliency={caseSaliency} role={user.role} previewAsDoctor={false} />
    <div className="ws-case-lower-grid">
      <section className="ws-case-card"><h4><FileImage size={17} /> Clinical Notes</h4>{notes.map((review, index) => <p className="ws-note-entry" key={String(review.review_id ?? index)}>{String(review.clinical_notes)}<small>{String(review.author_username ?? (user.role === "doctor" ? user.username : "doctor"))} · {String(review.created_at ?? "")}</small></p>)}{notes.length === 0 && <p className="ws-muted">No clinical notes attached.</p>}{user.role === "doctor" ? <form className="ws-action-form" onSubmit={onNote}><label htmlFor="append-clinical-note">Append a clinical note</label><textarea id="append-clinical-note" rows={3} maxLength={4000} value={clinicalText} onChange={(event) => setClinicalText(event.target.value)} required /><button className="ws-secondary-button" disabled={busy || !clinicalText.trim()}>Append note</button></form> : <><h4>ML adjudication history</h4>{reviewEntries.map((review, index) => <p className="ws-note-entry" key={String(review.review_id ?? index)}><strong>{String(review.review_status)} · {String(review.reviewer_label ?? "unassigned")}</strong><br />{String(review.failure_mode_notes ?? "")}<small>{String(review.author_username ?? "reviewer")} · tags: {Array.isArray(review.failure_mode_tags) ? review.failure_mode_tags.join(", ") : "none"}</small></p>)}</>}</section>
      <section className="ws-case-card"><h4><Activity size={17} /> Audit Trail</h4>{details.audit_events.length ? <ol className="ws-case-audit-list">{details.audit_events.map((event, index) => <li className="ws-audit-event" key={String(event.event_id ?? index)}><div><strong>{String(event.event_type)}</strong><span>by {String(event.actor_username ?? event.actor_role ?? "system")} · {String(event.event_at)}</span></div><small>{JSON.stringify(event.details ?? {})}</small></li>)}</ol> : <p className="ws-muted">No audit events recorded.</p>}</section>
    </div>
    {user.role === "ml_reviewer" && <form className="ws-panel ws-action-form ws-review-form" onSubmit={onReview}>
      <header className="ws-review-form-header"><div><h3>Submit ML audit review</h3><p>Add an adjudication to this case. Your submission is appended to its audit trail.</p></div><span>REVIEWER AUDIT</span></header>
      <div className="ws-review-fields">
        <label className="ws-review-field" htmlFor="review-status"><span>Review verdict</span><select id="review-status" value={reviewStatus} onChange={(event) => setReviewStatus(event.target.value)}>{statuses.map((status) => <option key={status} value={status}>{status.charAt(0).toUpperCase() + status.slice(1)}</option>)}</select><small>Choose how the current prediction should be recorded.</small></label>
        <label className="ws-review-field" htmlFor="review-label"><span>Reference label</span><select id="review-label" value={reviewLabel} onChange={(event) => setReviewLabel(event.target.value)}><option value="">Unassigned</option>{["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "indeterminate"].map((label) => <option key={label} value={label}>{label === "indeterminate" ? "Indeterminate" : `${classLabels[label]} (${label.toUpperCase()})`}</option>)}</select><small>Optional ground-truth or adjudicated class.</small></label>
      </div>
      <fieldset className="ws-tag-list"><legend>Failure mode and artifact tags <small>Select all that apply</small></legend><div className="ws-tag-options">{reviewTags.map((tag) => <label key={tag}><input type="checkbox" checked={failureTags.includes(tag)} onChange={() => toggleReviewTag(tag)} /><span>{tag.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase())}</span></label>)}</div></fieldset>
      <label className="ws-review-field ws-review-notes" htmlFor="review-notes"><span>Failure mode and calibration notes <small>Optional</small></span><textarea id="review-notes" rows={4} maxLength={4000} value={reviewNotes} onChange={(event) => setReviewNotes(event.target.value)} placeholder="Describe the observed failure mode, image artifact, or calibration concern..." /><small className="ws-review-character-count">{reviewNotes.length} / 4000 characters</small></label>
      <div className="ws-review-submit-row"><span>Review details are recorded in the case audit trail.</span><button className="button button-primary" disabled={busy}>{busy ? "Submitting review..." : "Submit review"} <ArrowRight size={16} /></button></div>
    </form>}
    {message && <p className="ws-saved-message" role="status">{message}</p>}
  </section>;
}


