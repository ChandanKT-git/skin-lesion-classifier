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
  Stethoscope,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { CustomSelect } from "@/components/custom-select";
import { CopilotMeta, CopilotPanel } from "@/components/copilot-panel";
import { WorkspaceHeader } from "@/components/workspace-header";
import { BoardPanel } from "@/components/board-panel";
import { DermoscopyViewer } from "@/components/dermoscopy-viewer";
import type { AiRunState } from "@/hooks/use-ai-run";
import { WorkspaceApiError as ApiRequestError, workspaceJson as apiJson } from "@/lib/workspace-api";

type Role = "doctor" | "ml_reviewer";
type Section = "analysis" | "cases" | "evidence" | "model_card";
type ModelCardTab = "overview" | "performance" | "calibration" | "policy" | "dataset" | "limitations";
type WorkspaceData = {
  user: { user_id: string; username: string; role: Role; display_name: string | null; is_demo: boolean };
  tracks: { id: string; label: string; architecture: string; available: boolean }[];
  default_track_id: string;
  copilot?: CopilotMeta;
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
  fused_heatmap_url?: string | null;
  vit_heatmap_url?: string | null;
  cnn_heatmap_url?: string | null;
};
type SaliencyPayload = {
  available: boolean;
  reason?: string;
  method?: string;
  is_ensemble?: boolean;
  vit_grid_size?: number[] | null;
  cnn_grid_size?: number[] | null;
  frame?: { id?: string | null; width: number; height: number };
  crop_image_url?: string;
  primary?: SaliencyClassMap;
  secondary?: SaliencyClassMap | null;
};
type DisagreementPayload = {
  eligible: boolean;
  reasons: string[];
  js_divergence_bits: number | null;
  top1_agreement: boolean | null;
  branch_classes: Record<string, string>;
  experimental?: boolean;
};
type AiAssistancePayload = {
  configured: boolean;
  consent: boolean;
  reason: string | null;
  run: AiRunState | null;
  disagreement?: DisagreementPayload;
};
type Analysis = {
  analysis_id: string | null;
  evidence_id?: string | null;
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
  disagreement?: DisagreementPayload;
  ai_assistance?: AiAssistancePayload;
  saved_case: CaseRecord | null;
  copilot_meta?: CopilotMeta | null;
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
const clinicalBarLabels: Record<string, string> = {
  akiec: "Actinic keratosis / IEC",
  bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic nevus",
  vasc: "Vascular lesion",
};
const reviewTags = ["mel_nv_confusion", "borderline_focus", "hair_occlusion", "ruler_or_ink_artifact", "vignette_border", "low_contrast_lesion", "rare_class_underconfidence", "out_of_distribution"];

type AnalysisErrorState = {
  message: string;
  kind: "ood" | "quality" | "generic";
  topSimilarity?: number;
  threshold?: number;
  blurScore?: number;
};

function formatPercent(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "Unavailable";
}

function formatNumber(value: unknown, digits = 3) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "Unavailable";
}

function className(code: string) {
  return classLabels[code] ? `${classLabels[code]} (${code})` : code.toUpperCase();
}

function clinicalName(code: string) {
  return classLabels[code] ?? code.toUpperCase();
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
  const [aiConsent, setAiConsent] = useState(false);
  const [analysisBusy, setAnalysisBusy] = useState(false);
  const [saveBusy, setSaveBusy] = useState(false);
  const [error, setError] = useState("");
  const [analysisError, setAnalysisError] = useState<AnalysisErrorState | null>(null);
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
    setAnalysisError(null);
    setAnalysis(null);
    setQualityCheck(null);
    setComparisons(null);
    setCompareError("");
    setConsent(false);
    setAiConsent(false);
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
    setAnalysisError(null);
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
          "x-dermaai-ai-consent": aiConsent ? "true" : "false",
        },
        body: file,
      });
      setAnalysis(result);
      if (result.saved_case) setActionMessage("Case saved");
    } catch (runError) {
      const msg = runError instanceof Error ? runError.message : "Analysis could not be completed.";
      setError(msg);
      if (runError instanceof ApiRequestError && runError.detail) {
        const obj = runError.detail;
        if (obj.ood_rejected === true) {
          setAnalysisError({
            message: msg,
            kind: "ood",
            topSimilarity: typeof obj.top_similarity === "number" ? obj.top_similarity : undefined,
            threshold: typeof obj.threshold === "number" ? obj.threshold : undefined,
          });
        } else if (typeof obj.blur_score === "number" || /quality|blur|resolution/i.test(msg)) {
          setAnalysisError({
            message: msg,
            kind: "quality",
            blurScore: typeof obj.blur_score === "number" ? obj.blur_score : undefined,
          });
        } else {
          setAnalysisError({ message: msg, kind: "generic" });
        }
      } else {
        setAnalysisError({
          message: msg,
          kind: /quality|blur|resolution|format/i.test(msg) ? "quality" : "generic",
        });
      }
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
      if (user.role === "doctor" && clinicalNote.trim()) {
        setClinicalNote("");
      }
      setActionMessage("Case saved");
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Case could not be saved.");
    } finally {
      setSaveBusy(false);
    }
  }

  async function saveNoteOnAnalysisTab() {
    if (!analysis?.saved_case || !clinicalNote.trim()) return;
    setSaveBusy(true);
    setActionMessage("");
    setError("");
    try {
      await apiJson(`/api/cases/${encodeURIComponent(analysis.saved_case.prediction_id)}/notes`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ clinical_notes: clinicalNote }),
      });
      setClinicalNote("");
      setActionMessage("Clinical note saved to case.");
      setRefreshKey((value) => value + 1);
    } catch (noteError) {
      setError(noteError instanceof Error ? noteError.message : "Clinical note could not be saved.");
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
  const isDoctorAnalysisView = user.role === "doctor" || viewAsDoctor;
  const qualityLabel = analysis
    ? (analysis.quality.warning
      ? (isDoctorAnalysisView ? "Suitable · check focus" : "Passed - focus advisory")
      : (isDoctorAnalysisView ? "Suitable" : "Passed"))
    : qualityCheck?.status === "checking"
      ? "Checking..."
      : qualityCheck?.passed
        ? (qualityCheck.warning
          ? (isDoctorAnalysisView ? "Suitable · check focus" : "Passed - focus advisory")
          : (isDoctorAnalysisView ? "Suitable" : "Passed"))
        : qualityCheck?.status === "rejected"
          ? (isDoctorAnalysisView ? "Retake advised" : "Review advised")
          : "Checked during analysis";

  return (
    <>
    <WorkspaceHeader user={user} />
    <main className="workspace-app">
      <div className="workspace-layout">
        <nav className="workspace-sidebar" aria-label="Workspace sections">
          <div className="workspace-sidebar-label">WORKSPACE</div>
          {nav.map(({ id, title: label, icon: Icon }) => <button className={`workspace-nav-item${section === id ? " is-active" : ""}`} key={id} onClick={() => setSection(id)} type="button" aria-current={section === id ? "page" : undefined}><Icon size={19} strokeWidth={1.8} />{label}</button>)}
          {canSelectTrack && (
            <div className="ws-track-selector">
              <div className="ws-track-heading">
                <span className="ws-track-icon"><Layers3 size={18} /></span>
                <span>
                  <strong>{user.role === "doctor" ? "Screening mode" : "Model track"}</strong>
                  <small>{user.role === "doctor" ? "Clinical decision support" : "Active inference configuration"}</small>
                </span>
              </div>
              <label className="ws-track-label" htmlFor="active-track">{user.role === "doctor" ? "ACTIVE MODE" : "SELECTED TRACK"}</label>
              <CustomSelect
                id="active-track"
                value={track}
                onChange={setTrack}
                compact
                direction="up"
                options={tracks.map((item) => ({
                  value: item.id,
                  label: item.label,
                  detail: viewAsDoctor && user.role !== "doctor" ? undefined : item.architecture,
                  badge: item.available ? "Ready" : "Missing",
                  disabled: !item.available,
                  tone: item.available ? "success" : "danger",
                }))}
              />
              <div className={`ws-track-status${activeTrack?.available ? " is-ready" : " is-unavailable"}`}>
                <span />
                {activeTrack?.available ? "Ready for analysis" : "Model unavailable"}
              </div>
            </div>
          )}
        </nav>

        <section className="workspace-content" aria-live="polite">
          <div className="workspace-heading-row">
            <div>
              <span className="section-kicker">{section === "analysis" ? "DERMOSCOPY ANALYSIS" : `DERMOSCOPY WORKSPACE · ${user.role === "doctor" ? "DOCTOR" : "ML REVIEWER"}`}</span>
              <h1>{title}</h1>
              <p>{activeNav.description}</p>
            </div>
            {user.role === "ml_reviewer" && section === "analysis" && (
              <div className="ws-persona-switcher" role="group" aria-label="Workspace persona preview mode">
                <span className="ws-persona-switcher-label">VIEW MODE</span>
                <div className="ws-persona-switcher-pills">
                  <button
                    type="button"
                    className={!viewAsDoctor ? "is-active" : ""}
                    aria-pressed={!viewAsDoctor}
                    onClick={() => setViewAsDoctor(false)}
                  >
                    <ChartNoAxesCombined size={15} />
                    ML Reviewer Lab
                  </button>
                  <button
                    type="button"
                    className={viewAsDoctor ? "is-active is-doctor" : ""}
                    aria-pressed={viewAsDoctor}
                    onClick={() => setViewAsDoctor(true)}
                  >
                    <Stethoscope size={15} />
                    View as Doctor
                    <small>Preview</small>
                  </button>
                </div>
              </div>
            )}
          </div>
          {section === "analysis" && <>
            <div className="ws-upload-layout">
              <section className="ws-panel ws-image-panel"><h3><UploadCloud size={18} /> Image analysis</h3>
                {!file ? <button className={`workspace-dropzone${dragging ? " is-dragging" : ""}`} type="button" onClick={() => inputRef.current?.click()} onDragOver={(event: DragEvent<HTMLButtonElement>) => { event.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)} onDrop={(event: DragEvent<HTMLButtonElement>) => { event.preventDefault(); setDragging(false); acceptFile(event.dataTransfer.files?.[0] ?? null); }}><span className="workspace-upload-icon"><UploadCloud size={31} /></span><strong>Choose or drop a dermoscopic image</strong><span>JPEG or PNG &middot; up to 20 MB &middot; minimum 224 &times; 224 px</span><span className="workspace-choose-button"><FileImage size={16} /> Browse files</span></button> : <div className="ws-selected-block"><div className="ws-selected-layout"><div className="workspace-selected-image">{previewUrl && <Image src={previewUrl} alt="Selected dermoscopic image preview" width={720} height={500} unoptimized />}<button className="workspace-remove-image" type="button" aria-label="Replace image" onClick={() => inputRef.current?.click()}><X size={18} /></button></div><div className="workspace-selected-info"><FileImage size={19} /><span><strong>{file.name}</strong><small>{(file.size / (1024 * 1024)).toFixed(2)} MB &middot; {file.type || "Unknown format"}</small></span></div><button type="button" className="ws-secondary-button ws-replace-button" onClick={() => inputRef.current?.click()}>Replace image</button><div className="ws-image-facts"><div><span>Format</span><strong>{file.type === "image/png" ? "PNG" : file.type === "image/jpeg" ? "JPEG" : "Unknown"}</strong><span className={`ws-fact-status ${file.type === "image/png" || file.type === "image/jpeg" ? "passed" : "pending"}`} aria-label={file.type === "image/png" || file.type === "image/jpeg" ? "Valid format" : "Format pending"}>{file.type === "image/png" || file.type === "image/jpeg" ? <Check size={17} /> : <CircleAlert size={16} />}</span></div><div><span>Size</span><strong>{(file.size / (1024 * 1024)).toFixed(2)} MB</strong><span className={`ws-fact-status ${file.size <= 20_000_000 ? "passed" : "pending"}`} aria-label={file.size <= 20_000_000 ? "Size accepted" : "Size pending"}>{file.size <= 20_000_000 ? <Check size={17} /> : <CircleAlert size={16} />}</span></div><div><span>Resolution</span><strong>{imageDimensions ? `${imageDimensions.width} x ${imageDimensions.height}` : "Pending check"}</strong><span className={`ws-fact-status ${imageDimensions ? "passed" : "pending"}`} aria-label={imageDimensions ? "Resolution checked" : "Resolution pending"}>{imageDimensions ? <Check size={17} /> : <span>Pending</span>}</span></div><div><span>{isDoctorAnalysisView ? "Image clarity" : "Quality gate"}</span><strong>{qualityLabel}</strong><span className={`ws-fact-status ${analysis?.quality.passed || qualityCheck?.passed ? "passed" : qualityCheck?.status === "rejected" ? "rejected" : "pending"}`} aria-label={analysis?.quality.passed || qualityCheck?.passed ? "Quality check passed" : qualityCheck?.status === "rejected" ? "Quality review advised" : "Quality check pending"}>{analysis?.quality.passed || qualityCheck?.passed ? <Check size={17} /> : qualityCheck?.status === "rejected" ? <CircleAlert size={16} /> : <span>Pending</span>}</span></div></div></div></div>}
                <input ref={inputRef} className="workspace-file-input" type="file" accept="image/jpeg,image/png" onChange={selectFile} />
                {fileError && <p className="workspace-file-error" role="alert">{fileError}</p>}
                {user.role === "doctor" || viewAsDoctor ? (
                  <>
                    <label className="ws-field-label" htmlFor="clinical-note">
                      Clinical note <span>{analysis?.saved_case ? "(append to this saved case)" : "(optional; saved when you click Save Case)"}</span>
                    </label>
                    <textarea id="clinical-note" className="ws-textarea" rows={3} maxLength={4000} value={clinicalNote} onChange={(event) => setClinicalNote(event.target.value)} placeholder="Add lesion location, clinical history, relevant notes (e.g., duration, changes, prior biopsy)..." />
                    {user.role === "doctor" && analysis?.saved_case && (
                      <div style={{ display: "flex", alignItems: "center", gap: "10px", marginTop: "8px", flexWrap: "wrap" }}>
                        <button
                          type="button"
                          className="ws-secondary-button"
                          disabled={saveBusy || !clinicalNote.trim()}
                          onClick={() => void saveNoteOnAnalysisTab()}
                        >
                          {saveBusy ? "Saving note..." : "Save clinical note"}
                        </button>
                        {actionMessage && <span className="ws-saved-message" style={{ margin: 0 }}>{actionMessage}</span>}
                      </div>
                    )}
                  </>
                ) : (
                  <div className="ws-preflight-strip" aria-label="Inference lab pipeline specification">
                    <div><span>Active pipeline</span><strong>{activeTrack?.label ?? track}</strong></div>
                    <div><span>QualityGate floors</span><strong>Pass &ge; 20.0 &middot; Warn &lt; 35.0</strong></div>
                    <div><span>Spatial attribution</span><strong>{track === "ensemble" ? "16×16 ViT + 7×7 CNN Grad-CAM" : "Class-discriminative Grad-CAM"}</strong></div>
                  </div>
                )}
                <div className="workspace-analysis-footer"><span><Activity size={17} /> Image is processed for this analysis. Saving a case is optional.</span><button type="button" disabled={!file || analysisBusy || !tracks.find((item) => item.id === track)?.available} className="button button-primary workspace-analyze-button" onClick={() => void runAnalysis()}>{analysisBusy ? "Analyzing..." : "Analyze image"} <ArrowRight size={17} /></button></div>
              </section>
              <section className="ws-panel ws-results-panel"><div className="ws-results-heading"><h3><ChartNoAxesCombined size={18} /> {isDoctorAnalysisView ? "Triage outcome" : "Analysis results"}</h3>{analysis && <span className="ws-analysis-complete">{isDoctorAnalysisView ? "Ready" : "Analysis complete"}</span>}{!analysis && analysisError && <span className={`ws-analysis-rejected is-${analysisError.kind}`}>{analysisError.kind === "ood" ? (isDoctorAnalysisView ? "Non-dermoscopic image" : "Out-of-distribution") : analysisError.kind === "quality" ? "Image clarity low" : "Unavailable"}</span>}</div>{analysis ? <><AnalysisResultView analysis={analysis} user={user} previewAsDoctor={viewAsDoctor} consent={consent} setConsent={setConsent} onSave={() => void saveAnalysis()} saving={saveBusy} />{error && <p className="workspace-file-error" role="alert">{error}</p>}</> : analysisBusy ? <div className="ws-results-empty"><Activity size={30} /><h3>Analysis in progress</h3><p>{isDoctorAnalysisView ? "Evaluating lesion features and high-risk alert criteria…" : "The configured model is processing this image. Results will appear here when inference completes."}</p></div> : analysisError ? <AnalysisErrorCard err={analysisError} role={user.role} previewAsDoctor={viewAsDoctor} track={track} onReplace={() => inputRef.current?.click()} /> : <div className="ws-results-empty"><div className="ws-results-illustration" aria-hidden="true"><div className="ws-preview-window"><div className="ws-preview-topbar"><i /><i /><i /></div><span className="ws-preview-lesion" /><span className="ws-preview-copy"><i /><i /><i /></span></div></div><h3>Your analysis will appear here</h3><p>{isDoctorAnalysisView ? "Upload a dermoscopic image and click \"Analyze image\" to view lesion differential scores and high-risk triage alerts." : "Upload a dermoscopic image and click \"Analyze image\" to view classification results, calibrated confidence, and clinical triage information."}</p><aside className="ws-research-note"><ShieldAlert size={21} /><span><strong>Research use only</strong><small>This tool supports research and clinician review. It does not provide a diagnosis or replace professional judgment.</small></span></aside></div>}</section>
            </div>
            {analysis && (
              <div className="ws-analysis-workbench">
                {isDoctorAnalysisView ? (
                  <>
                    <CopilotPanel
                      analysisId={analysis.analysis_id}
                      predictionId={analysis.saved_case?.prediction_id ?? null}
                      role={user.role}
                      previewAsDoctor={viewAsDoctor}
                      copilotMeta={analysis.copilot_meta ?? initialData.copilot ?? null}
                      clinicalNote={clinicalNote}
                      onInsertClinicalDraft={user.role === "doctor" ? (draft) => setClinicalNote((prev) => (prev.trim() ? `${prev.trim()}\n\n${draft}` : draft)) : undefined}
                    />
                    <DermoscopyViewer
                      key={analysis.evidence_id ?? analysis.analysis_id ?? "active-viewer"}
                      saliency={analysis.saliency}
                      evidenceId={analysis.evidence_id}
                      aiConsent={aiConsent}
                      onConsentChange={setAiConsent}
                      role={user.role}
                      previewAsDoctor={viewAsDoctor}
                    />
                    <VisualRagSection visualRag={analysis.visual_rag} role={user.role} previewAsDoctor={viewAsDoctor} />
                  </>
                ) : (
                  <>
                    <DermoscopyViewer
                      key={analysis.evidence_id ?? analysis.analysis_id ?? "active-viewer"}
                      saliency={analysis.saliency}
                      evidenceId={analysis.evidence_id}
                      aiConsent={aiConsent}
                      onConsentChange={setAiConsent}
                      role={user.role}
                      previewAsDoctor={viewAsDoctor}
                    />
                    <BoardPanel
                      key={`${analysis.evidence_id ?? "no-evidence"}-${analysis.ai_assistance?.run?.run_id ?? "new"}`}
                      analysis={analysis}
                      aiConsent={aiConsent}
                      onConsentChange={setAiConsent}
                    />
                    <CopilotPanel
                      analysisId={analysis.analysis_id}
                      predictionId={analysis.saved_case?.prediction_id ?? null}
                      role={user.role}
                      previewAsDoctor={viewAsDoctor}
                      copilotMeta={analysis.copilot_meta ?? initialData.copilot ?? null}
                      clinicalNote={clinicalNote}
                    />
                    <SaliencyPanel saliency={analysis.saliency} role={user.role} previewAsDoctor={viewAsDoctor} />
                    <VisualRagSection visualRag={analysis.visual_rag} role={user.role} previewAsDoctor={viewAsDoctor} />
                  </>
                )}
                {user.role === "ml_reviewer" && !viewAsDoctor && (analysis.decision_trace || analysis.ensemble_breakdown) && (
                  <div className="ws-telemetry-grid">
                    {analysis.decision_trace && (
                      <section className="ws-panel ws-telemetry-panel">
                        <div className="ws-saliency-header">
                          <div>
                            <h4>DecisionPolicy rule trace</h4>
                            <p>Exact threshold comparisons executed by the calibrated triage policy.</p>
                          </div>
                          <span className="ws-saliency-badge">Policy Trace</span>
                        </div>
                        <div className="ws-table-wrap">
                          <table className="ws-data-table">
                            <thead><tr><th>Rule</th><th>Target</th><th>Calibrated prob</th><th>Threshold</th><th>Triggered</th><th>Outcome</th></tr></thead>
                            <tbody>
                              {analysis.decision_trace.rules.map((rule, index) => (
                                <tr key={`${rule.rule}-${index}`}>
                                  <th>{rule.rule}</th>
                                  <td>{rule.target.toUpperCase()}</td>
                                  <td>{rule.probability.toFixed(4)}</td>
                                  <td>{rule.operator} {rule.threshold.toFixed(4)}</td>
                                  <td>{rule.triggered ? "Yes" : "No"}</td>
                                  <td>{rule.effect}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </section>
                    )}
                    {analysis.ensemble_breakdown && (
                      <section className="ws-panel ws-telemetry-panel">
                        <div className="ws-saliency-header">
                          <div>
                            <h4>ViT &amp; CNN late-fusion branch telemetry</h4>
                            <p>Per-architecture calibrated probabilities prior to 0.50 / 0.50 soft voting.</p>
                          </div>
                          <span className="ws-saliency-badge">
                            {analysis.ensemble_breakdown.top1_agreement ? "Branches Agree" : "Branch Divergence"} &middot; JS {formatNumber(analysis.ensemble_breakdown.js_divergence_bits, 4)} bits
                          </span>
                        </div>
                        <div className="ws-saliency-metrics">
                          <div><span>DINOv2-LoRA (ViT)</span><strong>{String(analysis.ensemble_breakdown.vit_predicted_class ?? "").toUpperCase()} ({formatPercent(analysis.ensemble_breakdown.vit_confidence)})</strong></div>
                          <div><span>ConvNeXt-Tiny (CNN)</span><strong>{String(analysis.ensemble_breakdown.cnn_predicted_class ?? "").toUpperCase()} ({formatPercent(analysis.ensemble_breakdown.cnn_confidence)})</strong></div>
                          <div><span>Blend weights</span><strong>{formatNumber(analysis.ensemble_breakdown.vit_weight, 2)} ViT / {formatNumber(analysis.ensemble_breakdown.cnn_weight, 2)} CNN</strong></div>
                          <div><span>JS divergence</span><strong>{formatNumber(analysis.ensemble_breakdown.js_divergence_bits, 4)} bits</strong></div>
                        </div>
                      </section>
                    )}
                  </div>
                )}
              </div>
            )}
            {user.role === "ml_reviewer" && !viewAsDoctor && analysis && file && <div className="ws-panel ws-comparison"><h3>Compare all available model tracks</h3><p className="ws-muted">Each available reviewer track runs the same image through its configured Python inference pipeline. This can take several minutes.</p><button type="button" className="ws-secondary-button" disabled={compareBusy} onClick={() => void compareTracks()}>{compareBusy ? "Running model tracks…" : "Run 4-track comparison on this image"}</button>{compareError && <p className="workspace-file-error" role="alert">{compareError}</p>}{comparisons && <div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Model track</th><th>Version</th><th>Top class</th><th>Confidence</th><th>Inconclusive</th><th>Risk flags</th><th>p(mel)</th><th>p(bcc)</th><th>p(akiec)</th><th>Latency</th></tr></thead><tbody>{comparisons.map((item) => <tr key={item.track_id}><th>{item.label}</th>{item.error ? <td colSpan={9}>{item.error}</td> : <><td>{item.model_version}</td><td>{item.predicted_class?.toUpperCase()}</td><td>{formatPercent(item.confidence)}</td><td>{item.inconclusive ? "Yes" : "No"}</td><td>{item.risk_flags?.join(", ") || "—"}</td><td>{formatPercent(item.class_probabilities?.mel)}</td><td>{formatPercent(item.class_probabilities?.bcc)}</td><td>{formatPercent(item.class_probabilities?.akiec)}</td><td>{formatNumber(item.latency_ms, 1)} ms</td></>}</tr>)}</tbody></table>{comparisons.length === 0 && <p className="ws-muted">No trained reviewer model bundles are available.</p>}</div>}</div>}
          </>}

          {section === "cases" && <>
            <div className="workspace-section-title">
              <div>
                <span className="workspace-eyebrow">{user.role === "doctor" ? "PERSONAL CASE HISTORY" : "CROSS-CASE AUDIT QUEUE"}</span>
                <h2>{user.role === "doctor" ? "Your saved cases" : "Consent-saved cases"}</h2>
              </div>
              {user.role === "ml_reviewer" && (
                <a className="ws-secondary-button ws-export-button" href={`/api/cases/export.csv?${exportParams.toString()}`}>
                  <Download size={16} /> Export filtered CSV
                </a>
              )}
            </div>
            <p className="workspace-description">
              {user.role === "doctor"
                ? "Only cases saved to your account are shown. Records follow the configured 90-day retention period."
                : "Review and adjudicate consent-saved cases across workspace users. Clinical notes are read-only; adjudications append to the immutable audit record."}
            </p>

            {cases?.summary && (
              <div className="ws-case-summary">
                {[
                  {
                    key: "total",
                    label: "Total Saved Cases",
                    detail: user.role === "doctor" ? "Cases saved to your account" : "Consent-saved records in scope",
                    tone: "neutral",
                  },
                  {
                    key: "high_risk",
                    label: "High-Risk Alerts",
                    detail: user.role === "doctor" ? "Flagged for priority evaluation" : "Crossed mel / bcc / akiec cutoff",
                    tone: "danger",
                  },
                  {
                    key: "inconclusive",
                    label: "Inconclusive",
                    detail: user.role === "doctor" ? "Direct clinical exam required" : "Below global confidence floor",
                    tone: "warn",
                  },
                  ...(user.role === "ml_reviewer"
                    ? [{ key: "unreviewed", label: "Needs ML Review", detail: "Awaiting reviewer adjudication", tone: "accent" }]
                    : []),
                ]
                  .filter((item) => typeof (cases.summary as JsonObject)[item.key] === "number")
                  .map((item) => (
                    <article className={`ws-summary-kpi is-${item.tone}`} key={item.key}>
                      <span>{item.label}</span>
                      <strong>{Number((cases.summary as JsonObject)[item.key]).toLocaleString()}</strong>
                      <small>{item.detail}</small>
                    </article>
                  ))}
              </div>
            )}

            <section className="ws-filters-panel" aria-label="Case queue filters">
              <div className="ws-filters-header">
                <div>
                  <span className="ws-workbench-kicker">{user.role === "doctor" ? "SEARCH CASES" : "FILTER & PRIORITIZE QUEUE"}</span>
                  <h3>{user.role === "doctor" ? "Find Saved Cases" : "Case Search & Audit Filters"}</h3>
                </div>
                <div className="ws-filters-actions">
                  <button
                    className="ws-secondary-button"
                    type="button"
                    onClick={() => {
                      const reset = {
                        search: "", class_filter: "", review_status: "", owner_username: "",
                        risk_only: false, inconclusive: "", quality_warning: false,
                        start_date: "", end_date: "", min_confidence: "", max_confidence: "",
                        model_version: "", risk_flag: "", priority_sort: true,
                      };
                      setFilters(reset);
                      setAppliedFilters(reset);
                      setPage(1);
                    }}
                  >
                    Reset
                  </button>
                  <button
                    className="button button-primary ws-apply-filters-btn"
                    type="button"
                    onClick={() => { setPage(1); setAppliedFilters({ ...filters }); }}
                  >
                    Apply filters
                  </button>
                </div>
              </div>

              <div className="ws-filters-grid">
                <label className="ws-filter-field is-search">
                  <span>Search keywords</span>
                  <div className="ws-search-box">
                    <Search size={16} />
                    <input
                      type="text"
                      value={filters.search}
                      onChange={(event) => setFilters({ ...filters, search: event.target.value })}
                      placeholder={user.role === "doctor" ? "Case ID, lesion category, or clinical notes…" : "Case ID, predicted class, or clinical notes…"}
                    />
                  </div>
                </label>

                <div className="ws-filter-field">
                  <span>{user.role === "doctor" ? "Lesion category" : "Predicted class"}</span>
                  <CustomSelect
                    value={filters.class_filter}
                    onChange={(value) => setFilters({ ...filters, class_filter: value })}
                    options={[
                      { value: "", label: "All lesion categories", badge: "7" },
                      ...["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"].map((item) => ({
                        value: item,
                        label: classLabels[item],
                        badge: user.role === "doctor" ? undefined : item.toUpperCase(),
                        tone: (["mel", "bcc", "akiec"].includes(item) ? "danger" : "default") as "danger" | "default",
                      })),
                    ]}
                  />
                </div>

                <div className="ws-filter-field">
                  <span>{user.role === "doctor" ? "High-risk alert" : "High-risk flag"}</span>
                  <CustomSelect
                    value={filters.risk_flag}
                    onChange={(value) => setFilters({ ...filters, risk_flag: value })}
                    options={[
                      { value: "", label: user.role === "doctor" ? "Any high-risk alert" : "Any high-risk flag" },
                      { value: "mel", label: "Melanoma", badge: user.role === "doctor" ? undefined : "MEL", tone: "danger" },
                      { value: "bcc", label: "Basal cell carcinoma", badge: user.role === "doctor" ? undefined : "BCC", tone: "danger" },
                      { value: "akiec", label: "Actinic keratosis", badge: user.role === "doctor" ? undefined : "AKIEC", tone: "warn" },
                    ]}
                  />
                </div>

                <div className="ws-filter-field">
                  <span>{user.role === "doctor" ? "Assessment status" : "Triage certainty"}</span>
                  <CustomSelect
                    value={filters.inconclusive}
                    onChange={(value) => setFilters({ ...filters, inconclusive: value })}
                    options={
                      user.role === "doctor"
                        ? [
                            { value: "", label: "All assessments" },
                            { value: "true", label: "Inconclusive (direct exam)", tone: "warn" },
                            { value: "false", label: "Standard assessment", tone: "success" },
                          ]
                        : [
                            { value: "", label: "All triage results" },
                            { value: "true", label: "Inconclusive only", badge: "< floor", tone: "warn" },
                            { value: "false", label: "Confident only", badge: "≥ floor", tone: "success" },
                          ]
                    }
                  />
                </div>

                {user.role === "ml_reviewer" && (
                  <div className="ws-filter-field">
                    <span>Review status</span>
                    <CustomSelect
                      value={filters.review_status}
                      onChange={(value) => setFilters({ ...filters, review_status: value })}
                      options={[
                        { value: "", label: "All review statuses" },
                        { value: "unreviewed", label: "Unreviewed", badge: "Pending", tone: "warn" },
                        { value: "confirmed", label: "Confirmed", tone: "success" },
                        { value: "disagree", label: "Disagree", tone: "danger" },
                        { value: "uncertain", label: "Uncertain", tone: "warn" },
                        { value: "excluded", label: "Excluded" },
                      ]}
                    />
                  </div>
                )}

                {user.role === "ml_reviewer" && (
                  <div className="ws-filter-field">
                    <span>Model version</span>
                    <CustomSelect
                      value={filters.model_version}
                      onChange={(value) => setFilters({ ...filters, model_version: value })}
                      options={[
                        { value: "", label: "All model tracks" },
                        { value: "0.1.0-ensemble", label: "ViT + CNN Ensemble", badge: "0.1.0-ensemble" },
                        { value: "0.1.0-lora", label: "DINOv2-LoRA", badge: "0.1.0-lora" },
                        { value: "0.1.0-convnext", label: "ConvNeXt-Tiny", badge: "0.1.0-convnext" },
                        { value: "0.1.0-baseline", label: "DINOv2 Baseline", badge: "0.1.0-baseline" },
                      ]}
                    />
                  </div>
                )}

                <label className="ws-filter-field">
                  <span>Date from</span>
                  <input type="date" value={filters.start_date} onChange={(event) => setFilters({ ...filters, start_date: event.target.value })} />
                </label>

                <label className="ws-filter-field">
                  <span>Date through</span>
                  <input type="date" value={filters.end_date} onChange={(event) => setFilters({ ...filters, end_date: event.target.value })} />
                </label>

                {user.role === "ml_reviewer" && (
                  <>
                    <label className="ws-filter-field">
                      <span>Min confidence (0–1)</span>
                      <input type="number" min="0" max="1" step="0.05" placeholder="0.00" value={filters.min_confidence} onChange={(event) => setFilters({ ...filters, min_confidence: event.target.value })} />
                    </label>

                    <label className="ws-filter-field">
                      <span>Max confidence (0–1)</span>
                      <input type="number" min="0" max="1" step="0.05" placeholder="1.00" value={filters.max_confidence} onChange={(event) => setFilters({ ...filters, max_confidence: event.target.value })} />
                    </label>

                    <label className="ws-filter-field">
                      <span>Case owner</span>
                      <input type="text" value={filters.owner_username} onChange={(event) => setFilters({ ...filters, owner_username: event.target.value })} placeholder="e.g. demo_doctor" />
                    </label>
                  </>
                )}
              </div>

              <div className="ws-filter-toggles-row">
                <span className="ws-toolbar-label">Quick filters:</span>
                <label className={`ws-toggle-chip${filters.risk_only ? " is-checked" : ""}`}>
                  <input type="checkbox" checked={filters.risk_only} onChange={(event) => setFilters({ ...filters, risk_only: event.target.checked })} />
                  <span>High-risk flagged only</span>
                </label>
                {user.role === "ml_reviewer" && (
                  <label className={`ws-toggle-chip${filters.quality_warning ? " is-checked" : ""}`}>
                    <input type="checkbox" checked={filters.quality_warning} onChange={(event) => setFilters({ ...filters, quality_warning: event.target.checked })} />
                    <span>Borderline focus warning (&lt;35)</span>
                  </label>
                )}
                {user.role === "ml_reviewer" && (
                  <label className={`ws-toggle-chip${filters.priority_sort ? " is-checked" : ""}`}>
                    <input type="checkbox" checked={filters.priority_sort} onChange={(event) => setFilters({ ...filters, priority_sort: event.target.checked })} />
                    <span>Prioritize unreviewed &amp; high-risk first</span>
                  </label>
                )}
              </div>
            </section>

            {dataError && <p className="workspace-file-error" role="alert">{dataError}</p>}
            {dataBusy && <p className="ws-muted">Loading case details…</p>}
            {casesLoading ? (
              <div className="ws-queue-loading" role="status" aria-live="polite">
                <span><Activity size={16} /> Loading case queue…</span>
                {[0, 1, 2].map((row) => <i key={row} />)}
              </div>
            ) : (
              <div className="ws-case-list">
                {cases?.cases.map((record) => (
                  <button
                    type="button"
                    className={`ws-case-row${resultDetails?.case.prediction_id === record.prediction_id ? " selected" : ""}`}
                    key={record.prediction_id}
                    onClick={() => void openCase(record.prediction_id)}
                  >
                    <span className="ws-case-class">
                      <strong>{user.role === "doctor" ? clinicalName(record.predicted_class) : className(record.predicted_class)}</strong>
                      <small>
                        {new Date(record.created_at).toLocaleString()} &middot; Case <code>{record.prediction_id.slice(0, 12)}</code>
                        {user.role === "ml_reviewer" && record.owner_username ? ` · @${record.owner_username}` : ""}
                      </small>
                    </span>
                    <span className="ws-case-confidence">
                      <strong>{formatPercent(record.confidence)}</strong>
                      <small>{record.inconclusive ? "Inconclusive" : (user.role === "doctor" ? "Standard" : "Calibrated")}</small>
                    </span>
                    <span className="ws-case-flags">
                      {record.risk_flags.length
                        ? record.risk_flags.map((flag) => <b key={flag}>HIGH-RISK: {user.role === "doctor" ? (clinicalBarLabels[flag] ?? flag.toUpperCase()) : flag.toUpperCase()}</b>)
                        : <small>{user.role === "doctor" ? "No high-risk alert" : "No high-risk flag"}</small>}
                    </span>
                    {user.role === "ml_reviewer" && (
                      <span className={`ws-status-badge status-${record.review_status || "unreviewed"}`}>
                        {record.review_status || "unreviewed"}
                      </span>
                    )}
                    <ArrowRight size={17} />
                  </button>
                ))}
              </div>
            )}
            {cases && (
              <div className="ws-pagination">
                <button className="ws-secondary-button" disabled={page <= 1} onClick={() => setPage((current) => Math.max(1, current - 1))}>Previous</button>
                <span><strong>Page {cases.page} of {cases.pages}</strong> &middot; {cases.total} matching case(s)</span>
                <button className="ws-secondary-button" disabled={page >= cases.pages} onClick={() => setPage((current) => current + 1)}>Next</button>
              </div>
            )}
            {cases && cases.cases.length === 0 && <div className="ws-empty"><FolderClock size={26} /><strong>No saved cases match these filters</strong><span>Cases appear here after explicit consent to save an analysis.</span></div>}
            {resultDetails && <CaseDetailView details={resultDetails} user={user} onNote={submitClinicalNote} clinicalText={clinicalText} setClinicalText={setClinicalText} onDelete={() => void deleteCase()} deleteConfirmed={deleteConfirmed} setDeleteConfirmed={setDeleteConfirmed} reviewStatus={reviewStatus} setReviewStatus={setReviewStatus} reviewLabel={reviewLabel} setReviewLabel={setReviewLabel} failureTags={failureTags} toggleReviewTag={toggleReviewTag} reviewNotes={reviewNotes} setReviewNotes={setReviewNotes} onReview={submitReview} busy={dataBusy} message={actionMessage} />}
          </>}

          {section === "evidence" && <MetricsView data={metrics} role={user.role} error={dataError} analysis={analysis} imageName={file?.name ?? null} />}
          {section === "model_card" && <ModelCardView data={modelCard} role={user.role} error={dataError} />}
        </section>
      </div>
    </main>
    </>
  );
}

function AnalysisErrorCard({
  err,
  role,
  previewAsDoctor,
  track,
  onReplace,
}: {
  err: AnalysisErrorState;
  role: Role;
  previewAsDoctor: boolean;
  track: string;
  onReplace: () => void;
}) {
  const isReviewer = role === "ml_reviewer" && !previewAsDoctor;
  const isOod = err.kind === "ood";
  const isQuality = err.kind === "quality";

  const title = isReviewer
    ? isOod
      ? "OOD gate rejected non-dermoscopic input"
      : isQuality
        ? "QualityGate rejected input image"
        : "Inference pipeline returned an error"
    : isOod
      ? "This image does not look like a dermoscopic scan"
      : isQuality
        ? "Image clarity is too low to evaluate"
        : "Analysis could not be completed right now";

  const kicker = isReviewer
    ? isOod
      ? "DOMAIN GATE · OOD REJECTION"
      : isQuality
        ? "QUALITY GATE · PRE-INFERENCE CHECK"
        : "INFERENCE SERVICE · RUNTIME"
    : isOod
      ? "CLINICAL INPUT CHECK"
      : isQuality
        ? "IMAGE CLARITY CHECK"
        : "CLINICAL SUPPORT NOTICE";

  const doctorSummary = isOod
    ? "DermaAI only evaluates close-up dermoscopic skin lesion photographs. General photos, objects, or wide-field shots are blocked so they do not produce misleading lesion risk scores."
    : isQuality
      ? "The uploaded photograph is too blurry, dark, or low-resolution for reliable lesion assessment. Please retake or upload a sharper dermoscopic image."
      : "The automated assessment service could not process this image right now. Please try again in a moment or proceed with your standard clinical evaluation.";

  return (
    <div className={`ws-error-card is-${err.kind}`} role="alert">
      <div className="ws-error-head">
        <span className="ws-error-icon">
          {isOod || isQuality ? <ShieldAlert size={20} /> : <CircleAlert size={20} />}
        </span>
        <div>
          <span className="ws-error-kicker">{kicker}</span>
          <h3>{title}</h3>
        </div>
      </div>

      <p className="ws-error-message">{isReviewer ? err.message : doctorSummary}</p>

      {isReviewer ? (
        <>
          <div className="ws-error-meta-strip">
            <span>Track: <code>{track}</code></span>
            <span>Gate: <code>{isOod ? "dinov2_lora_384d_cosine" : isQuality ? "laplacian_quality_gate" : "inference_api"}</code></span>
            {isOod && <span>Index: <code>ham10000_rag_index.npz</code></span>}
          </div>

          {isOod && typeof err.topSimilarity === "number" && typeof err.threshold === "number" && (
            <div className="ws-error-metrics">
              <div>
                <span>Measured dermoscopy similarity</span>
                <code>{formatPercent(err.topSimilarity)}</code>
              </div>
              <div>
                <span>Minimum domain floor</span>
                <code>{formatPercent(err.threshold)}</code>
              </div>
            </div>
          )}

          {isQuality && typeof err.blurScore === "number" && (
            <div className="ws-error-metrics">
              <div>
                <span>Measured sharpness (Laplacian)</span>
                <code>{err.blurScore.toFixed(2)}</code>
              </div>
              <div>
                <span>Minimum sharpness floor</span>
                <code>20.00</code>
              </div>
            </div>
          )}

          <div className="ws-error-guidance">
            <span className="ws-error-guidance-title">Diagnostics &amp; verification checklist</span>
            <ul>
              <li><Check size={14} /><span>Confirm the test asset is an in-domain dermoscopic lesion crop rather than an OOD natural image</span></li>
              <li><Check size={14} /><span>Verify focus sharpness (Laplacian &ge; 20.00) and minimum 224 &times; 224 px RGB encoding</span></li>
              <li><Check size={14} /><span>Check <code>OOD_SIMILARITY_THRESHOLD</code> or <code>/api/predictions/analyze</code> response logs if calibrating</span></li>
            </ul>
          </div>
        </>
      ) : (
        <>
          <div className="ws-error-clinical-note">
            <span>Clinical fallback</span>
            <p>Do not rely on automated output for this image. Perform direct dermoscopic and clinical examination, or upload a clear close-up lesion scan.</p>
          </div>

          <div className="ws-error-guidance">
            <span className="ws-error-guidance-title">Recommended image for screening</span>
            <ul>
              <li><Check size={14} /><span>Close-up dermoscopic view centered on the skin lesion</span></li>
              <li><Check size={14} /><span>Even lighting and sharp focus without motion blur</span></li>
              <li><Check size={14} /><span>Standard JPEG or PNG photo without heavy cropping artifacts</span></li>
            </ul>
          </div>
        </>
      )}

      <div className="ws-error-actions">
        <button type="button" className="ws-secondary-button" onClick={onReplace}>
          <UploadCloud size={15} /> {isReviewer ? "Upload another test image" : "Choose a different image"}
        </button>
      </div>
    </div>
  );
}

function SaliencyPanel({ saliency, role, previewAsDoctor }: { saliency?: SaliencyPayload | null; role: Role; previewAsDoctor: boolean }) {
  const [targetSlot, setTargetSlot] = useState<"primary" | "secondary">("primary");
  if (!saliency || !saliency.available || !saliency.primary || !saliency.crop_image_url) return null;

  const isReviewer = role === "ml_reviewer" && !previewAsDoctor;
  const activeMap = targetSlot === "secondary" && saliency.secondary ? saliency.secondary : saliency.primary;
  const secondaryLabel = saliency.secondary
    ? (saliency.secondary.role_label === "competing_high_risk"
      ? `High-risk alert: ${isReviewer ? className(saliency.secondary.target_class) : clinicalName(saliency.secondary.target_class)} (${formatPercent(saliency.secondary.target_probability)})`
      : `Differential #2: ${isReviewer ? className(saliency.secondary.target_class) : clinicalName(saliency.secondary.target_class)} (${formatPercent(saliency.secondary.target_probability)})`)
    : null;

  return (
    <section className="ws-panel ws-saliency" aria-label="Grad-CAM spatial attribution">
      <header className="ws-workbench-header">
        <div className="ws-workbench-title-group">
          <span className="ws-workbench-icon"><Layers3 size={19} /></span>
          <div>
            <span className="ws-workbench-kicker">
              {isReviewer ? "SPATIAL ATTRIBUTION · ARCHITECTURAL DECOMPOSITION" : "IMAGE FOCUS OVERLAY"}
            </span>
            <h3>
              {isReviewer
                ? "Grad-CAM Spatial Attribution & ViT / CNN Branch Decomposition"
                : "Regions Influencing the Model Score"}
            </h3>
            <p>
              {isReviewer
                ? (saliency.is_ensemble
                  ? "DINOv2-LoRA (16×16 patch Grad-CAM + Token-CAM) · ConvNeXt-Tiny (7×7 Stage-3 Grad-CAM) · 0.50 / 0.50 late fusion."
                  : `Class-discriminative spatial activation using ${saliency.method ?? "Grad-CAM"} on the 224 × 224 evaluated field.`)
                : "Highlights lesion areas that weighed most heavily in the model's score. Not a lesion border or segmentation."}
            </p>
          </div>
        </div>
        <span className="ws-saliency-badge">{isReviewer ? (saliency.is_ensemble ? "ViT + CNN Grad-CAM" : "Grad-CAM") : "Not a lesion border"}</span>
      </header>

      {saliency.secondary && secondaryLabel && (
        <div className="ws-saliency-toolbar">
          <span className="ws-toolbar-label">Inspect spatial focus</span>
          <div className="ws-saliency-tabs" role="tablist" aria-label="Attributed class selector">
            <button
              type="button"
              role="tab"
              aria-selected={activeMap === saliency.primary}
              className={activeMap === saliency.primary ? "is-active" : ""}
              onClick={() => setTargetSlot("primary")}
            >
              <span className="ws-tab-dot is-primary" aria-hidden="true" />
              <span className="ws-tab-role">{isReviewer ? "Primary" : "Leading"}</span>
              <span className="ws-tab-name">{isReviewer ? className(saliency.primary.target_class) : clinicalName(saliency.primary.target_class)}</span>
              <code className="ws-tab-prob">{formatPercent(saliency.primary.target_probability)}</code>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={activeMap === saliency.secondary}
              className={activeMap === saliency.secondary ? "is-active" : ""}
              onClick={() => setTargetSlot("secondary")}
            >
              <span className={`ws-tab-dot ${saliency.secondary.role_label === "competing_high_risk" ? "is-danger" : "is-secondary"}`} aria-hidden="true" />
              <span className="ws-tab-role">{saliency.secondary.role_label === "competing_high_risk" ? "High-risk alert" : "Differential #2"}</span>
              <span className="ws-tab-name">{isReviewer ? className(saliency.secondary.target_class) : clinicalName(saliency.secondary.target_class)}</span>
              <code className="ws-tab-prob">{formatPercent(saliency.secondary.target_probability)}</code>
            </button>
          </div>
        </div>
      )}

      {isReviewer && (
        <div className="ws-saliency-metrics">
          <div><span>Attributed class</span><strong>{activeMap.target_class.toUpperCase()} <em>{formatPercent(activeMap.target_probability)}</em></strong></div>
          <div><span>Hotspot area (&ge;0.50)</span><strong>{formatPercent(activeMap.focus_area_ratio)} <em>of field</em></strong></div>
          <div>
            <span>{saliency.is_ensemble ? "ViT–CNN spatial cosine" : "Native resolution"}</span>
            <strong>
              {saliency.is_ensemble && activeMap.spatial_cosine_similarity !== null
                ? <>{formatNumber(activeMap.spatial_cosine_similarity, 4)} <em>({formatPercent(activeMap.spatial_cosine_similarity)})</em></>
                : (saliency.vit_grid_size ? `${saliency.vit_grid_size[0]}×${saliency.vit_grid_size[1]} patches` : saliency.cnn_grid_size ? `${saliency.cnn_grid_size[0]}×${saliency.cnn_grid_size[1]} cells` : "224×224")}
            </strong>
          </div>
          <div>
            <span>{saliency.is_ensemble ? "ViT–CNN hotspot IoU" : "Peak activation (x, y)"}</span>
            <strong>
              {saliency.is_ensemble && activeMap.hotspot_iou !== null
                ? <>{formatNumber(activeMap.hotspot_iou, 4)} <em>(&ge;50% mask)</em></>
                : `(${activeMap.peak_xy.x.toFixed(2)}, ${activeMap.peak_xy.y.toFixed(2)})`}
            </strong>
          </div>
        </div>
      )}

      {isReviewer && saliency.is_ensemble && activeMap.vit_overlay_url && activeMap.cnn_overlay_url ? (
        <div className="ws-saliency-grid is-three">
          <figure className="ws-saliency-card">
            <div className="ws-saliency-card-top">
              <span className="ws-saliency-chip">Branch 1 &middot; ViT-LoRA</span>
              <code>16 &times; 16 grid</code>
            </div>
            <Image src={activeMap.vit_overlay_url} alt={`DINOv2-LoRA 16x16 patch Grad-CAM for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption>
              <strong>DINOv2-LoRA (ViT-S/14)</strong>
              <small>Last-block Grad-CAM + Token-CAM projection</small>
            </figcaption>
          </figure>
          <figure className="ws-saliency-card">
            <div className="ws-saliency-card-top">
              <span className="ws-saliency-chip">Branch 2 &middot; ConvNeXt</span>
              <code>7 &times; 7 grid</code>
            </div>
            <Image src={activeMap.cnn_overlay_url} alt={`ConvNeXt-Tiny 7x7 spatial Grad-CAM for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption>
              <strong>ConvNeXt-Tiny (7&times;7 CNN)</strong>
              <small>Stage-3 depthwise convolutional Grad-CAM</small>
            </figcaption>
          </figure>
          <figure className="ws-saliency-card is-highlighted">
            <div className="ws-saliency-card-top">
              <span className="ws-saliency-chip is-primary">Consensus &middot; 0.50 / 0.50</span>
              <code>Peak ({activeMap.peak_xy.x.toFixed(2)}, {activeMap.peak_xy.y.toFixed(2)})</code>
            </div>
            <Image src={activeMap.fused_overlay_url} alt={`Late-fusion consensus Grad-CAM for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption>
              <strong>Late-Fusion Consensus Map</strong>
              <small>Hotspot covers {formatPercent(activeMap.focus_area_ratio)} of field (contour &ge; 55%)</small>
            </figcaption>
          </figure>
        </div>
      ) : (
        <div className="ws-saliency-grid is-two">
          <figure className="ws-saliency-card">
            <div className="ws-saliency-card-top">
              <span className="ws-saliency-chip">Evaluated View</span>
            </div>
            <Image src={saliency.crop_image_url} alt="Evaluated center-cropped dermoscopic view" width={224} height={224} unoptimized />
            <figcaption>
              <strong>Dermoscopic View</strong>
              <small>Centered lesion view used for assessment</small>
            </figcaption>
          </figure>
          <figure className="ws-saliency-card is-highlighted">
            <div className="ws-saliency-card-top">
              <span className="ws-saliency-chip is-primary">Focus Overlay</span>
              <code>{formatPercent(activeMap.focus_area_ratio)} of view</code>
            </div>
            <Image src={activeMap.fused_overlay_url} alt={`Focus overlay for ${activeMap.target_class}`} width={224} height={224} unoptimized />
            <figcaption>
              <strong>Model Focus Overlay</strong>
              <small>{clinicalName(activeMap.target_class)} ({formatPercent(activeMap.target_probability)})</small>
            </figcaption>
          </figure>
        </div>
      )}

      <div className="ws-saliency-footer">
        <span className="ws-footer-pill">{isReviewer ? "Artifact Audit" : "Clinical Note"}</span>
        <span>
          {isReviewer
            ? "Verify that high-activation contours (white outline ≥ 55%) center on pigmented lesion structures rather than vignette borders, ruler markings, or hair occlusion."
            : "Warm red/orange zones inside the white outline indicate structures that influenced the model score most—confirm they sit on the lesion rather than hair or skin markings."}
        </span>
      </div>
    </section>
  );
}

function VisualRagSection({ visualRag, role, previewAsDoctor }: { visualRag?: JsonObject; role: Role; previewAsDoctor: boolean }) {
  if (!visualRag) return null;
  const neighbors = Array.isArray(visualRag.neighbors) ? visualRag.neighbors as JsonObject[] : [];
  const isReviewer = role === "ml_reviewer" && !previewAsDoctor;
  if (visualRag.available !== true) {
    return (
      <section className="ws-panel ws-visual-rag">
        <p className="ws-muted">{String(visualRag.reason ?? "Visual reference search is unavailable.")}</p>
      </section>
    );
  }
  return (
    <section className="ws-panel ws-visual-rag">
      <header className="ws-workbench-header">
        <div className="ws-workbench-title-group">
          <span className="ws-workbench-icon"><Search size={19} /></span>
          <div>
            <span className="ws-workbench-kicker">
              {isReviewer ? "VISUAL RAG · EMBEDDING NEIGHBORHOOD INSPECTOR" : "CLINICAL REFERENCE ARCHIVE"}
            </span>
            <h3>
              {isReviewer
                ? "Embedding Space Nearest Neighbors & OOF Counterfactuals"
                : "Visually Similar Confirmed Cases"}
            </h3>
            <p>
              {isReviewer ? (
                <>Retrieved via DINOv2 384-d cosine similarity across {String(visualRag.num_records ?? "10,015")} reference images (deduplicated by <code>lesion_id</code>). Research references only.</>
              ) : (
                "Closest matching biopsy- or follow-up-documented lesions from the HAM10000 clinical archive for side-by-side comparison."
              )}
            </p>
          </div>
        </div>
        <span className="ws-saliency-badge">
          {isReviewer
            ? `Agreement ${String(visualRag.agreement_count)} / ${neighbors.length}`
            : `${String(visualRag.agreement_count)} of ${neighbors.length} match leading category`}
        </span>
      </header>

      {isReviewer && (
        <div className="ws-rag-stats-strip">
          <div>
            <span>Top-1 cosine similarity</span>
            <strong>{formatPercent(visualRag.top_similarity)} <small>({formatNumber(visualRag.top_similarity, 3)})</small></strong>
          </div>
          <div>
            <span>Mean Top-{neighbors.length} similarity</span>
            <strong>{formatPercent(visualRag.mean_similarity)} <small>({formatNumber(visualRag.mean_similarity, 3)})</small></strong>
          </div>
          <div>
            <span>Neighborhood consensus</span>
            <strong>{String(visualRag.agreement_count)} of {neighbors.length} <small>match top-1</small></strong>
          </div>
          <div>
            <span>Embedding space density</span>
            <strong className={visualRag.is_ood_low_density ? "is-warn" : "is-ok"}>
              <i className="ws-status-dot" aria-hidden="true" />
              {visualRag.is_ood_low_density ? "Low-density OOD" : "In-distribution"}
            </strong>
          </div>
        </div>
      )}

      {!isReviewer && Boolean(visualRag.is_ood_low_density) && (
        <div className="ws-result-warning">
          <span className="ws-warning-chip">Atypical Pattern</span>
          <span>
            This lesion looks less similar to standard archive cases ({formatPercent(visualRag.top_similarity)} closest match). Rely primarily on direct clinical examination.
          </span>
        </div>
      )}

      {visualRag.has_high_risk_neighbor === true && (
        <div className="ws-result-warning">
          <span className="ws-warning-chip">{isReviewer ? "Reference Advisory" : "Archive Alert"}</span>
          <span>
            Visually similar archive cases include confirmed high-risk diagnoses:{" "}
            <strong>
              {Array.isArray(visualRag.high_risk_neighbor_classes)
                ? visualRag.high_risk_neighbor_classes.map((c) => (isReviewer ? String(c).toUpperCase() : clinicalName(String(c)))).join(", ")
                : "see cards below"}
            </strong>.
          </span>
        </div>
      )}

      <div className="ws-rag-grid">
        {neighbors.map((neighbor) => {
          const dxCode = String(neighbor.dx ?? "");
          const isHighRisk = ["mel", "bcc", "akiec"].includes(dxCode);
          return (
            <article className={`ws-rag-card${isHighRisk ? " is-high-risk" : ""}`} key={String(neighbor.image_id)}>
              <div className="ws-rag-card-top">
                <span className={`ws-rag-rank-pill${isHighRisk ? " is-high-risk" : ""}`}>
                  #{String(neighbor.rank)} &middot; {String(neighbor.similarity_tier)}
                </span>
                <code className="ws-rag-sim-value">{formatPercent(neighbor.cosine_similarity)}{!isReviewer ? " match" : ""}</code>
              </div>
              {neighbor.image_available === true && (
                <Image src={`/api/reference-atlas/${encodeURIComponent(String(neighbor.image_id))}`} alt={`HAM10000 reference lesion ${String(neighbor.image_id)}`} width={220} height={165} unoptimized />
              )}
              <div className="ws-rag-card-body">
                <h5>{isReviewer ? className(dxCode) : clinicalName(dxCode)}</h5>
                <dl className="ws-rag-meta">
                  <div><dt>Confirmation</dt><dd>{String(neighbor.dx_type_label)}</dd></div>
                  {isReviewer ? (
                    <>
                      <div><dt>Lesion ID</dt><dd><code>{String(neighbor.lesion_id)}</code></dd></div>
                      <div>
                        <dt>Held-out OOF</dt>
                        <dd>
                          <code>{String(neighbor.oof_predicted_class ?? "—").toUpperCase()}</code> &middot; {formatPercent(neighbor.oof_confidence)} (F{String(neighbor.oof_fold ?? "—")})
                        </dd>
                      </div>
                    </>
                  ) : (
                    Boolean(neighbor.localization && String(neighbor.localization).toLowerCase() !== "unknown") && (
                      <div><dt>Site</dt><dd>{String(neighbor.localization)}</dd></div>
                    )
                  )}
                </dl>
              </div>
            </article>
          );
        })}
      </div>
      {isReviewer && Boolean(visualRag.counterfactual_neighbor) && (
        <details className="ws-trace">
          <summary>Contrastive boundary neighbor &middot; closest competing class: <code>{String(visualRag.counterfactual_target_class ?? "competing class").toUpperCase()}</code></summary>
          <pre>{JSON.stringify(visualRag.counterfactual_neighbor, null, 2)}</pre>
        </details>
      )}
    </section>
  );
}

function AnalysisResultView({ analysis, user, previewAsDoctor, consent, setConsent, onSave, saving }: { analysis: Analysis; user: WorkspaceData["user"]; previewAsDoctor: boolean; consent: boolean; setConsent: (value: boolean) => void; onSave: () => void; saving: boolean }) {
  const result = analysis.result;
  const ranked = Object.entries(result.class_probabilities).sort((a, b) => b[1] - a[1]);
  const isReviewer = user.role === "ml_reviewer" && !previewAsDoctor;
  const triageLabel = result.is_inconclusive
    ? "Inconclusive"
    : result.risk_flags.length
      ? "High-risk alert"
      : (isReviewer ? "No flags triggered" : "Standard review");
  const subModelDisagreement = !isReviewer && Boolean(analysis.disagreement?.eligible);
  return <aside className="ws-result-panel">
    <div className="ws-outcome-row">
      <article className="ws-predicted-card">
        <div className="ws-outcome-mark"><Activity size={22} /></div>
        <div>
          <span>{isReviewer ? "Predicted class" : "Leading category"}</span>
          <h3>{isReviewer ? className(result.predicted_class) : clinicalName(result.predicted_class)}</h3>
          <small>{formatPercent(result.confidence)} {isReviewer ? "calibrated confidence" : "estimated likelihood"}</small>
        </div>
      </article>
      <article className={`ws-triage-card${result.is_inconclusive || result.risk_flags.length ? " needs-review" : ""}`}>
        <div className="ws-outcome-mark"><ShieldAlert size={22} /></div>
        <div>
          <span>Triage</span>
          <strong>{triageLabel}</strong>
          <small>
            {result.is_inconclusive
              ? "Direct clinician exam required"
              : result.risk_flags.length
                ? (isReviewer ? `${result.risk_flags.length} independent threshold(s) crossed` : "Priority clinical evaluation advised")
                : "No high-risk alert triggered"}
          </small>
        </div>
      </article>
    </div>
    {result.is_inconclusive && <div className="ws-result-warning"><strong>Inconclusive assessment.</strong> Direct clinician evaluation is required.</div>}
    {result.risk_flags.length > 0 && (
      <div className="ws-risk-alert">
        {result.risk_flags.map((flag) => (
          <div className="ws-risk-alert-item" key={flag}>
            <div className="ws-risk-alert-title">
              <ShieldAlert size={16} />
              <strong>High-risk alert: {isReviewer ? className(flag) : clinicalName(flag)} ({formatPercent(result.class_probabilities[flag])})</strong>
            </div>
            <span>
              {isReviewer
                ? "This independent threshold is shown regardless of the top-ranked class. It is not a diagnosis."
                : "Flagged for priority clinical inspection even when a benign lesion ranks higher. Not a diagnosis."}
            </span>
          </div>
        ))}
      </div>
    )}
    {subModelDisagreement && (
      <div className="ws-result-warning">
        <strong>Sub-model uncertainty.</strong> Internal screening models ranked competing categories—review the differential probabilities carefully alongside clinical exam.
      </div>
    )}
    <div className={`ws-results-data-grid${!isReviewer ? " is-doctor" : ""}`}>
      <section className="ws-probability-panel">
        <h4>{isReviewer ? <>Class probabilities <span>(calibrated)</span></> : <>Differential likelihoods <span>(7 categories)</span></>}</h4>
        <div className="ws-probabilities">
          {ranked.map(([code, value]) => (
            <div className={`ws-probability${!isReviewer ? " is-clinical" : ""}`} key={code}>
              <span>{isReviewer ? code.toUpperCase() : (clinicalBarLabels[code] ?? code.toUpperCase())}</span>
              <div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div>
              <strong>{formatPercent(value)}</strong>
            </div>
          ))}
        </div>
      </section>
      {isReviewer && (
        <aside className="ws-result-stat-list">
          <div><span>Calibrated confidence</span><strong>{formatNumber(result.confidence, 3)}</strong></div>
          <div><span>Risk flags</span><strong>{result.risk_flags.length ? result.risk_flags.map((flag) => flag.toUpperCase()).join(", ") : "None"}</strong></div>
          <div><span>Latency / Blur</span><strong>{`${formatNumber(analysis.latency_ms, 0)} ms · ${formatNumber(analysis.quality.blur_score, 1)}`}</strong></div>
        </aside>
      )}
    </div>
    {isReviewer && analysis.clinical_summary && <div className="ws-summary"><strong>Clinical triage summary</strong><p>{analysis.clinical_summary}</p></div>}
    {analysis.quality.warning && (
      <p className="ws-quality-warning">
        {isReviewer
          ? "Borderline focus: review the dermoscopic preview carefully. This image passed the configured blur floor."
          : "Focus appears slightly soft: verify fine dermoscopic detail directly."}
      </p>
    )}
    <div className="ws-result-actions">
      {analysis.saved_case ? (
        <p className="ws-saved-message">Case saved to My Case History</p>
      ) : (
        analysis.analysis_id && (
          <div className="ws-save-case">
            <label>
              <input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} />{" "}
              {isReviewer
                ? "I consent to saving this case to the audit history."
                : "I confirm consent to save this case to My Case History (90-day retention)."}
            </label>
            <button type="button" className="button button-primary" disabled={!consent || saving} onClick={onSave}>
              {saving ? "Saving..." : "Save Case"}
            </button>
            <small>Image and assessment are stored only after explicit consent.</small>
          </div>
        )
      )}
    </div>
  </aside>;
}

function MetricsView({ data, role, error, analysis, imageName }: { data: JsonObject | null; role: Role; error: string; analysis: Analysis | null; imageName: string | null }) {
  if (error) return <p className="workspace-file-error" role="alert">{error}</p>;
  if (!data) return <WorkspaceLoading title="Preparing model evaluation" description="Loading clinical validation results." />;
  const report = data.report && typeof data.report === "object" ? data.report as JsonObject : null;
  if (!report) return <div className="ws-empty"><ChartNoAxesCombined size={26} /><strong>No validation report is available for this mode.</strong><span>Validation figures are computed across held-out archive cases, not an individual upload.</span></div>;
  const recalls = report.per_class_recall as Record<string, number> | undefined;
  const precision = report.per_class_precision as Record<string, number> | undefined;
  const f1 = report.per_class_f1 as Record<string, number> | undefined;
  const classOrder = Array.isArray(report.class_order) ? report.class_order as string[] : Object.keys(recalls ?? {});
  const highRiskKeys = ["mel", "bcc", "akiec"].filter((k) => typeof recalls?.[k] === "number");
  const meanHighRiskRecall = highRiskKeys.length ? highRiskKeys.reduce((sum, k) => sum + (recalls?.[k] ?? 0), 0) / highRiskKeys.length : null;
  const macroRecall = classOrder.length && recalls ? classOrder.reduce((sum, k) => sum + (recalls[k] ?? 0), 0) / classOrder.length : null;
  const sampleCount = typeof report.sample_count === "number" ? report.sample_count.toLocaleString() : "Unavailable";
  const high = ((report.high_risk_vs_benign_sensitivity_at_90_specificity as JsonObject | undefined)?.pooled_outer_test as JsonObject | undefined) ?? {};
  const melNevus = (report.mel_nv_confusion && typeof report.mel_nv_confusion === "object" ? report.mel_nv_confusion : {}) as JsonObject;
  const summary = (data.cv_summary && typeof data.cv_summary === "object" ? data.cv_summary : {}) as JsonObject;
  const evaluationScope = String(summary.oof_run_scope ?? "Unavailable").replaceAll("_", " ");
  const bootstrapMethod = String(report.bootstrap_method ?? "Unavailable").replaceAll("_", " ").replace(/^lesion id/i, "Lesion ID");
  const crossTracks = data.cross_track_reports && typeof data.cross_track_reports === "object" ? data.cross_track_reports as Record<string, JsonObject> : {};
  const analytics = data.review_analytics && typeof data.review_analytics === "object" ? data.review_analytics as JsonObject : null;
  const authEvents = Array.isArray(data.auth_events) ? data.auth_events as JsonObject[] : [];
  const supportMap = report.per_class_support as Record<string, number> | undefined;
  const ciMap = report.per_class_recall_95_ci as Record<string, number[] | { lower: number; upper: number }> | undefined;
  const formatCi = (code: string) => {
    const interval = ciMap?.[code];
    return Array.isArray(interval)
      ? `${formatPercent(interval[0])}–${formatPercent(interval[1])}`
      : interval && "lower" in interval
        ? `${formatPercent(interval.lower)}–${formatPercent(interval.upper)}`
        : "Unavailable";
  };

  if (role === "doctor") {
    const trackInfo = (data.track && typeof data.track === "object" ? data.track : {}) as JsonObject;
    const modeTitle = String(trackInfo.doctor_label ?? "Clinical Screening Mode");
    const orderedDoctorClasses = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"].filter((c) => classOrder.includes(c));
    return (
      <div className="ws-metrics-view">
        <div className="workspace-section-title">
          <div>
            <span className="workspace-eyebrow">CLINICAL VALIDATION &middot; {modeTitle.toUpperCase()}</span>
            <h2>Detection accuracy &amp; operating limits</h2>
          </div>
          <span className="ws-data-source">{sampleCount} validated cases</span>
        </div>
        <p className="workspace-description">
          Summarizes how reliably this screening mode detected high-risk lesions across {sampleCount} held-out dermatoscopic cases from the HAM10000 clinical archive.
        </p>

        <ImageEvidenceSummary analysis={analysis} imageName={imageName} role="doctor" />

        <div className="ws-evidence-subheading">
          <h3>High-risk lesion detection rates</h3>
          <p>Sensitivity (detection rate) across biopsy- and clinical-follow-up-documented archive cases.</p>
        </div>
        <div className="ws-metric-grid">
          <MetricCard label="Melanoma sensitivity" value={formatPercent(recalls?.mel)} detail={`95% range: ${formatCi("mel")}`} />
          <MetricCard label="Basal cell carcinoma" value={formatPercent(recalls?.bcc)} detail={`95% range: ${formatCi("bcc")}`} />
          <MetricCard label="Actinic keratosis / IEC" value={formatPercent(recalls?.akiec)} detail={`95% range: ${formatCi("akiec")}`} />
          <MetricCard label="Combined high-risk sensitivity" value={formatPercent(high.sensitivity)} detail="At 90% benign specificity" />
        </div>

        <div className="ws-evidence-detail-grid">
          <section className="ws-panel ws-evidence-detail-card">
            <div className="ws-evidence-detail-heading">
              <div>
                <h3>Melanoma vs. benign nevus overlap</h3>
                <p>The most common clinical differential pitfall in pigmented lesion screening.</p>
              </div>
            </div>
            <div className="ws-directional-confusion">
              <div>
                <span>Melanoma ranked as benign nevus</span>
                <strong>
                  {formatPercent(melNevus.mel_to_nv_rate)}{" "}
                  <small>{typeof melNevus.mel_to_nv_count === "number" ? `(${melNevus.mel_to_nv_count.toLocaleString()} of ${Number(melNevus.mel_support ?? 0).toLocaleString()} melanomas)` : ""}</small>
                </strong>
              </div>
              <div>
                <span>Benign nevus ranked as melanoma</span>
                <strong>
                  {formatPercent(melNevus.nv_to_mel_rate)}{" "}
                  <small>{typeof melNevus.nv_to_mel_count === "number" ? `(${melNevus.nv_to_mel_count.toLocaleString()} of ${Number(melNevus.nv_support ?? 0).toLocaleString()} nevi)` : ""}</small>
                </strong>
              </div>
            </div>
            <p className="ws-muted">
              Because early melanoma and atypical nevi share overlapping dermoscopic features, independent high-risk alerts fire even when benign nevus ranks first.
            </p>
          </section>

          <section className="ws-panel ws-evidence-detail-card">
            <div className="ws-evidence-detail-heading">
              <div>
                <h3>Clinical operating boundaries</h3>
                <p>Situations where automated output must not guide triage.</p>
              </div>
            </div>
            <ul className="ws-model-list">
              <li><strong>Clinical suspicion overrides scores:</strong> Biopsy or refer any clinically concerning or evolving lesion regardless of model likelihood.</li>
              <li><strong>Dermoscopy only:</strong> Not validated for distant smartphone photos, mucosal, nail/subungual, or non-skin images.</li>
              <li><strong>Fixed 7-category scope:</strong> Amelanotic melanoma, squamous cell carcinoma, infections, and rare tumors may be misclassified into the closest of the 7 categories.</li>
              <li><strong>Inconclusive alerts:</strong> Low-certainty assessments require direct dermatoscopic examination.</li>
            </ul>
          </section>
        </div>

        <div className="ws-panel">
          <h3>Performance across all 7 supported categories</h3>
          <div className="ws-table-wrap">
            <table className="ws-data-table">
              <thead>
                <tr>
                  <th>Lesion category</th>
                  <th>Detection rate (Sensitivity)</th>
                  <th>95% range</th>
                  <th>Positive predictive value</th>
                  <th>Validated cases</th>
                </tr>
              </thead>
              <tbody>
                {orderedDoctorClasses.map((code) => (
                  <tr key={code}>
                    <th>{clinicalName(code)}</th>
                    <td>{formatPercent(recalls?.[code])}</td>
                    <td>{formatCi(code)}</td>
                    <td>{formatPercent(precision?.[code])}</td>
                    <td>{supportMap?.[code]?.toLocaleString() ?? "Unavailable"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    );
  }

  return <div className="ws-metrics-view"><div className="workspace-section-title"><div><span className="workspace-eyebrow">MODEL EVIDENCE · {String(data.track_id).toUpperCase()}</span><h2>Metrics &amp; audit</h2></div><span className="ws-data-source">{sampleCount} held-out samples</span></div><p className="workspace-description">Image-specific inference appears below when available. Cross-validation scores and the confusion matrix summarize the evaluation dataset.</p>
    <ImageEvidenceSummary analysis={analysis} imageName={imageName} role={role} />
    <div className="ws-evidence-subheading"><h3>Dataset evaluation metrics</h3><p>These pooled out-of-fold values describe held-out dataset performance, not the currently uploaded image.</p></div>
    <div className="ws-metric-grid"><MetricCard label="High-risk mean recall" value={formatPercent(meanHighRiskRecall)} detail="Mean recall: mel, bcc, akiec" /><MetricCard label="Macro recall (bal. acc)" value={formatPercent(macroRecall)} detail="Mean recall across 7 classes" /><MetricCard label="High-risk sensitivity" value={formatPercent(high.sensitivity)} detail="At 90% validation specificity" /><MetricCard label="Macro F1" value={formatNumber(report.macro_f1)} detail={`Calibrated ECE ${formatNumber(report.ece_after_temperature_scaling)}`} /></div>
    <ConfusionMatrix report={report} />
    <div className="ws-panel"><h3>Per-class performance</h3><div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th><th>Recall 95% CI</th></tr></thead><tbody>{classOrder.map((code) => <tr key={code}><th>{className(code)}</th><td>{formatPercent(precision?.[code])}</td><td>{formatPercent(recalls?.[code])}</td><td>{formatPercent(f1?.[code])}</td><td>{supportMap?.[code] ?? "Unavailable"}</td><td>{formatCi(code)}</td></tr>)}</tbody></table></div></div>
    <section className="ws-panel ws-provenance-panel"><div className="ws-provenance-heading"><div><h3>Evaluation provenance</h3><p>Training and evaluation details for this report.</p></div><span>{evaluationScope === "full five fold" ? "Full five-fold evaluation" : evaluationScope}</span></div><div className="ws-provenance-grid"><div><small>Evaluation scope</small><strong>{evaluationScope === "full five fold" ? "Full five-fold evaluation" : evaluationScope}</strong></div><div><small>Folds executed</small><strong>{String(summary.n_folds_executed ?? "Unavailable")}</strong></div><div><small>Bootstrap method</small><strong>{bootstrapMethod}</strong></div></div></section>
    <div className="ws-two-panels"><CurvePlot title="ROC curves (pooled OOF)" curves={report.roc_curves} xKey="fpr" yKey="tpr" /><CurvePlot title="Precision-recall curves (pooled OOF)" curves={report.pr_curves} xKey="recall" yKey="precision" /></div>
    <div className="ws-panel"><h3>Calibration</h3><div className="ws-metric-grid"><MetricCard label="ECE before temperature scaling" value={formatNumber(report.ece_before_temperature_scaling)} /><MetricCard label="ECE after temperature scaling" value={formatNumber(report.ece_after_temperature_scaling)} /></div><p className="ws-muted">Calibration values come from the evaluation report&apos;s pooled out-of-fold predictions.</p></div>
    <div className="ws-evidence-detail-grid">
      <section className="ws-panel ws-evidence-detail-card"><div className="ws-evidence-detail-heading"><div><h3>High-risk sensitivity at 90% specificity</h3><p>Held-out performance at the selected operating point.</p></div></div><div className="ws-metric-grid"><MetricCard label="Sensitivity" value={formatPercent(high.sensitivity)} /><MetricCard label="Measured specificity" value={formatPercent(high.specificity)} /><MetricCard label="High-risk support" value={typeof high.high_risk_support === "number" ? high.high_risk_support.toLocaleString() : "Unavailable"} /><MetricCard label="Benign support" value={typeof high.benign_support === "number" ? high.benign_support.toLocaleString() : "Unavailable"} /></div><p className="ws-muted">This evaluation operating point is separate from the deployed checkpoint thresholds.</p></section>
      <section className="ws-panel ws-evidence-detail-card"><div className="ws-evidence-detail-heading"><div><h3>Melanoma and nevus review</h3><p>How often these two classes were confused in held-out predictions.</p></div></div><div className="ws-metric-grid"><MetricCard label="Combined confusion rate" value={formatPercent(melNevus.rate)} /><MetricCard label="Melanoma samples" value={typeof melNevus.mel_support === "number" ? melNevus.mel_support.toLocaleString() : "Unavailable"} /><MetricCard label="Nevus samples" value={typeof melNevus.nv_support === "number" ? melNevus.nv_support.toLocaleString() : "Unavailable"} /></div><div className="ws-directional-confusion"><div><span>Melanoma predicted as nevus</span><strong>{formatPercent(melNevus.mel_to_nv_rate)} <small>{typeof melNevus.mel_to_nv_count === "number" ? `(${melNevus.mel_to_nv_count.toLocaleString()} cases)` : ""}</small></strong></div><div><span>Nevus predicted as melanoma</span><strong>{formatPercent(melNevus.nv_to_mel_rate)} <small>{typeof melNevus.nv_to_mel_count === "number" ? `(${melNevus.nv_to_mel_count.toLocaleString()} cases)` : ""}</small></strong></div></div></section>
    </div>
    {role === "ml_reviewer" && <>
      {Object.keys(crossTracks).length > 0 && <div className="ws-panel"><h3>Cross-architecture OOF comparison</h3><div className="ws-table-wrap"><table className="ws-data-table"><thead><tr><th>Track</th><th>High-Risk Recall</th><th>Mel Recall</th><th>BCC Recall</th><th>Macro F1</th><th>Calibrated ECE</th><th>Samples</th></tr></thead><tbody>{Object.entries(crossTracks).map(([id, item]) => { const r = (item.per_class_recall as Record<string, number> | undefined) ?? {}; const hr = ["mel", "bcc", "akiec"].filter((k) => typeof r[k] === "number"); const hrMean = hr.length ? hr.reduce((s, k) => s + r[k], 0) / hr.length : null; return <tr key={id}><th>{id}{id === data.track_id ? " · active" : ""}</th><td>{formatPercent(hrMean)}</td><td>{formatPercent(r.mel)}</td><td>{formatPercent(r.bcc)}</td><td>{formatNumber(item.macro_f1)}</td><td>{formatNumber(item.ece_after_temperature_scaling)}</td><td>{typeof item.sample_count === "number" ? item.sample_count.toLocaleString() : "Unavailable"}</td></tr>; })}</tbody></table></div></div>}
      {analytics && (
        <div className="ws-panel">
          <div className="ws-saliency-header">
            <div>
              <h3>Saved-case review analytics</h3>
              <p>Aggregated reviewer adjudications across consent-saved cases (distinct from held-out OOF evaluation).</p>
            </div>
            <span className="ws-saliency-badge">Case Adjudication</span>
          </div>
          <div className="ws-metric-grid">
            <MetricCard label="Saved cases" value={String(analytics.total_cases ?? 0)} />
            <MetricCard label="Unreviewed" value={String((analytics.by_review_status as JsonObject | undefined)?.unreviewed ?? 0)} />
            <MetricCard label="Label agreement" value={formatPercent(analytics.label_agreement_rate)} />
          </div>
          <div className="ws-analytics-breakdowns">
            <div className="ws-analytics-card">
              <span>By review verdict</span>
              <div className="ws-analytics-chips">
                {Object.entries((analytics.by_review_status as Record<string, number> | undefined) ?? {}).map(([statusKey, count]) => (
                  <div className="ws-analytics-chip" key={statusKey}>
                    <span>{statusKey}</span>
                    <code>{count}</code>
                  </div>
                ))}
              </div>
            </div>
            <div className="ws-analytics-card">
              <span>Failure-mode tag frequency</span>
              <div className="ws-analytics-chips">
                {Object.entries((analytics.failure_mode_tag_counts as Record<string, number> | undefined) ?? {}).length > 0
                  ? Object.entries((analytics.failure_mode_tag_counts as Record<string, number> | undefined) ?? {}).map(([tagKey, count]) => (
                      <div className="ws-analytics-chip" key={tagKey}>
                        <span>{tagKey.replaceAll("_", " ")}</span>
                        <code>{count}</code>
                      </div>
                    ))
                  : <small className="ws-muted">No failure-mode tags recorded yet.</small>}
              </div>
            </div>
            <div className="ws-analytics-card">
              <span>Saved cases by model track</span>
              <div className="ws-analytics-chips">
                {Object.entries((analytics.by_model_version as Record<string, number> | undefined) ?? {}).map(([ver, count]) => (
                  <div className="ws-analytics-chip" key={ver}>
                    <span>{ver}</span>
                    <code>{count}</code>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
      {authEvents.length > 0 && (
        <details className="ws-panel ws-session-log-details">
          <summary>Your personal session activity ({authEvents.length} recent sign-in event{authEvents.length === 1 ? "" : "s"} &middot; scoped to your account)</summary>
          <div className="ws-table-wrap">
            <table className="ws-data-table">
              <thead><tr><th>Event</th><th>Account</th><th>Timestamp (UTC)</th></tr></thead>
              <tbody>
                {authEvents.map((event, index) => (
                  <tr key={String(event.event_id ?? index)}>
                    <td><span className="ws-event-chip">{String(event.event_type ?? "").replaceAll("_", " ")}</span></td>
                    <td><code>@{String(event.username ?? "—")}</code></td>
                    <td>{String(event.event_at ?? "")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </>}
  </div>;
}

function ImageEvidenceSummary({ analysis, imageName, role = "ml_reviewer" }: { analysis: Analysis | null; imageName: string | null; role?: Role }) {
  const isDoctor = role === "doctor";
  if (!analysis) {
    return (
      <section className="ws-current-evidence is-empty">
        <div className="ws-current-evidence-heading">
          <span className="ws-evidence-icon"><FileImage size={18} /></span>
          <div>
            <h3>{isDoctor ? "Current session case" : "Current image evidence"}</h3>
            <p>{imageName ? `Selected image: ${imageName}.` : "No image has been analyzed in this session yet."} Run an assessment in Upload &amp; Triage to compare it against clinical validation benchmarks.</p>
          </div>
        </div>
        <span className="ws-evidence-pending">No active image</span>
      </section>
    );
  }
  const probabilities = Object.entries(analysis.result.class_probabilities).sort((a, b) => b[1] - a[1]);
  return (
    <section className="ws-current-evidence">
      <div className="ws-current-evidence-heading">
        <span className="ws-evidence-icon"><FileImage size={18} /></span>
        <div>
          <h3>{isDoctor ? "Current session case" : "Current image evidence"}</h3>
          <p>{imageName ? `Active assessment for ${imageName}.` : "Latest assessment from this session."}</p>
        </div>
        <span className="ws-evidence-complete">Assessed</span>
      </div>
      <div className="ws-current-evidence-summary">
        <div><span>{isDoctor ? "Leading category" : "Predicted class"}</span><strong>{isDoctor ? clinicalName(analysis.result.predicted_class) : className(analysis.result.predicted_class)}</strong></div>
        <div><span>{isDoctor ? "Estimated likelihood" : "Calibrated confidence"}</span><strong>{formatPercent(analysis.result.confidence)}</strong></div>
        {!isDoctor && <div><span>Quality gate</span><strong className={analysis.quality.passed ? "pass" : "review"}>{analysis.quality.passed ? "Passed" : "Review advised"}</strong></div>}
        <div><span>{isDoctor ? "High-risk alerts" : "Risk flags"}</span><strong>{analysis.result.risk_flags.length ? analysis.result.risk_flags.map((flag) => (isDoctor ? (clinicalBarLabels[flag] ?? flag.toUpperCase()) : flag.toUpperCase())).join(", ") : "None"}</strong></div>
        <div><span>{isDoctor ? "Assessment status" : "Inconclusive"}</span><strong>{isDoctor ? (analysis.result.is_inconclusive ? "Inconclusive" : "Standard") : (analysis.result.is_inconclusive ? "Yes" : "No")}</strong></div>
        {!isDoctor && <div><span>Inference latency</span><strong>{formatNumber(analysis.latency_ms, 1)} ms</strong></div>}
      </div>
      <h4>{isDoctor ? "Differential likelihoods" : "Image class probabilities"}</h4>
      <div className="ws-current-probabilities">
        {probabilities.map(([label, value]) => (
          <div className={`ws-probability${isDoctor ? " is-clinical" : ""}`} key={label}>
            <span>{isDoctor ? (clinicalBarLabels[label] ?? label.toUpperCase()) : label.toUpperCase()}</span>
            <div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div>
            <strong>{formatPercent(value)}</strong>
          </div>
        ))}
      </div>
      <small className="ws-evidence-note">These figures apply only to the current uploaded image and do not establish a diagnosis.</small>
    </section>
  );
}

function ModelCardView({ data, role = "ml_reviewer", error }: { data: JsonObject | null; role?: Role; error: string }) {
  const [tab, setTab] = useState<ModelCardTab>("overview");
  if (error) return <p className="workspace-file-error" role="alert">{error}</p>;
  if (!data) return <WorkspaceLoading title="Loading documentation" description="Retrieving clinical scope and safety documentation." />;

  const track = (data.track && typeof data.track === "object" ? data.track : {}) as JsonObject;
  const bundle = (data.bundle && typeof data.bundle === "object" ? data.bundle : {}) as JsonObject;
  const report = (data.report && typeof data.report === "object" ? data.report : {}) as JsonObject;
  const summary = (data.cv_summary && typeof data.cv_summary === "object" ? data.cv_summary : {}) as JsonObject;
  const classOrder = Array.isArray(report.class_order) ? report.class_order as string[] : [];
  const displayClassOrder = ["mel", "bcc", "akiec", "nv", "bkl", "df", "vasc"].filter((code) => classOrder.includes(code));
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

  if (role === "doctor") {
    const thresholds = bundle.high_risk_thresholds && typeof bundle.high_risk_thresholds === "object" ? bundle.high_risk_thresholds as Record<string, number> : {};
    const modeLabel = String(track.doctor_label ?? "Consensus Screening");
    return (
      <div className="ws-model-card-page">
        <header className="ws-model-card-header">
          <div>
            <span className="workspace-eyebrow">CLINICAL FACT SHEET</span>
            <h2>DermaAI Dermoscopy Triage Support</h2>
            <p>Intended use, high-risk alert criteria, supported lesion categories, and clinical limitations.</p>
          </div>
          <div className={`ws-model-version${data.bundle_available ? " ready" : " unavailable"}`}>
            <BookOpen size={20} />
            <span>
              <strong>{modeLabel}</strong>
              <small>{data.bundle_available ? "Ready for clinical triage" : "Currently unavailable"}</small>
            </span>
          </div>
        </header>

        <div className="ws-model-card-content">
          <div className="ws-model-overview-top">
            <section className="ws-model-card-section">
              <h3><ShieldAlert size={19} /> How Triage Alerts Work</h3>
              <p>
                DermaAI ranks seven dermoscopic lesion categories and checks three high-risk diagnoses against dedicated sensitivity cutoffs—flagging potential malignancies even when a benign category ranks first.
              </p>
              <dl className="ws-model-facts">
                <div><dt>Intended setting</dt><dd>Research &amp; clinician dermoscopy review</dd></div>
                <div><dt>Inconclusive cutoff</dt><dd>Leading score below {formatPercent(bundle.global_confidence_threshold)} requires direct exam</dd></div>
                {Object.entries(thresholds).map(([code, val]) => (
                  <div key={code}>
                    <dt>{clinicalBarLabels[code] ?? code.toUpperCase()} alert</dt>
                    <dd>Triggers at &ge; {formatPercent(val)} likelihood</dd>
                  </div>
                ))}
                <div><dt>Case storage</dt><dd>Opt-in consent only &middot; 90-day automatic expiry</dd></div>
              </dl>
            </section>

            <section className="ws-model-card-section">
              <h3><BookOpen size={19} /> Supported Dermoscopic Categories <small>(7 Classes)</small></h3>
              <div className="ws-model-class-grid">
                {displayClassOrder.map((code) => (
                  <article key={code}>
                    <span className={`ws-class-monogram ws-class-${code}`}>{code.toUpperCase()}</span>
                    <span>
                      <strong>{clinicalName(code)}</strong>
                      <small>{["mel", "bcc", "akiec"].includes(code) ? "Independent high-risk alert category" : "Standard differential category"}</small>
                      <em>{typeof supports[code] === "number" ? `${supports[code].toLocaleString()} archive cases` : ""}</em>
                    </span>
                  </article>
                ))}
              </div>
            </section>
          </div>

          <section className="ws-model-card-section">
            <h3><ShieldAlert size={19} /> Clinical Limitations &amp; Contraindications</h3>
            <ul className="ws-model-limitations">
              <li><strong>Not a diagnostic device:</strong> Never use automated scores alone to rule out malignancy, defer biopsy, or delay specialist referral.</li>
              <li><strong>Limited to 7 HAM10000 diagnoses:</strong> Squamous cell carcinoma, Merkel cell carcinoma, amelanotic variants, infections, and inflammatory dermatoses are not separate output categories.</li>
              <li><strong>Close-up dermoscopy required:</strong> Wide-field clinical photographs, mucosal, nail/subungual, and heavily occluded lesions are outside the validated scope.</li>
              <li><strong>Population &amp; skin-tone representation:</strong> Validated on {evaluatedCount ? evaluatedCount.toLocaleString() : "10,015"} HAM10000 archive images collected primarily from fair-skinned clinic populations; performance across darker Fitzpatrick skin phototypes has not been established.</li>
              <li><strong>Device variability:</strong> Differences in dermatoscope polarization, immersion fluid, lighting, or magnification can shift model likelihoods.</li>
            </ul>
          </section>
        </div>
      </div>
    );
  }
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
  const isDoctor = user.role === "doctor";
  return <section id="case-details-panel" className="ws-case-detail">
    <header className="ws-case-detail-header"><div className="ws-case-detail-heading"><span className="workspace-eyebrow">CASE DETAILS</span><h3>{isDoctor ? clinicalName(record.predicted_class) : className(record.predicted_class)}</h3><span className="ws-case-id">Case ID: {isDoctor ? record.prediction_id.slice(0, 12) : record.prediction_id}</span><small>Assessed {new Date(record.created_at).toLocaleString()} {record.retention_expires_at ? ` · retained until ${new Date(record.retention_expires_at).toLocaleDateString()}` : ""}</small></div><div className="ws-case-detail-actions">{isDoctor && <><label className="ws-consent"><input type="checkbox" checked={deleteConfirmed} onChange={(event) => setDeleteConfirmed(event.target.checked)} /> Confirm deletion</label><button className="ws-danger-button" type="button" disabled={!deleteConfirmed || busy} onClick={onDelete}><Trash2 size={16} /> Delete case</button></>}</div></header>
    <div className={`ws-case-overview-grid${isDoctor ? " is-doctor" : ""}`}>
      <section className="ws-case-card ws-case-photo-card"><h4><FileImage size={17} /> Saved image</h4>{details.image_url ? <Image className="ws-case-image" src={details.image_url} alt="Saved dermoscopic case image" width={720} height={460} unoptimized /> : <p className="ws-muted">The image was not retained with this case.</p>}</section>
      {!isDoctor && (
        <section className="ws-case-card ws-case-telemetry"><h4><Activity size={17} /> Prediction &amp; telemetry</h4><dl><div><dt>Model</dt><dd>{record.model_version}</dd></div><div><dt>Configuration</dt><dd>{record.config_hash ?? "Unavailable"}</dd></div><div><dt>Quality gate</dt><dd><span className={record.quality_gate_passed ? "ws-case-good" : "ws-case-bad"}>{record.quality_gate_passed ? "Passed" : "Rejected"}</span>{record.blur_score !== null && ` (blur ${record.blur_score.toFixed(2)})`}</dd></div><div><dt>Latency</dt><dd>{record.latency_ms !== null ? `${record.latency_ms.toFixed(1)} ms` : "Unavailable"}</dd></div><div><dt>Risk flags</dt><dd>{record.risk_flags.length ? record.risk_flags.map((flag) => flag.toUpperCase()).join(", ") : "None"}</dd></div></dl></section>
      )}
      <section className="ws-case-card ws-case-probabilities"><h4><ChartNoAxesCombined size={17} /> {isDoctor ? <>Differential likelihoods <small>(7 categories)</small></> : <>Class probabilities <small>(calibrated)</small></>}</h4>{probabilityEntries.map(([label, value]) => <div className={`ws-probability${isDoctor ? " is-clinical" : ""}`} key={label}><span>{isDoctor ? (clinicalBarLabels[label] ?? label.toUpperCase()) : label.toUpperCase()}</span><div><i style={{ width: `${Math.max(0, Math.min(100, value * 100))}%` }} /></div><strong>{formatPercent(value)}</strong></div>)}</section>
      <aside className="ws-case-status-cards">
        <div><span>{isDoctor ? "Estimated likelihood" : "Calibrated confidence"}</span><strong>{formatPercent(record.confidence)}</strong></div>
        <div className={record.risk_flags.length ? "risk" : "safe"}><span>{isDoctor ? "High-risk alert" : "Risk flag"}</span><strong>{record.risk_flags.length ? record.risk_flags.map((flag) => (isDoctor ? (clinicalBarLabels[flag] ?? flag.toUpperCase()) : flag.toUpperCase())).join(", ") : "None"}</strong></div>
        <div className={record.inconclusive ? "risk" : "safe"}><span>{isDoctor ? "Assessment status" : "Inconclusive status"}</span><strong>{isDoctor ? (record.inconclusive ? "Inconclusive" : "Standard") : (record.inconclusive ? "Inconclusive" : "Not inconclusive")}</strong></div>
      </aside>
    </div>
    <CopilotPanel
      predictionId={record.prediction_id}
      role={user.role}
      previewAsDoctor={false}
      onInsertClinicalDraft={isDoctor ? (draft) => setClinicalText(clinicalText.trim() ? `${clinicalText.trim()}\n\n${draft}` : draft) : undefined}
    />
    <SaliencyPanel saliency={caseSaliency} role={user.role} previewAsDoctor={false} />
    <div className={`ws-case-lower-grid${isDoctor ? " is-doctor" : ""}`}>
      <section className="ws-case-card ws-case-notes-card">
        <div className="ws-case-section-header">
          <span className="ws-case-section-icon"><FileImage size={18} /></span>
          <div>
            <span className="ws-workbench-kicker">CLINICAL OBSERVATIONS</span>
            <h4>Clinical Notes</h4>
          </div>
        </div>
        {notes.map((review, index) => (
          <div className="ws-note-entry" key={String(review.review_id ?? index)}>
            <p>{String(review.clinical_notes)}</p>
            <div className="ws-entry-meta">
              <span className="ws-actor-chip">@{String(review.author_username ?? (isDoctor ? user.username : "doctor"))}</span>
              <span>{String(review.created_at ?? "")}</span>
            </div>
          </div>
        ))}
        {notes.length === 0 && <p className="ws-muted">No clinical notes attached to this case yet.</p>}
        {isDoctor ? (
          <form className="ws-action-form" onSubmit={onNote}>
            <label htmlFor="append-clinical-note">Append a clinical note</label>
            <textarea id="append-clinical-note" rows={3} maxLength={4000} value={clinicalText} onChange={(event) => setClinicalText(event.target.value)} placeholder="Record clinical observations, dermoscopic structures, or biopsy plan…" required />
            <button className="ws-secondary-button" disabled={busy || !clinicalText.trim()}>Append note</button>
          </form>
        ) : (
          <div className="ws-adjudication-subblock">
            <div className="ws-case-section-header is-sub">
              <span className="ws-case-section-icon"><ChartNoAxesCombined size={18} /></span>
              <div>
                <span className="ws-workbench-kicker">REVIEWER VERDICTS</span>
                <h4>ML Adjudication History</h4>
              </div>
            </div>
            {reviewEntries.length === 0 && <p className="ws-muted">No ML review verdicts submitted for this case yet.</p>}
            {reviewEntries.map((review, index) => (
              <div className="ws-note-entry" key={String(review.review_id ?? index)}>
                <div className="ws-entry-topline">
                  <span className={`ws-status-badge status-${String(review.review_status)}`}>{String(review.review_status)}</span>
                  <code>Label: {String(review.reviewer_label ?? "unassigned").toUpperCase()}</code>
                </div>
                {Boolean(review.failure_mode_notes) && <p>{String(review.failure_mode_notes)}</p>}
                <div className="ws-entry-meta">
                  <span className="ws-actor-chip">@{String(review.author_username ?? "reviewer")}</span>
                  <span>Tags: {Array.isArray(review.failure_mode_tags) && review.failure_mode_tags.length ? review.failure_mode_tags.join(", ") : "none"}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
      {!isDoctor && (
        <section className="ws-case-card ws-case-audit-card">
          <div className="ws-case-section-header">
            <span className="ws-case-section-icon"><Activity size={18} /></span>
            <div>
              <span className="ws-workbench-kicker">IMMUTABLE EVENT LOG</span>
              <h4>Audit Trail</h4>
            </div>
          </div>
          {details.audit_events.length ? (
            <ol className="ws-case-audit-list">
              {details.audit_events.map((event, index) => (
                <li className="ws-audit-event" key={String(event.event_id ?? index)}>
                  <div className="ws-entry-topline">
                    <span className="ws-event-chip">{String(event.event_type)}</span>
                    <span className="ws-actor-chip">@{String(event.actor_username ?? event.actor_role ?? "system")}</span>
                    <span className="ws-event-time">{String(event.event_at)}</span>
                  </div>
                  <small>{JSON.stringify(event.details ?? {})}</small>
                </li>
              ))}
            </ol>
          ) : (
            <p className="ws-muted">No audit events recorded.</p>
          )}
        </section>
      )}
    </div>
    {user.role === "ml_reviewer" && <form className="ws-panel ws-action-form ws-review-form" onSubmit={onReview}>
      <header className="ws-review-form-header"><div><h3>Submit ML audit review</h3><p>Add an adjudication to this case. Your submission is appended to its audit trail.</p></div><span>REVIEWER AUDIT</span></header>
      <div className="ws-review-fields">
        <div className="ws-review-field">
          <span>Review verdict</span>
          <CustomSelect
            id="review-status"
            value={reviewStatus}
            onChange={setReviewStatus}
            options={[
              { value: "confirmed", label: "Confirmed", detail: "Prediction matches clinical/dermoscopic impression", tone: "success" },
              { value: "disagree", label: "Disagree", detail: "Prediction conflicts with reference assessment", tone: "danger" },
              { value: "uncertain", label: "Uncertain", detail: "Ambiguous morphology or borderline quality", tone: "warn" },
              { value: "excluded", label: "Excluded", detail: "Non-dermoscopic or unusable artifact" },
            ]}
          />
          <small>Choose how the current prediction should be recorded.</small>
        </div>
        <div className="ws-review-field">
          <span>Reference label</span>
          <CustomSelect
            id="review-label"
            value={reviewLabel}
            onChange={setReviewLabel}
            options={[
              { value: "", label: "Unassigned", badge: "Optional" },
              ...["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"].map((label) => ({
                value: label,
                label: classLabels[label],
                badge: label.toUpperCase(),
                tone: (["mel", "bcc", "akiec"].includes(label) ? "danger" : "default") as "danger" | "default",
              })),
              { value: "indeterminate", label: "Indeterminate", badge: "IND", tone: "warn" },
            ]}
          />
          <small>Optional ground-truth or adjudicated class.</small>
        </div>
      </div>
      <fieldset className="ws-tag-list"><legend>Failure mode and artifact tags <small>Select all that apply</small></legend><div className="ws-tag-options">{reviewTags.map((tag) => <label key={tag}><input type="checkbox" checked={failureTags.includes(tag)} onChange={() => toggleReviewTag(tag)} /><span>{tag.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase())}</span></label>)}</div></fieldset>
      <label className="ws-review-field ws-review-notes" htmlFor="review-notes"><span>Failure mode and calibration notes <small>Optional</small></span><textarea id="review-notes" rows={4} maxLength={4000} value={reviewNotes} onChange={(event) => setReviewNotes(event.target.value)} placeholder="Describe the observed failure mode, image artifact, or calibration concern..." /><small className="ws-review-character-count">{reviewNotes.length} / 4000 characters</small></label>
      <div className="ws-review-submit-row"><span>Review details are recorded in the case audit trail.</span><button className="button button-primary" disabled={busy}>{busy ? "Submitting review..." : "Submit review"} <ArrowRight size={16} /></button></div>
    </form>}
    {message && <p className="ws-saved-message" role="status">{message}</p>}
  </section>;
}


