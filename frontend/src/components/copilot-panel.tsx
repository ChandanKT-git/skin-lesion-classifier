"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  Bot,
  Check,
  ClipboardPlus,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";

type Role = "doctor" | "ml_reviewer";
type UrgencyTier =
  | "urgent_dermatology_referral"
  | "clinician_evaluation_required"
  | "routine_dermatology_review";

export type CopilotMeta = {
  enabled: boolean;
  auto_trigger: boolean;
  stream_enabled: boolean;
  vlm_configured: boolean;
  provider: string;
  model_name: string;
};

export type CopilotReport = {
  report_id: string;
  persona: Role;
  predicted_class: string;
  confidence: number;
  is_inconclusive: boolean;
  risk_flags: string[];
  branch_conflict_detected: boolean;
  js_divergence_bits: number | null;
  structured: {
    urgency_tier: UrgencyTier;
    headline: string;
    abcde_observations: {
      asymmetry: string;
      border: string;
      color: string;
      diameter_or_structures: string;
      evolution_context: string;
    };
    differential_synthesis: {
      class_code: string;
      rationale: string;
      supporting_evidence: string;
    }[];
    spatial_grounding_summary: string;
    rag_evidence_summary: string;
    reviewer_conflict_brief: string | null;
    clinician_note_draft: string | null;
    safety_caveats: string[];
  };
  policy_verification: {
    passed: boolean;
    violations: string[];
    remediations_applied: string[];
    verifier_version: string;
  };
  telemetry: {
    provider: string;
    model_name: string;
    generation_mode: "vlm" | "deterministic_fallback";
    prompt_version: string;
    latency_ms: number;
    retries_used: number;
    input_tokens?: number | null;
    output_tokens?: number | null;
  };
  created_at: string;
};

const URGENCY_LABELS: Record<UrgencyTier, { label: string; tone: "danger" | "warn" | "safe" }> = {
  urgent_dermatology_referral: { label: "Urgent Dermatology Referral", tone: "danger" },
  clinician_evaluation_required: { label: "Clinician Evaluation Required", tone: "warn" },
  routine_dermatology_review: { label: "Routine Dermatology Review", tone: "safe" },
};

const STAGE_LABELS: Record<string, string> = {
  building_context: "Ground-truth context",
  calling_vlm: "Multimodal synthesis",
  verifying_policy: "Policy verifier",
};

const DOCTOR_STAGE_LABELS: Record<string, string> = {
  building_context: "Gathering case findings",
  calling_vlm: "Drafting clinical summary",
  verifying_policy: "Running safety checks",
};

const CLASS_CLINICAL_NAMES: Record<string, string> = {
  akiec: "Actinic keratosis / intraepithelial carcinoma",
  bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis-like lesion",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic nevus",
  vasc: "Vascular lesion",
};

export function CopilotPanel({
  analysisId,
  predictionId,
  role,
  previewAsDoctor,
  copilotMeta,
  clinicalNote,
  onInsertClinicalDraft,
}: {
  analysisId?: string | null;
  predictionId?: string | null;
  role: Role;
  previewAsDoctor: boolean;
  copilotMeta?: CopilotMeta | null;
  clinicalNote?: string;
  onInsertClinicalDraft?: (draft: string) => void;
}) {
  const effectivePersona: Role = role === "doctor" || previewAsDoctor ? "doctor" : "ml_reviewer";
  const isReviewer = effectivePersona === "ml_reviewer";
  const targetKey = `${analysisId ?? ""}:${predictionId ?? ""}:${effectivePersona}`;

  const [reportState, setReportState] = useState<{ key: string; report: CopilotReport } | null>(null);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [streamState, setStreamState] = useState<{
    key: string;
    stageText: string;
    activeStage: string;
    streamedHeadline: string;
  }>({ key: "", stageText: "", activeStage: "", streamedHeadline: "" });
  const [errorState, setErrorState] = useState<{ key: string; message: string } | null>(null);
  const [draftCopiedKey, setDraftCopiedKey] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const lastAutoKeyRef = useRef<string>("");

  const report = reportState?.key === targetKey ? reportState.report : null;
  const busy = busyKey === targetKey;
  const stageText = streamState.key === targetKey ? streamState.stageText : "";
  const activeStage = streamState.key === targetKey ? streamState.activeStage : "";
  const streamedHeadline = streamState.key === targetKey ? streamState.streamedHeadline : "";
  const error = errorState?.key === targetKey ? errorState.message : "";
  const draftCopied = draftCopiedKey === targetKey;

  const runCopilotStream = useCallback(async () => {
    if (!analysisId && !predictionId) return;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    const runKey = targetKey;

    setBusyKey(runKey);
    setErrorState(null);
    setStreamState({
      key: runKey,
      stageText: isReviewer ? "Initializing policy-grounded copilot..." : "Preparing clinical triage summary...",
      activeStage: "building_context",
      streamedHeadline: "",
    });
    setDraftCopiedKey(null);

    try {
      const response = await fetch("/api/copilot/stream", {
        method: "POST",
        headers: { "content-type": "application/json" },
        cache: "no-store",
        signal: controller.signal,
        body: JSON.stringify({
          analysis_id: analysisId ?? null,
          prediction_id: analysisId ? null : predictionId ?? null,
          persona: effectivePersona,
          clinical_note_override: role === "doctor" && clinicalNote?.trim() ? clinicalNote.trim() : null,
        }),
      });

      if (!response.ok || !response.body) {
        const text = await response.text().catch(() => "");
        let detail = "Copilot synthesis could not be completed.";
        try {
          const parsed = JSON.parse(text) as { detail?: string };
          if (parsed.detail) detail = parsed.detail;
        } catch {
          // ignore
        }
        throw new Error(detail);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";

        for (const frame of frames) {
          const lines = frame.split("\n");
          let dataLine = "";
          for (const line of lines) {
            if (line.startsWith("data:")) {
              dataLine += line.slice(5).trim();
            }
          }
          if (!dataLine) continue;
          try {
            const payload = JSON.parse(dataLine) as {
              event: "stage" | "delta" | "complete" | "error";
              stage?: string;
              message?: string;
              delta?: string;
              report?: CopilotReport;
            };
            if (payload.event === "stage") {
              setStreamState((prev) => ({
                key: runKey,
                stageText: payload.message ?? (prev.key === runKey ? prev.stageText : ""),
                activeStage: payload.stage ?? (prev.key === runKey ? prev.activeStage : ""),
                streamedHeadline: prev.key === runKey ? prev.streamedHeadline : "",
              }));
            } else if (payload.event === "delta" && payload.delta) {
              const delta = payload.delta;
              setStreamState((prev) => ({
                key: runKey,
                stageText: prev.key === runKey ? prev.stageText : "",
                activeStage: prev.key === runKey ? prev.activeStage : "",
                streamedHeadline: (prev.key === runKey ? prev.streamedHeadline : "") + delta,
              }));
            } else if (payload.event === "complete" && payload.report) {
              setReportState({ key: runKey, report: payload.report });
              setStreamState({ key: runKey, stageText: "", activeStage: "", streamedHeadline: "" });
            } else if (payload.event === "error") {
              throw new Error(payload.message || "Copilot stream failed.");
            }
          } catch (innerErr) {
            if (innerErr instanceof SyntaxError) continue;
            throw innerErr;
          }
        }
      }
    } catch (err) {
      if ((err as { name?: string })?.name === "AbortError") return;
      setErrorState({
        key: runKey,
        message: err instanceof Error ? err.message : "Copilot synthesis failed.",
      });
    } finally {
      if (!controller.signal.aborted) {
        setBusyKey((prev) => (prev === runKey ? null : prev));
      }
    }
  }, [analysisId, predictionId, effectivePersona, isReviewer, role, clinicalNote, targetKey]);

  // Load saved copilot report when viewing a persisted case
  useEffect(() => {
    abortRef.current?.abort();
    if (predictionId && !analysisId) {
      const controller = new AbortController();
      const loadKey = targetKey;
      fetch(
        `/api/cases/${encodeURIComponent(predictionId)}/copilot?persona=${encodeURIComponent(effectivePersona)}`,
        { cache: "no-store", signal: controller.signal },
      )
        .then((res) => (res.ok ? res.json() : null))
        .then((data: { report?: CopilotReport | null } | null) => {
          if (!controller.signal.aborted && data?.report) {
            setReportState({ key: loadKey, report: data.report });
          }
        })
        .catch(() => {});
      return () => controller.abort();
    }
    return undefined;
  }, [targetKey, analysisId, predictionId, effectivePersona]);

  // Auto-stream asynchronously when enabled and external VLM is configured
  useEffect(() => {
    if (!analysisId) return;
    if (!copilotMeta?.enabled || !copilotMeta?.auto_trigger || !copilotMeta?.vlm_configured) return;
    if (lastAutoKeyRef.current === targetKey) return;
    lastAutoKeyRef.current = targetKey;
    const timer = setTimeout(() => {
      void runCopilotStream();
    }, 0);
    return () => clearTimeout(timer);
  }, [analysisId, targetKey, copilotMeta, runCopilotStream]);

  if (copilotMeta && !copilotMeta.enabled) return null;
  if (!analysisId && !predictionId) return null;

  const urgencyInfo = report
    ? URGENCY_LABELS[report.structured.urgency_tier] ?? URGENCY_LABELS.clinician_evaluation_required
    : null;

  return (
    <section className="ws-panel ws-copilot" aria-label="Policy-Grounded Multimodal Copilot">
      <header className="ws-workbench-header">
        <div className="ws-workbench-title-group">
          <span className="ws-workbench-icon">
            <Bot size={19} />
          </span>
          <div>
            <span className="ws-workbench-kicker">
              {isReviewer
                ? "POLICY-GROUNDED COPILOT · ARCHITECTURAL & GUARDRAIL BRIEF"
                : "CLINICAL DECISION SUPPORT"}
            </span>
            <h3>
              {isReviewer
                ? "Multimodal Triage Synthesis & ViT / CNN Conflict Briefing"
                : "Structured Triage & ABCDE Summary"}
            </h3>
            <p>
              {isReviewer
                ? "Fuses calibrated probabilities, DecisionPolicy thresholds, Grad-CAM spatial metrics, and Visual RAG counterfactuals under a deterministic 0%-contradiction verifier."
                : "Combines lesion appearance, high-risk alert checks, and similar confirmed archive cases into a safety-checked summary and clinical note draft."}
            </p>
          </div>
        </div>
        <div className="ws-copilot-actions">
          {report && (
            <span className={`ws-copilot-verified${report.policy_verification.passed ? " is-pass" : " is-warn"}`}>
              <ShieldCheck size={14} />
              {isReviewer ? (
                <>
                  Policy Verified &middot;{" "}
                  {report.telemetry.generation_mode === "vlm"
                    ? `${report.telemetry.provider.toUpperCase()} (${report.telemetry.model_name})`
                    : "Deterministic Policy"}
                </>
              ) : (
                report.telemetry.generation_mode === "vlm"
                  ? "Safety Rules Verified · Visual AI"
                  : "Safety Rules Verified · Standard Summary"
              )}
            </span>
          )}
          <button
            type="button"
            className="ws-secondary-button ws-copilot-trigger"
            disabled={busy}
            onClick={() => void runCopilotStream()}
          >
            {busy ? (
              <>
                <Activity size={15} /> {isReviewer ? "Synthesizing…" : "Preparing…"}
              </>
            ) : report ? (
              <>
                <RefreshCw size={15} /> {isReviewer ? "Regenerate brief" : "Refresh summary"}
              </>
            ) : (
              <>
                <Sparkles size={15} /> {isReviewer ? "Generate copilot brief" : "Generate clinical summary"}
              </>
            )}
          </button>
        </div>
      </header>

      {busy && (
        <div className="ws-copilot-stream-status" role="status" aria-live="polite">
          <div className="ws-copilot-stages">
            {(["building_context", "calling_vlm", "verifying_policy"] as const).map((step) => (
              <span
                key={step}
                className={`ws-copilot-stage-pill${activeStage === step ? " is-active" : ""}`}
              >
                {(isReviewer ? STAGE_LABELS : DOCTOR_STAGE_LABELS)[step]}
              </span>
            ))}
          </div>
          <p>{stageText}</p>
          {streamedHeadline && <blockquote className="ws-copilot-stream-preview">{streamedHeadline}</blockquote>}
        </div>
      )}

      {error && (
        <p className="workspace-file-error" role="alert">
          {error}
        </p>
      )}

      {!report && !busy && !error && (
        <div className="ws-copilot-prompt-box">
          <div>
            <strong>
              {isReviewer
                ? copilotMeta?.vlm_configured
                  ? `Ready via ${copilotMeta.provider.toUpperCase()} (${copilotMeta.model_name})`
                  : "Ready in Zero-Key Deterministic Policy Mode"
                : "Clinical Triage Summary Ready"}
            </strong>
            <span>
              {isReviewer
                ? copilotMeta?.vlm_configured
                  ? "Click Generate copilot brief to stream a policy-verified multimodal synthesis."
                  : "No external VLM API key is configured; click Generate copilot brief for an instant deterministic ABCDE & evidence synthesis, or configure GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY."
                : "Generate a structured ABCDE checklist, differential considerations, and a clinical note draft for this case."}
            </span>
          </div>
          <button type="button" className="button button-primary" onClick={() => void runCopilotStream()}>
            <Sparkles size={16} /> {isReviewer ? "Generate brief" : "Generate summary"}
          </button>
        </div>
      )}

      {report && (
        <div className="ws-copilot-body">
          <div className={`ws-copilot-headline-card is-${urgencyInfo?.tone ?? "warn"}`}>
            <div className="ws-copilot-headline-top">
              <span className={`ws-copilot-urgency-badge is-${urgencyInfo?.tone ?? "warn"}`}>
                <ShieldAlert size={14} /> {urgencyInfo?.label}
              </span>
              {isReviewer && (
                <span className="ws-copilot-meta-chip">
                  {report.telemetry.latency_ms.toFixed(0)} ms &middot; {report.telemetry.prompt_version}
                </span>
              )}
            </div>
            <p className="ws-copilot-headline-text">{report.structured.headline}</p>
          </div>

          {isReviewer && (report.structured.reviewer_conflict_brief || report.branch_conflict_detected) && (
            <div className={`ws-copilot-conflict-card${report.branch_conflict_detected ? " has-conflict" : ""}`}>
              <div className="ws-copilot-subhead">
                <span>
                  {report.branch_conflict_detected
                    ? "ARCHITECTURAL CONFLICT DETECTED (ViT vs. CNN)"
                    : "ARCHITECTURAL ALIGNMENT SUMMARY"}
                </span>
                {typeof report.js_divergence_bits === "number" && (
                  <code>JS divergence: {report.js_divergence_bits.toFixed(4)} bits</code>
                )}
              </div>
              <p>{report.structured.reviewer_conflict_brief}</p>
            </div>
          )}

          {!isReviewer && report.structured.clinician_note_draft && onInsertClinicalDraft && (
            <div className="ws-copilot-draft-bar">
              <div>
                <strong>Draft Clinical Note</strong>
                <p>{report.structured.clinician_note_draft}</p>
              </div>
              <button
                type="button"
                className="ws-secondary-button"
                onClick={() => {
                  onInsertClinicalDraft(report.structured.clinician_note_draft || "");
                  setDraftCopiedKey(targetKey);
                }}
              >
                {draftCopied ? (
                  <>
                    <Check size={15} /> Inserted into note
                  </>
                ) : (
                  <>
                    <ClipboardPlus size={15} /> Insert into clinical note
                  </>
                )}
              </button>
            </div>
          )}

          <div className={`ws-copilot-grid${!isReviewer && report.telemetry.generation_mode !== "vlm" ? " is-single" : ""}`}>
            {(isReviewer || report.telemetry.generation_mode === "vlm") && (
              <section className="ws-copilot-subpanel">
                <h4>ABCDE Dermoscopic Observations</h4>
                <dl className="ws-copilot-abcde">
                  <div>
                    <dt>A &middot; Asymmetry</dt>
                    <dd>{report.structured.abcde_observations.asymmetry}</dd>
                  </div>
                  <div>
                    <dt>B &middot; Border</dt>
                    <dd>{report.structured.abcde_observations.border}</dd>
                  </div>
                  <div>
                    <dt>C &middot; Color</dt>
                    <dd>{report.structured.abcde_observations.color}</dd>
                  </div>
                  <div>
                    <dt>D &middot; Structures &amp; Scale</dt>
                    <dd>{report.structured.abcde_observations.diameter_or_structures}</dd>
                  </div>
                  <div>
                    <dt>E &middot; Evolution &amp; History</dt>
                    <dd>{report.structured.abcde_observations.evolution_context}</dd>
                  </div>
                </dl>
              </section>
            )}

            <section className="ws-copilot-subpanel">
              <h4>{isReviewer ? "Differential & Evidence Grounding" : "Differential Considerations"}</h4>
              <ul className="ws-copilot-differentials">
                {report.structured.differential_synthesis.map((item) => (
                  <li key={item.class_code}>
                    <div className="ws-copilot-diff-head">
                      <code>{isReviewer ? item.class_code.toUpperCase() : (CLASS_CLINICAL_NAMES[item.class_code] ?? item.class_code.toUpperCase())}</code>
                      <span>{item.supporting_evidence}</span>
                    </div>
                    <p>{item.rationale}</p>
                  </li>
                ))}
              </ul>
              {isReviewer && (
                <div className="ws-copilot-grounding-notes">
                  <div>
                    <strong>Spatial Focus Grounding</strong>
                    <p>{report.structured.spatial_grounding_summary}</p>
                  </div>
                  <div>
                    <strong>Visual RAG Atlas Grounding</strong>
                    <p>{report.structured.rag_evidence_summary}</p>
                  </div>
                </div>
              )}
            </section>
          </div>

          <footer className="ws-copilot-footer">
            <ul>
              {report.structured.safety_caveats.map((caveat, idx) => (
                <li key={idx}>{caveat}</li>
              ))}
            </ul>
            {isReviewer && report.policy_verification.remediations_applied.length > 0 && (
              <p className="ws-copilot-remediation">
                Guardrail remediations: {report.policy_verification.remediations_applied.join("; ")}
              </p>
            )}
          </footer>
        </div>
      )}
    </section>
  );
}
