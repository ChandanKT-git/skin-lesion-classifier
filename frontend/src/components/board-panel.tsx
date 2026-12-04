"use client";

import { useEffect, useRef, useState } from "react";
import { CircleAlert, GitCompareArrows, LoaderCircle, RefreshCw, ShieldAlert, Square } from "lucide-react";
import { AiRunState, useAiRun } from "@/hooks/use-ai-run";
import { workspaceJson } from "@/lib/workspace-api";

type Disagreement = {
  eligible: boolean;
  reasons: string[];
  js_divergence_bits: number | null;
  top1_agreement: boolean | null;
  branch_classes: Record<string, string>;
  experimental?: boolean;
};

type BoardAnalysis = {
  evidence_id?: string | null;
  result: {
    predicted_class: string;
    confidence: number;
    class_probabilities: Record<string, number>;
    risk_flags: string[];
  };
  disagreement?: Disagreement | null;
  ai_assistance?: {
    configured: boolean;
    consent: boolean;
    reason: string | null;
    run: AiRunState | null;
    disagreement?: Disagreement;
  } | null;
};

type Citation = {
  id: string;
  title: string;
  publisher: string;
  url: string;
  kind: string;
  section?: string;
  last_reviewed?: string | null;
};

type Advocate = {
  branch: string;
  stance: string;
  key_evidence: string[];
  uncertainties: string[];
  citations: Citation[];
};

type BoardOutput = {
  summary: string;
  key_disagreements: string[];
  supporting_evidence: string[];
  uncertainties: string[];
  recommended_clinician_review: string;
  citations: Citation[];
  trigger?: { reasons?: string[]; js_divergence_bits?: number | null; threshold_bits?: number };
  advocates?: Record<string, Advocate>;
  notice?: string;
};

const PHASES: { id: string; label: string }[] = [
  { id: "queued", label: "Queued" },
  { id: "retrieving", label: "Retrieving references" },
  { id: "advocates", label: "Branch advocates" },
  { id: "synthesizing", label: "Synthesizing memo" },
  { id: "validating", label: "Validating citations" },
  { id: "completed", label: "Complete" },
];

const reasonText: Record<string, string> = {
  agreement: "The two branches agree on the leading class and stay below the experimental divergence threshold.",
  top1_mismatch: "The two branches rank different classes first.",
  jsd_threshold: "The branch probability distributions diverge above the experimental threshold.",
  single_model_analysis: "The disagreement board requires the ensemble track with both branches.",
  invalid_branch_evidence: "Branch probability evidence was invalid, so no board was started.",
  consent_required: "Explicit consent is required before evidence or questions leave this server.",
  provider_unavailable: "AI assistance is not configured on this server. Classification is unaffected.",
  not_eligible: "This analysis did not meet the experimental disagreement trigger.",
  session_evidence_unavailable: "The temporary analysis session is no longer available.",
  ai_start_failed: "The AI run could not be started. Classification is unaffected.",
  run_already_active: "An AI run is already active for this analysis.",
  analysis_run_limit: "This analysis has reached its AI run limit.",
  global_capacity: "AI assistance is temporarily at capacity.",
};

function stringList(value: unknown): string[] {
  return Array.isArray(value) ? value.filter((item): item is string => typeof item === "string" && item.trim().length > 0) : [];
}

function citations(value: unknown): Citation[] {
  if (!Array.isArray(value)) return [];
  return value.filter((item): item is Citation => {
    if (!item || typeof item !== "object") return false;
    const entry = item as Record<string, unknown>;
    return typeof entry.id === "string" && typeof entry.title === "string" && typeof entry.url === "string";
  });
}

function advocates(value: unknown): Advocate[] {
  if (!value || typeof value !== "object") return [];
  return Object.values(value as Record<string, unknown>).filter((item): item is Advocate => {
    if (!item || typeof item !== "object") return false;
    const entry = item as Record<string, unknown>;
    return typeof entry.branch === "string" && typeof entry.stance === "string";
  });
}

function safeUrl(value: string) {
  return /^https:\/\/[^\s]+$/.test(value) ? value : null;
}

export function BoardPanel({
  analysis,
  aiConsent,
  onConsentChange,
}: {
  analysis: BoardAnalysis;
  aiConsent: boolean;
  onConsentChange: (value: boolean) => void;
}) {
  const initialRun = analysis.ai_assistance?.run ?? null;
  const { run, events, connection, track, cancel } = useAiRun(initialRun);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [cancelling, setCancelling] = useState(false);
  const trackedRun = useRef(initialRun?.run_id ?? "");

  useEffect(() => {
    if (initialRun?.run_id && initialRun.run_id !== trackedRun.current) {
      trackedRun.current = initialRun.run_id;
      track(initialRun);
    }
  }, [initialRun, track]);

  const disagreement = analysis.disagreement ?? analysis.ai_assistance?.disagreement ?? null;
  const configured = analysis.ai_assistance?.configured ?? false;
  const evidenceId = analysis.evidence_id ?? null;
  const active = run && !["completed", "failed", "cancelled", "expired"].includes(run.status);
  const output = (run?.output ?? null) as BoardOutput | null;
  const phaseEvents = events.filter((event) => event.event === "phase");
  const advocateEvents = events.filter((event) => event.event === "advocate");
  const completedPhases = new Set(phaseEvents.map((event) => String(event.data.phase ?? "")));
  if (output) completedPhases.add("completed");
  const currentPhase = run?.phase ?? "queued";

  async function startBoard() {
    if (!evidenceId) {
      setError("The temporary analysis session has expired. Analyze the image again.");
      return;
    }
    if (!aiConsent) {
      setError("Check the consent box before starting the board.");
      return;
    }
    setBusy(true);
    setError("");
    try {
      const response = await workspaceJson<{ run: AiRunState }>(`/api/analyses/${encodeURIComponent(evidenceId)}/board`, {
        method: "POST",
        headers: { "x-dermaai-ai-consent": "true" },
      });
      trackedRun.current = response.run.run_id;
      track(response.run);
    } catch (startError) {
      setError(startError instanceof Error ? startError.message : "The disagreement board could not be started.");
    } finally {
      setBusy(false);
    }
  }

  async function stopBoard() {
    if (!run) return;
    setCancelling(true);
    try {
      await cancel(run.run_id);
    } catch (cancelError) {
      setError(cancelError instanceof Error ? cancelError.message : "The run could not be cancelled.");
    } finally {
      setCancelling(false);
    }
  }

  const reason = analysis.ai_assistance?.reason ?? disagreement?.reasons?.[0] ?? null;
  const branchClasses = disagreement?.branch_classes ?? {};
  const jsd = disagreement?.js_divergence_bits;

  return (
    <section className="ws-panel ws-board-panel" aria-label="Experimental disagreement board">
      <header className="ws-workbench-header">
        <div className="ws-workbench-title-group">
          <span className="ws-workbench-icon"><GitCompareArrows size={19} /></span>
          <div>
            <span className="ws-workbench-kicker">EXPERIMENTAL · BRANCH REVIEW</span>
            <h3>Disagreement board</h3>
            <p>
              Compares the DINOv2-LoRA and ConvNeXt-Tiny branches when their class rankings differ or their
              probability distributions diverge. It never changes the classifier probabilities, risk flags, or review policy.
            </p>
          </div>
        </div>
        <span className="ws-saliency-badge">Research assistance</span>
      </header>

      <div className="ws-board-trigger">
        <div>
          <span className="ws-board-trigger-label">Branch comparison</span>
          <div className="ws-board-branch-row">
            {["vit", "cnn"].map((branch) => (
              <span className="ws-board-branch" key={branch}>
                <strong>{branch === "vit" ? "DINOv2-LoRA" : "ConvNeXt-Tiny"}</strong>
                <code>{(branchClasses[branch] ?? "unavailable").toUpperCase()}</code>
              </span>
            ))}
            <span className={`ws-board-verdict ${disagreement?.eligible ? "is-divergent" : "is-agreed"}`}>
              {disagreement?.eligible ? "Experimental trigger met" : "No trigger"}
            </span>
          </div>
        </div>
        <div className="ws-board-trigger-metrics">
          <div><span>JS divergence</span><strong>{typeof jsd === "number" ? `${jsd.toFixed(3)} bits` : "Unavailable"}</strong></div>
          <div><span>Experimental threshold</span><strong>&ge; 0.10 bits</strong></div>
          <div><span>Top-1 agreement</span><strong>{disagreement?.top1_agreement === true ? "Yes" : disagreement?.top1_agreement === false ? "No" : "Unavailable"}</strong></div>
        </div>
      </div>

      {disagreement && !disagreement.eligible && (
        <p className="ws-board-note">
          {reason && reasonText[reason] ? reasonText[reason] : "The branches did not meet the experimental disagreement trigger."}
        </p>
      )}

      {disagreement?.eligible && !configured && (
        <div className="ws-board-unavailable">
          <ShieldAlert size={18} />
          <span>
            <strong>AI assistance is unavailable.</strong> {reasonText.provider_unavailable}
          </span>
        </div>
      )}

      {disagreement?.eligible && configured && !run && (
        <div className="ws-board-consent">
          <label className="ws-ai-consent">
            <input type="checkbox" checked={aiConsent} onChange={(event) => onConsentChange(event.target.checked)} />
            <span>
              I consent to sending this analysis&apos;s evaluated crop, branch probabilities, attribution summary, and curated
              reference excerpts to Google Gemini for this run. Saved clinical notes and filenames are not sent.
            </span>
          </label>
          <div className="ws-board-actions">
            <button type="button" className="button button-primary" disabled={!aiConsent || busy || !evidenceId} onClick={() => void startBoard()}>
              {busy ? <><LoaderCircle className="ws-spin" size={16} /> Starting...</> : <>Start disagreement board</>}
            </button>
            <small>Consent applies to this analysis session and does not save the case.</small>
          </div>
          {!evidenceId && <p className="ws-board-error">The temporary analysis session expired. Analyze the image again to use the board.</p>}
        </div>
      )}

      {run && (
        <div className="ws-board-run">
          <div className="ws-board-run-head">
            <div>
              <span className={`ws-run-status is-${run.status}`}>{run.status}</span>
              <small>{connection === "live" ? "Live timeline" : connection === "reconnecting" ? "Reconnecting..." : `Run ${run.run_id.slice(0, 8)}`}</small>
            </div>
            {active && (
              <button type="button" className="ws-ghost-button" disabled={cancelling} onClick={() => void stopBoard()}>
                <Square size={13} /> {cancelling ? "Cancelling..." : "Cancel run"}
              </button>
            )}
          </div>

          {active && (
            <ol className="ws-board-timeline" aria-label="Board progress">
              {PHASES.filter((phase) => phase.id !== "completed").map((phase) => {
                const done = completedPhases.has(phase.id);
                const current = currentPhase === phase.id;
                return (
                  <li key={phase.id} className={done ? "is-done" : current ? "is-current" : ""}>
                    <span aria-hidden="true">{done ? "✓" : current ? "•" : ""}</span>
                    {phase.label}
                  </li>
                );
              })}
            </ol>
          )}

          {advocateEvents.map((event) => {
            const payload = (event.data.payload ?? {}) as Record<string, unknown>;
            const branch = String(event.data.branch ?? payload.branch ?? "");
            const list = stringList(payload.key_evidence);
            return (
              <article className="ws-advocate-card" key={`${event.id}-${branch}`}>
                <span className="ws-advocate-branch">{branch === "vit" ? "DINOv2-LoRA advocate" : "ConvNeXt-Tiny advocate"}</span>
                <p>{typeof payload.stance === "string" ? payload.stance : "Advocate response received."}</p>
                {list.length > 0 && <ul>{list.slice(0, 3).map((item) => <li key={item}>{item}</li>)}</ul>}
              </article>
            );
          })}

          {run.status === "failed" && (
            <div className="ws-board-error" role="alert">
              <CircleAlert size={17} />
              <span>
                <strong>The board did not complete.</strong>{" "}
                {reasonText[run.error ?? ""] ?? `Reason: ${run.error ?? "unknown"}. The classification result is unchanged.`}
              </span>
            </div>
          )}
          {run.status === "cancelled" && <p className="ws-board-note">This board run was cancelled. You can start another run for this analysis.</p>}
          {run.status === "expired" && <p className="ws-board-note">This run expired. Start a new analysis to continue.</p>}

          {output && (
            <div className="ws-board-memo">
              <div className="ws-board-memo-head">
                <div>
                  <span className="ws-board-trigger-label">Synthesized memo</span>
                  <h4>{run.kind === "board" ? "Where the branches diverge" : "Region review"}</h4>
                </div>
                <span className="ws-board-experimental">Experimental · not a diagnosis</span>
              </div>
              <p className="ws-board-summary">{output.summary}</p>
              <div className="ws-board-columns">
                <div>
                  <h5>Key disagreements</h5>
                  <ul>{stringList(output.key_disagreements).map((item) => <li key={item}>{item}</li>)}</ul>
                </div>
                <div>
                  <h5>Uncertainties</h5>
                  <ul>{stringList(output.uncertainties).map((item) => <li key={item}>{item}</li>)}</ul>
                </div>
              </div>
              {stringList(output.supporting_evidence).length > 0 && (
                <div>
                  <h5>Supporting evidence</h5>
                  <ul>{stringList(output.supporting_evidence).map((item) => <li key={item}>{item}</li>)}</ul>
                </div>
              )}
              <p className="ws-board-review">{output.recommended_clinician_review}</p>
              {citations(output.citations).length > 0 && (
                <div className="ws-board-citations">
                  <h5>Educational references</h5>
                  <ul>
                    {citations(output.citations).map((citation) => {
                      const href = safeUrl(citation.url);
                      return (
                        <li key={citation.id}>
                          {href ? <a href={href} target="_blank" rel="noreferrer noopener">{citation.title}</a> : <span>{citation.title}</span>}
                          <small>{citation.publisher}{citation.section ? ` · ${citation.section}` : ""}{citation.last_reviewed ? ` · reviewed ${citation.last_reviewed}` : ""}</small>
                        </li>
                      );
                    })}
                  </ul>
                  <p>DermNet educational material is not a formal clinical guideline and does not establish a diagnosis.</p>
                </div>
              )}
              {advocates(output.advocates).length > 0 && (
                <details className="ws-board-advocates">
                  <summary>Branch advocate arguments</summary>
                  {advocates(output.advocates).map((advocate) => (
                    <div key={advocate.branch}>
                      <strong>{advocate.branch === "vit" ? "DINOv2-LoRA" : "ConvNeXt-Tiny"}</strong>
                      <p>{advocate.stance}</p>
                    </div>
                  ))}
                </details>
              )}
              <p className="ws-board-disclaimer">{output.notice ?? "Experimental research assistance. Not a diagnosis; clinician review is required."}</p>
            </div>
          )}

          {active && connection === "reconnecting" && (
            <button type="button" className="ws-ghost-button" onClick={() => run && track(run)}>
              <RefreshCw size={13} /> Reconnect
            </button>
          )}
          {error && <p className="ws-board-error">{error}</p>}
        </div>
      )}
    </section>
  );
}
