"use client";

import { PointerEvent, useMemo, useRef, useState } from "react";
import { CircleAlert, Crosshair, LoaderCircle, Maximize2, Minus, Move, Plus, RotateCcw, ScanSearch, Square, Sparkles } from "lucide-react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import { AiRunState, useAiRun } from "@/hooks/use-ai-run";
import { workspaceJson } from "@/lib/workspace-api";

type SaliencyMap = {
  target_class: string;
  target_probability: number;
  role_label: string;
  focus_area_ratio: number;
  peak_xy: { x: number; y: number };
  spatial_cosine_similarity: number | null;
  hotspot_iou: number | null;
  fused_overlay_url: string;
  fused_heatmap_url?: string | null;
  vit_heatmap_url?: string | null;
  cnn_heatmap_url?: string | null;
};

type SaliencyPayload = {
  available: boolean;
  reason?: string;
  method?: string;
  is_ensemble?: boolean;
  frame?: { id?: string | null; width: number; height: number };
  crop_image_url?: string;
  primary?: SaliencyMap;
  secondary?: SaliencyMap | null;
};

type Rect = { x0: number; y0: number; x1: number; y1: number };
type Branch = "fused" | "vit" | "cnn";
type Mode = "inspect" | "pan" | "select";

type RegionStats = {
  class: string;
  branch: Branch;
  rect: Rect;
  frame: { width: number; height: number };
  mean_activation: number;
  max_activation: number;
  activation_mass: number;
  area_ratio: number;
  note?: string;
};

type Citation = { id: string; title: string; url: string; publisher: string; section?: string };
type RegionOutput = {
  observation: string;
  possible_interpretations: string[];
  limitations: string[];
  citations: Citation[];
  notice?: string;
};

const BRANCH_LABELS: Record<Branch, string> = { fused: "Fused", vit: "DINOv2 ViT", cnn: "ConvNeXt" };

const CLASS_NAMES: Record<string, string> = {
  akiec: "Actinic keratosis",
  bcc: "Basal cell carcinoma",
  bkl: "Benign keratosis",
  df: "Dermatofibroma",
  mel: "Melanoma",
  nv: "Melanocytic nevus",
  vasc: "Vascular lesion",
};

function clamp(value: number, low = 0, high = 1) {
  return Math.max(low, Math.min(high, value));
}

function normalizeRect(start: { x: number; y: number }, end: { x: number; y: number }): Rect {
  return {
    x0: clamp(Math.min(start.x, end.x)),
    y0: clamp(Math.min(start.y, end.y)),
    x1: clamp(Math.max(start.x, end.x)),
    y1: clamp(Math.max(start.y, end.y)),
  };
}

function validRect(rect: Rect | null, minSpan: number) {
  return !!rect && rect.x1 - rect.x0 >= minSpan && rect.y1 - rect.y0 >= minSpan;
}

function percentage(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : "—";
}

function safeUrl(value: string) {
  return /^https:\/\/[^\s]+$/.test(value) ? value : null;
}

export function DermoscopyViewer({
  saliency,
  evidenceId,
  aiConsent,
  onConsentChange,
  role = "ml_reviewer",
  previewAsDoctor = false,
}: {
  saliency?: SaliencyPayload | null;
  evidenceId?: string | null;
  aiConsent: boolean;
  onConsentChange: (value: boolean) => void;
  role?: "doctor" | "ml_reviewer";
  previewAsDoctor?: boolean;
}) {
  const isReviewer = role === "ml_reviewer" && !previewAsDoctor;
  const [slot, setSlot] = useState<"primary" | "secondary">("primary");
  const [branch, setBranch] = useState<Branch>("fused");
  const [opacity, setOpacity] = useState(55);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [mode, setMode] = useState<Mode>("inspect");
  const [roi, setRoi] = useState<Rect | null>(null);
  const [stats, setStats] = useState<RegionStats | null>(null);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [consentPrompt, setConsentPrompt] = useState("");
  const { run, connection, track, cancel } = useAiRun();
  const stageRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{
    mode: "pan" | "select";
    startX: number;
    startY: number;
    panX: number;
    panY: number;
    startNorm: { x: number; y: number };
  } | null>(null);

  const activeMap = slot === "secondary" && saliency?.secondary ? saliency.secondary : saliency?.primary;
  const frameWidth = saliency?.frame?.width ?? 224;
  const minSpan = 8 / Math.max(1, frameWidth);
  const branchSources: Record<Branch, string | null | undefined> = {
    fused: activeMap?.fused_heatmap_url ?? activeMap?.fused_overlay_url,
    vit: activeMap?.vit_heatmap_url,
    cnn: activeMap?.cnn_heatmap_url,
  };
  const resolvedBranch: Branch = branchSources[branch] ? branch : "fused";
  const heatUrl = branchSources[resolvedBranch] ?? branchSources.fused;

  const rectStyle = useMemo(() => (roi ? {
    left: `${roi.x0 * 100}%`,
    top: `${roi.y0 * 100}%`,
    width: `${(roi.x1 - roi.x0) * 100}%`,
    height: `${(roi.y1 - roi.y0) * 100}%`,
  } : undefined), [roi]);

  if (!saliency || !saliency.available || !saliency.primary || !saliency.crop_image_url) return null;

  function updateRoi(next: Rect | null) {
    setRoi(next);
    setStats(null);
    setError("");
    setConsentPrompt("");
  }

  function resetView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  function zoomBy(delta: number) {
    setZoom((value) => clamp(Number((value + delta).toFixed(2)), 1, 4));
  }

  function normalizedPoint(event: PointerEvent<HTMLDivElement>) {
    const rect = stageRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
    return {
      x: clamp((event.clientX - rect.left) / rect.width),
      y: clamp((event.clientY - rect.top) / rect.height),
    };
  }

  function pointerDown(event: PointerEvent<HTMLDivElement>) {
    if (mode === "inspect") return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = normalizedPoint(event);
    if (mode === "pan") {
      dragRef.current = { mode, startX: event.clientX, startY: event.clientY, panX: pan.x, panY: pan.y, startNorm: point };
    } else {
      dragRef.current = { mode, startX: event.clientX, startY: event.clientY, panX: pan.x, panY: pan.y, startNorm: point };
      updateRoi({ x0: point.x, y0: point.y, x1: point.x, y1: point.y });
    }
  }

  function pointerMove(event: PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current;
    if (!drag) return;
    if (drag.mode === "pan") {
      setPan({ x: drag.panX + (event.clientX - drag.startX), y: drag.panY + (event.clientY - drag.startY) });
    } else {
      updateRoi(normalizeRect(drag.startNorm, normalizedPoint(event)));
    }
  }

  function pointerUp() {
    const drag = dragRef.current;
    dragRef.current = null;
    if (drag?.mode === "select" && roi && !validRect(roi, minSpan)) {
      updateRoi(null);
    }
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      setMode("inspect");
      updateRoi(null);
    } else if (event.key === "+" || event.key === "=") {
      event.preventDefault();
      zoomBy(0.25);
    } else if (event.key === "-") {
      event.preventDefault();
      zoomBy(-0.25);
    } else if (event.key === "0") {
      resetView();
    }
  }

  function editRoi(key: keyof Rect, value: string) {
    if (!roi) return;
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) return;
    updateRoi({ ...roi, [key]: clamp(parsed) });
  }

  async function postRegion(withConsent: boolean) {
    if (!evidenceId) {
      setError("The temporary analysis session expired. Analyze the image again to select a region.");
      return null;
    }
    if (!roi || !validRect(roi, minSpan)) {
      setError(`Select a region of at least 8 by 8 pixels in the ${frameWidth}px model frame.`);
      return null;
    }
    const effectiveBranch: Branch = isReviewer ? resolvedBranch : "fused";
    const response = await workspaceJson<{ region: RegionStats; run: AiRunState | null; reason: string | null }>(
      `/api/analyses/${encodeURIComponent(evidenceId)}/regions`,
      {
        method: "POST",
        headers: {
          "content-type": "application/json",
          ...(withConsent ? { "x-dermaai-ai-consent": "true" } : {}),
        },
        body: JSON.stringify({
          class_key: slot,
          branch: effectiveBranch,
          x0: roi.x0,
          y0: roi.y0,
          x1: roi.x1,
          y1: roi.y1,
          question: question.trim() || "Describe the highlighted region.",
        }),
      },
    );
    setStats(response.region);
    return response;
  }

  async function measureRegion() {
    setBusy(true);
    setError("");
    setConsentPrompt("");
    try {
      const response = await postRegion(false);
      if (response?.reason === "consent_required") {
        setConsentPrompt("Region statistics were computed locally. Sending the question to the copilot requires explicit consent.");
      }
    } catch (measureError) {
      setError(measureError instanceof Error ? measureError.message : "Region statistics could not be computed.");
    } finally {
      setBusy(false);
    }
  }

  async function askCopilot() {
    if (!aiConsent) {
      setError("Check the AI consent box before sending this region and question.");
      return;
    }
    setBusy(true);
    setError("");
    setConsentPrompt("");
    try {
      const response = await postRegion(true);
      if (!response) return;
      if (response.run) {
        track(response.run);
      } else if (response.reason) {
        setError(response.reason === "provider_unavailable"
          ? "The region copilot is not configured on this server. Local activation statistics are still available."
          : "The copilot could not be started.");
      }
    } catch (regionError) {
      setError(regionError instanceof Error ? regionError.message : "The region copilot could not be started.");
    } finally {
      setBusy(false);
    }
  }

  async function stopCopilot() {
    if (!run) return;
    try {
      await cancel(run.run_id);
    } catch (cancelError) {
      setError(cancelError instanceof Error ? cancelError.message : "The copilot run could not be cancelled.");
    }
  }

  const regionOutput = run?.status === "completed" ? (run.output as unknown as RegionOutput) : null;
  const active = run ? !["completed", "failed", "cancelled", "expired"].includes(run.status) : false;

  return (
    <section className="ws-panel dv-shell" aria-label="Interactive dermoscopy canvas">
      <header className="ws-workbench-header">
        <div className="ws-workbench-title-group">
          <span className="ws-workbench-icon"><ScanSearch size={19} /></span>
          <div>
            <span className="ws-workbench-kicker">{isReviewer ? "INTERACTIVE CANVAS · ATTRIBUTION VIEWER" : "IMAGE FOCUS VIEWER"}</span>
            <h3>{isReviewer ? "Dermoscopy focus viewer" : "Dermoscopy & Focus Overlay"}</h3>
            <p>
              {isReviewer
                ? "Inspect static heatmaps on the exact 224 × 224 crop evaluated by the model. Display controls and region selection never alter inference, quality checks, or transmitted evidence."
                : "Zoom, adjust brightness or contrast, and fade the focus overlay to inspect lesion structures. Select Region mode to ask about a specific area."}
            </p>
          </div>
        </div>
        <span className="ws-saliency-badge">
          {isReviewer ? (saliency.frame?.id ? "Frame verified" : "Attribution") : "Not a lesion border"}
        </span>
      </header>

      <div className="dv-toolbar">
        <div className="dv-group">
          <span className="dv-label">{isReviewer ? "Class" : "Focus"}</span>
          <div className="dv-segment">
            <button type="button" className={slot === "primary" ? "is-active" : ""} onClick={() => { setSlot("primary"); updateRoi(roi); }}>
              {isReviewer ? saliency.primary.target_class.toUpperCase() : (CLASS_NAMES[saliency.primary.target_class] ?? saliency.primary.target_class.toUpperCase())} · {percentage(saliency.primary.target_probability)}
            </button>
            {saliency.secondary && (
              <button type="button" className={slot === "secondary" ? "is-active" : ""} onClick={() => { setSlot("secondary"); updateRoi(roi); }}>
                {isReviewer ? saliency.secondary.target_class.toUpperCase() : (CLASS_NAMES[saliency.secondary.target_class] ?? saliency.secondary.target_class.toUpperCase())} · {percentage(saliency.secondary.target_probability)}
              </button>
            )}
          </div>
        </div>
        {isReviewer && (
          <div className="dv-group">
            <span className="dv-label">Map</span>
            <div className="dv-segment">
              {(["fused", "vit", "cnn"] as Branch[]).map((item) => (
                <button
                  type="button"
                  key={item}
                  className={resolvedBranch === item ? "is-active" : ""}
                  disabled={!branchSources[item]}
                  onClick={() => { setBranch(item); updateRoi(roi); }}
                >
                  {BRANCH_LABELS[item]}
                </button>
              ))}
            </div>
          </div>
        )}
        <div className="dv-group">
          <span className="dv-label">Mode</span>
          <div className="dv-segment">
            <button type="button" className={mode === "inspect" ? "is-active" : ""} onClick={() => setMode("inspect")}>Inspect</button>
            <button type="button" className={mode === "pan" ? "is-active" : ""} onClick={() => setMode("pan")}><Move size={13} /> Pan</button>
            <button type="button" className={mode === "select" ? "is-active" : ""} onClick={() => setMode("select")}><Crosshair size={13} /> Region</button>
          </div>
        </div>
      </div>

      <div className="dv-layout">
        <div
          className={`dv-viewport is-${mode}`}
          tabIndex={0}
          role="application"
          aria-label="Zoomable attribution canvas. Use plus and minus to zoom, 0 to reset, Escape to clear the region."
          onKeyDown={onKeyDown}
          onPointerDown={pointerDown}
          onPointerMove={pointerMove}
          onPointerUp={pointerUp}
          onPointerCancel={pointerUp}
        >
          <div
            ref={stageRef}
            className="dv-stage"
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              filter: `brightness(${brightness}%) contrast(${contrast}%)`,
            }}
          >
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img className="dv-base" src={saliency.crop_image_url} alt="Evaluated dermoscopic crop" draggable={false} />
            {heatUrl && (
              // eslint-disable-next-line @next/next/no-img-element
              <img className="dv-heat" style={{ opacity: opacity / 100 }} src={heatUrl} alt={`${BRANCH_LABELS[resolvedBranch]} activation layer`} draggable={false} />
            )}
            {roi && (
              <div className="dv-roi" style={rectStyle} aria-hidden="true">
                <span />
              </div>
            )}
          </div>
          <span className="dv-hint">
            {mode === "select" ? "Drag on the image to select a region" : mode === "pan" ? "Drag to pan · zoom with buttons or + / −" : "Press + / − to zoom, 0 to fit, Escape to clear"}
          </span>
        </div>

        <aside className="dv-controls">
          <div className="dv-zoom-row">
            <button type="button" className="dv-icon-button" aria-label="Zoom out" onClick={() => zoomBy(-0.25)}><Minus size={15} /></button>
            <strong>{Math.round(zoom * 100)}%</strong>
            <button type="button" className="dv-icon-button" aria-label="Zoom in" onClick={() => zoomBy(0.25)}><Plus size={15} /></button>
            <button type="button" className="dv-icon-button" aria-label="Reset view" onClick={resetView}><Maximize2 size={15} /></button>
            <button type="button" className="dv-icon-button" aria-label="Fit image" onClick={() => { resetView(); updateRoi(null); }}><RotateCcw size={15} /></button>
          </div>
          <label className="dv-slider">
            <span>{isReviewer ? "Heatmap opacity" : "Focus overlay"} <code>{opacity}%</code></span>
            <input type="range" min={0} max={100} value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} />
          </label>
          <label className="dv-slider">
            <span>Brightness <code>{brightness}%</code></span>
            <input type="range" min={50} max={150} value={brightness} onChange={(event) => setBrightness(Number(event.target.value))} />
          </label>
          <label className="dv-slider">
            <span>Contrast <code>{contrast}%</code></span>
            <input type="range" min={50} max={150} value={contrast} onChange={(event) => setContrast(Number(event.target.value))} />
          </label>
          {isReviewer && (
            <dl className="dv-metrics">
              <div><dt>Focus area</dt><dd>{percentage(activeMap?.focus_area_ratio)}</dd></div>
              <div><dt>Peak</dt><dd>({activeMap ? activeMap.peak_xy.x.toFixed(2) : "—"}, {activeMap ? activeMap.peak_xy.y.toFixed(2) : "—"})</dd></div>
              {saliency.is_ensemble && <div><dt>ViT–CNN cosine</dt><dd>{activeMap?.spatial_cosine_similarity != null ? activeMap.spatial_cosine_similarity.toFixed(3) : "—"}</dd></div>}
              {saliency.is_ensemble && <div><dt>Hotspot IoU</dt><dd>{activeMap?.hotspot_iou != null ? activeMap.hotspot_iou.toFixed(3) : "—"}</dd></div>}
              <div><dt>Frame</dt><dd>{saliency.frame ? `${saliency.frame.width} × ${saliency.frame.height}` : "—"}</dd></div>
            </dl>
          )}
          <p className="dv-note">
            {isReviewer
              ? "Heatmap brightness is normalized activation, not probability. Display sliders affect only this view."
              : "Warm colors highlight areas weighing most in the score (not a lesion boundary). Sliders adjust display only."}
          </p>
        </aside>
      </div>

      {(isReviewer || mode === "select" || roi !== null || regionOutput !== null) && (
        <div className="dv-region-panel">
          <div className="dv-region-head">
            <div>
              <span className="dv-label">{isReviewer ? "Selected region" : "Focused area question"}</span>
              <strong>
                {isReviewer
                  ? (roi ? `${(roi.x1 - roi.x0).toFixed(2)} × ${(roi.y1 - roi.y0).toFixed(2)} normalized` : "No region selected")
                  : (roi ? "Area selected on lesion" : "Drag on the image to highlight an area of interest")}
              </strong>
            </div>
            <div className="dv-region-actions">
              <button type="button" className="ws-secondary-button" disabled={!roi} onClick={() => updateRoi(null)}>Clear</button>
              {isReviewer && (
                <button type="button" className="button button-primary" disabled={!roi || busy} onClick={() => void measureRegion()}>
                  {busy ? <><LoaderCircle className="ws-spin" size={15} /> Measuring...</> : <>Measure activation</>}
                </button>
              )}
            </div>
          </div>
          {isReviewer && (
            <div className="dv-roi-inputs">
              {(["x0", "y0", "x1", "y1"] as (keyof Rect)[]).map((key) => (
                <label key={key}>
                  <span>{key}</span>
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.01}
                    value={roi ? Number(roi[key].toFixed(3)) : ""}
                    disabled={!roi}
                    onChange={(event) => editRoi(key, event.target.value)}
                  />
                </label>
              ))}
              <span className="dv-roi-frame">Normalized on frame {saliency.frame?.id ? saliency.frame.id.slice(0, 10) : "—"}</span>
            </div>
          )}

          {isReviewer && stats && (
            <div className="dv-stats">
              <div><span>Mean activation</span><strong>{stats.mean_activation.toFixed(3)}</strong></div>
              <div><span>Max activation</span><strong>{stats.max_activation.toFixed(3)}</strong></div>
              <div><span>Activation mass</span><strong>{percentage(stats.activation_mass)}</strong></div>
              <div><span>Area of field</span><strong>{percentage(stats.area_ratio)}</strong></div>
              <p>{stats.note ?? "Activation statistics describe attribution, not probability, risk, or diagnosis."}</p>
            </div>
          )}

          <div className="dv-copilot">
            <label htmlFor="region-question">{isReviewer ? "Ask about this region" : "Ask a clinical question about the highlighted area"}</label>
            <textarea
              id="region-question"
              rows={2}
              maxLength={500}
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="e.g. Does the highlighted area align with pigment network or vascular structures?"
            />
            <label className="ws-ai-consent">
              <input type="checkbox" checked={aiConsent} onChange={(event) => onConsentChange(event.target.checked)} />
              <span>
                {isReviewer
                  ? "I consent to sending this evaluated crop, the selected region, and my question to Google Gemini. No saved notes or filenames are sent."
                  : "I consent to sending this lesion view, the selected area, and my question to the AI assistant. Clinical notes and filenames are never sent."}
              </span>
            </label>
            <div className="dv-copilot-actions">
              <button type="button" className="button button-primary" disabled={!roi || busy || !question.trim() || !aiConsent} onClick={() => void askCopilot()}>
                <Sparkles size={15} /> {isReviewer ? "Ask region copilot" : "Ask about area"}
              </button>
              {active && (
                <button type="button" className="ws-ghost-button" onClick={() => void stopCopilot()}>
                  <Square size={13} /> Cancel
                </button>
              )}
              {isReviewer && (
                <span className="dv-copilot-status">
                  {run ? `${run.status}${connection === "live" ? " · live" : ""}` : "Copilot idle"}
                </span>
              )}
            </div>
            {consentPrompt && <p className="dv-consent-note">{consentPrompt}</p>}
            {error && <p className="ws-board-error" role="alert"><CircleAlert size={15} /> {error}</p>}
            {run?.status === "failed" && <p className="ws-board-error">Assistant request failed ({run.error ?? "unknown"}).</p>}
            {run?.status === "cancelled" && <p className="dv-consent-note">Request cancelled.</p>}

            {regionOutput && (
              <div className="dv-copilot-output">
                <h5>{isReviewer ? "Region copilot" : "Area observation"}</h5>
                <p>{regionOutput.observation}</p>
                {regionOutput.possible_interpretations?.length > 0 && (
                  <div><strong>Possible interpretations</strong><ul>{regionOutput.possible_interpretations.map((item) => <li key={item}>{item}</li>)}</ul></div>
                )}
                {regionOutput.limitations?.length > 0 && (
                  <div><strong>Limitations</strong><ul>{regionOutput.limitations.map((item) => <li key={item}>{item}</li>)}</ul></div>
                )}
                {regionOutput.citations?.length > 0 && (
                  <div className="ws-board-citations">
                    <strong>References</strong>
                    <ul>
                      {regionOutput.citations.map((citation) => {
                        const href = safeUrl(citation.url);
                        return <li key={citation.id}>{href ? <a href={href} target="_blank" rel="noreferrer noopener">{citation.title}</a> : citation.title}<small>{citation.publisher}</small></li>;
                      })}
                    </ul>
                  </div>
                )}
                <p className="ws-board-disclaimer">{regionOutput.notice ?? "Region assistance does not change prediction, risk, or review policy."}</p>
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
