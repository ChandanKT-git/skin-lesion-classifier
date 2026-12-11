"use client";

import { PointerEvent, useCallback, useEffect, useRef, useState } from "react";
import {
  Bot,
  CircleAlert,
  Crosshair,
  ExternalLink,
  LoaderCircle,
  Maximize2,
  MessageSquare,
  Minus,
  Move,
  Plus,
  RotateCcw,
  ScanSearch,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  X,
} from "lucide-react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";
import type { AiRunState } from "@/hooks/use-ai-run";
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
type Mode = "select" | "pan";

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
  possible_interpretations?: string[];
  limitations?: string[];
  follow_up_suggestions?: string[];
  citations?: Citation[];
  region?: RegionStats | null;
  region_label?: string;
  notice?: string;
};

type PinnedRegion = {
  id: string;
  index: number;
  label: string;
  rect: Rect;
  thumbnailUrl: string;
  slot: "primary" | "secondary";
  branch: Branch;
  pinned: boolean;
  localStats?: RegionStats | null;
};

type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  text: string;
  regionId: string | null;
  regionLabel: string;
  thumbnailUrl?: string;
  status?: "streaming" | "completed" | "failed" | "cancelled";
  phase?: string;
  runId?: string;
  bullets?: string[];
  caveats?: string[];
  followUps?: string[];
  citations?: Citation[];
  stats?: RegionStats | null;
  errorText?: string;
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

const PHASE_COPY: Record<string, string> = {
  queued: "Preparing visual inspection…",
  retrieving: "Checking clinical reference excerpts…",
  synthesizing: "Inspecting selected area…",
  validating: "Verifying safety guardrails…",
};

const ERROR_MESSAGES: Record<string, string> = {
  provider_unavailable: "External AI chat is not configured on this server (GEMINI_API_KEY not set).",
  evidence_expired: "This temporary analysis session expired. Re-analyze the image to continue chatting.",
  analysis_run_limit: "This analysis session has reached its maximum chat turn limit.",
  run_already_active: "Please wait for the current reply to finish.",
  unsafe_directive: "The generated reply was blocked by clinical safety guardrails. Try rephrasing your question.",
  timeout: "The AI assistant timed out. Please try sending your question again.",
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

function rectCss(rect: Rect) {
  return {
    left: `${rect.x0 * 100}%`,
    top: `${rect.y0 * 100}%`,
    width: `${(rect.x1 - rect.x0) * 100}%`,
    height: `${(rect.y1 - rect.y0) * 100}%`,
  };
}

function cropThumbnail(sourceUrl: string, rect: Rect): Promise<string> {
  return new Promise((resolve) => {
    if (typeof window === "undefined") {
      resolve("");
      return;
    }
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      try {
        const sx = Math.max(0, Math.floor(rect.x0 * img.naturalWidth));
        const sy = Math.max(0, Math.floor(rect.y0 * img.naturalHeight));
        const sw = Math.max(4, Math.round((rect.x1 - rect.x0) * img.naturalWidth));
        const sh = Math.max(4, Math.round((rect.y1 - rect.y0) * img.naturalHeight));
        const canvas = document.createElement("canvas");
        canvas.width = 64;
        canvas.height = 64;
        const ctx = canvas.getContext("2d");
        if (!ctx) {
          resolve("");
          return;
        }
        ctx.drawImage(img, sx, sy, sw, sh, 0, 0, 64, 64);
        resolve(canvas.toDataURL("image/jpeg", 0.86));
      } catch {
        resolve("");
      }
    };
    img.onerror = () => resolve("");
    img.src = sourceUrl;
  });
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
  const effectivePersona: "doctor" | "ml_reviewer" = isReviewer ? "ml_reviewer" : "doctor";

  const [slot, setSlot] = useState<"primary" | "secondary">("primary");
  const [branch, setBranch] = useState<Branch>("fused");
  const [opacity, setOpacity] = useState(52);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  const [lightingOpen, setLightingOpen] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [mode, setMode] = useState<Mode>("select");

  const [regions, setRegions] = useState<PinnedRegion[]>([]);
  const [activeRegionId, setActiveRegionId] = useState<string | null>(null);
  const [draftRect, setDraftRect] = useState<Rect | null>(null);
  const nextIndexRef = useRef(1);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [measuringId, setMeasuringId] = useState<string | null>(null);
  const [composerError, setComposerError] = useState("");

  const stageRef = useRef<HTMLDivElement>(null);
  const chatScrollRef = useRef<HTMLDivElement>(null);
  const sourceRef = useRef<EventSource | null>(null);
  const dragRef = useRef<{
    mode: Mode;
    startX: number;
    startY: number;
    panX: number;
    panY: number;
    startNorm: { x: number; y: number };
  } | null>(null);

  const closeStream = useCallback(() => {
    sourceRef.current?.close();
    sourceRef.current = null;
  }, []);

  useEffect(() => () => closeStream(), [closeStream]);

  useEffect(() => {
    const el = chatScrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages.length]);

  const activeMap = slot === "secondary" && saliency?.secondary ? saliency.secondary : saliency?.primary;
  const frameWidth = saliency?.frame?.width ?? 224;
  const minSpan = 8 / Math.max(1, frameWidth);
  const branchSources: Record<Branch, string | null | undefined> = {
    fused: activeMap?.fused_heatmap_url ?? activeMap?.fused_overlay_url,
    vit: activeMap?.vit_heatmap_url,
    cnn: activeMap?.cnn_heatmap_url,
  };
  const resolvedBranch: Branch = isReviewer && branchSources[branch] ? branch : "fused";
  const heatUrl = branchSources[resolvedBranch] ?? branchSources.fused;

  const activeRegion = regions.find((item) => item.id === activeRegionId) ?? null;

  const applyCompletedOutput = useCallback((assistantId: string, output: RegionOutput, fallbackStats?: RegionStats | null) => {
    const cleanObs = (output.observation ?? "").trim() || "No specific visual finding was returned for this question.";
    const bullets = Array.isArray(output.possible_interpretations)
      ? output.possible_interpretations.filter((x) => typeof x === "string" && x.trim())
      : [];
    const caveats = Array.isArray(output.limitations)
      ? output.limitations.filter((x) => typeof x === "string" && x.trim())
      : [];
    const followUps = Array.isArray(output.follow_up_suggestions)
      ? output.follow_up_suggestions.filter((x) => typeof x === "string" && x.trim()).slice(0, 3)
      : [];
    const citations = Array.isArray(output.citations) ? output.citations : [];
    const stats = output.region ?? fallbackStats ?? null;
    setMessages((prev) =>
      prev.map((msg) =>
        msg.id === assistantId
          ? {
              ...msg,
              status: "completed",
              phase: "completed",
              text: cleanObs,
              bullets,
              caveats,
              followUps,
              citations,
              stats,
            }
          : msg,
      ),
    );
    setSending(false);
    setActiveRunId(null);
    requestAnimationFrame(() => {
      if (chatScrollRef.current) chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    });
  }, []);

  const watchRun = useCallback(
    (initialRun: AiRunState, assistantId: string, fallbackStats?: RegionStats | null) => {
      closeStream();
      if (initialRun.status === "completed" && initialRun.output) {
        applyCompletedOutput(assistantId, initialRun.output as unknown as RegionOutput, fallbackStats);
        return;
      }
      if (initialRun.status === "failed" || initialRun.status === "expired") {
        const code = initialRun.error ?? "failed";
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? { ...msg, status: "failed", errorText: ERROR_MESSAGES[code] ?? `Assistant could not complete (${code}).` }
              : msg,
          ),
        );
        setSending(false);
        setActiveRunId(null);
        return;
      }

      setActiveRunId(initialRun.run_id);
      const source = new EventSource(`/api/ai-runs/${encodeURIComponent(initialRun.run_id)}/events`);
      sourceRef.current = source;

      const finishFail = (code: string) => {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantId
              ? { ...msg, status: "failed", errorText: ERROR_MESSAGES[code] ?? `Assistant could not complete (${code}).` }
              : msg,
          ),
        );
        setSending(false);
        setActiveRunId(null);
        closeStream();
      };

      source.addEventListener("state", ((event: MessageEvent<string>) => {
        try {
          const snapshot = JSON.parse(event.data) as AiRunState;
          if (snapshot.status === "completed" && snapshot.output) {
            applyCompletedOutput(assistantId, snapshot.output as unknown as RegionOutput, fallbackStats);
            closeStream();
          } else if (snapshot.status === "failed" || snapshot.status === "expired") {
            finishFail(snapshot.error ?? "failed");
          } else if (snapshot.status === "cancelled") {
            setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, status: "cancelled", text: "Cancelled." } : m)));
            setSending(false);
            setActiveRunId(null);
            closeStream();
          } else if (snapshot.phase) {
            setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, phase: snapshot.phase } : m)));
          }
        } catch {
          // ignore malformed event frame
        }
      }) as EventListener);

      source.addEventListener("phase", ((event: MessageEvent<string>) => {
        try {
          const payload = JSON.parse(event.data) as { phase?: string };
          if (payload.phase) {
            setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, phase: payload.phase } : m)));
          }
        } catch {
          // ignore
        }
      }) as EventListener);

      source.addEventListener("completed", ((event: MessageEvent<string>) => {
        try {
          const payload = JSON.parse(event.data) as { output?: RegionOutput };
          if (payload.output) {
            applyCompletedOutput(assistantId, payload.output, fallbackStats);
          }
        } catch {
          finishFail("invalid_output");
          return;
        }
        closeStream();
      }) as EventListener);

      source.addEventListener("failed", ((event: MessageEvent<string>) => {
        try {
          const payload = JSON.parse(event.data) as { code?: string };
          finishFail(payload.code ?? "failed");
        } catch {
          finishFail("failed");
        }
      }) as EventListener);

      source.addEventListener("cancelled", (() => {
        setMessages((prev) => prev.map((m) => (m.id === assistantId ? { ...m, status: "cancelled", text: "Cancelled." } : m)));
        setSending(false);
        setActiveRunId(null);
        closeStream();
      }) as EventListener);

      source.onerror = () => {
        if (sourceRef.current !== source) return;
        if (source.readyState === EventSource.CLOSED) {
          finishFail("connection_closed");
        }
      };
    },
    [applyCompletedOutput, closeStream],
  );

  if (!saliency || !saliency.available || !saliency.primary || !saliency.crop_image_url) return null;
  const cropImageUrl = saliency.crop_image_url;

  function resetView() {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  function resetLighting() {
    setBrightness(100);
    setContrast(100);
    setOpacity(52);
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
    if ((event.target as HTMLElement)?.closest("button")) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const point = normalizedPoint(event);
    dragRef.current = {
      mode,
      startX: event.clientX,
      startY: event.clientY,
      panX: pan.x,
      panY: pan.y,
      startNorm: point,
    };
    if (mode === "select") {
      setDraftRect({ x0: point.x, y0: point.y, x1: point.x, y1: point.y });
      setComposerError("");
    }
  }

  function pointerMove(event: PointerEvent<HTMLDivElement>) {
    const drag = dragRef.current;
    if (!drag) return;
    if (drag.mode === "pan") {
      setPan({ x: drag.panX + (event.clientX - drag.startX), y: drag.panY + (event.clientY - drag.startY) });
    } else {
      setDraftRect(normalizeRect(drag.startNorm, normalizedPoint(event)));
    }
  }

  async function pointerUp() {
    const drag = dragRef.current;
    dragRef.current = null;
    if (drag?.mode !== "select") return;
    const finished = draftRect;
    setDraftRect(null);
    if (!finished || !validRect(finished, minSpan)) return;

    const thumb = await cropThumbnail(cropImageUrl, finished);
    const existingUnpinned = regions.find((r) => !r.pinned);
    if (existingUnpinned) {
      const updated: PinnedRegion = {
        ...existingUnpinned,
        rect: finished,
        thumbnailUrl: thumb,
        slot,
        branch: resolvedBranch,
        localStats: null,
      };
      setRegions((prev) => prev.map((r) => (r.id === existingUnpinned.id ? updated : r)));
      setActiveRegionId(existingUnpinned.id);
    } else {
      const idx = nextIndexRef.current++;
      const created: PinnedRegion = {
        id: `area-${idx}-${Date.now()}`,
        index: idx,
        label: `Area #${idx}`,
        rect: finished,
        thumbnailUrl: thumb,
        slot,
        branch: resolvedBranch,
        pinned: false,
        localStats: null,
      };
      setRegions((prev) => [...prev, created]);
      setActiveRegionId(created.id);
    }
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    if (event.key === "Escape") {
      setDraftRect(null);
      setActiveRegionId(null);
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

  function detachActiveRegion() {
    if (activeRegion && !activeRegion.pinned) {
      setRegions((prev) => prev.filter((r) => r.id !== activeRegion.id));
    }
    setActiveRegionId(null);
  }

  function clearAllChatAndRegions() {
    if (sending && activeRunId) {
      void stopActiveRun();
    }
    closeStream();
    setMessages([]);
    setRegions([]);
    setActiveRegionId(null);
    nextIndexRef.current = 1;
    setComposerError("");
  }

  async function measureActiveRegion() {
    if (!evidenceId || !activeRegion) return;
    setMeasuringId(activeRegion.id);
    setComposerError("");
    try {
      const response = await workspaceJson<{ region: RegionStats; run: AiRunState | null; reason: string | null }>(
        `/api/analyses/${encodeURIComponent(evidenceId)}/regions`,
        {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            class_key: slot,
            branch: resolvedBranch,
            x0: activeRegion.rect.x0,
            y0: activeRegion.rect.y0,
            x1: activeRegion.rect.x1,
            y1: activeRegion.rect.y1,
            question: "Measure ROI activation.",
          }),
        },
      );
      setRegions((prev) =>
        prev.map((r) => (r.id === activeRegion.id ? { ...r, localStats: response.region } : r)),
      );
    } catch (err) {
      setComposerError(err instanceof Error ? err.message : "Could not measure region activation.");
    } finally {
      setMeasuringId(null);
    }
  }

  async function sendQuestion(promptOverride?: string) {
    const trimmed = (promptOverride ?? input).trim();
    if (!trimmed || sending) return;
    if (!evidenceId) {
      setComposerError("This analysis session has expired. Re-analyze the image to start a new chat.");
      return;
    }
    if (!aiConsent) {
      setComposerError("Enable AI chat consent below before sending a question.");
      return;
    }

    setComposerError("");
    const targetRegion = activeRegion;
    const scopeLabel = targetRegion ? targetRegion.label : "Whole lesion";
    if (targetRegion && !targetRegion.pinned) {
      setRegions((prev) => prev.map((r) => (r.id === targetRegion.id ? { ...r, pinned: true } : r)));
    }

    const historyTurns = messages
      .filter((m) => m.role === "user" || (m.role === "assistant" && m.status === "completed"))
      .slice(-10)
      .map((m) => ({
        role: m.role,
        content: m.text.slice(0, 1100),
        region_label: m.regionLabel || null,
      }));

    const userMsgId = `u-${Date.now()}`;
    const assistantMsgId = `a-${Date.now() + 1}`;
    const userMsg: ChatMessage = {
      id: userMsgId,
      role: "user",
      text: trimmed,
      regionId: targetRegion?.id ?? null,
      regionLabel: scopeLabel,
      thumbnailUrl: targetRegion?.thumbnailUrl,
    };
    const pendingAssistant: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      text: "",
      regionId: targetRegion?.id ?? null,
      regionLabel: scopeLabel,
      status: "streaming",
      phase: "queued",
    };

    setMessages((prev) => [...prev, userMsg, pendingAssistant]);
    if (!promptOverride) setInput("");
    setSending(true);

    try {
      const response = await workspaceJson<{ region: RegionStats | null; run: AiRunState | null; reason: string | null }>(
        `/api/analyses/${encodeURIComponent(evidenceId)}/regions`,
        {
          method: "POST",
          headers: {
            "content-type": "application/json",
            "x-dermaai-ai-consent": "true",
          },
          body: JSON.stringify({
            class_key: targetRegion?.slot ?? slot,
            branch: targetRegion?.branch ?? resolvedBranch,
            ...(targetRegion
              ? {
                  x0: targetRegion.rect.x0,
                  y0: targetRegion.rect.y0,
                  x1: targetRegion.rect.x1,
                  y1: targetRegion.rect.y1,
                }
              : {}),
            region_label: scopeLabel,
            persona: effectivePersona,
            question: trimmed,
            history: historyTurns,
          }),
        },
      );

      if (targetRegion && response.region) {
        setRegions((prev) =>
          prev.map((r) => (r.id === targetRegion.id ? { ...r, localStats: response.region } : r)),
        );
      }

      if (response.run) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, runId: response.run?.run_id, stats: response.region } : m,
          ),
        );
        watchRun(response.run, assistantMsgId, response.region);
      } else {
        const code = response.reason ?? "provider_unavailable";
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId
              ? { ...m, status: "failed", stats: response.region, errorText: ERROR_MESSAGES[code] ?? "AI assistant is unavailable." }
              : m,
          ),
        );
        setSending(false);
      }
    } catch (sendErr) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantMsgId
            ? {
                ...m,
                status: "failed",
                errorText: sendErr instanceof Error ? sendErr.message : "Question could not be sent.",
              }
            : m,
        ),
      );
      setSending(false);
    }
  }

  async function stopActiveRun() {
    if (!activeRunId) return;
    try {
      await fetch(`/api/ai-runs/${encodeURIComponent(activeRunId)}`, {
        method: "DELETE",
        headers: { Origin: window.location.origin },
      });
    } catch {
      // ignore transport cancel failure
    } finally {
      closeStream();
      setMessages((prev) =>
        prev.map((m) => (m.status === "streaming" ? { ...m, status: "cancelled", text: "Cancelled." } : m)),
      );
      setSending(false);
      setActiveRunId(null);
    }
  }

  const starterPrompts = isReviewer
    ? activeRegion
      ? [
          "What drives attribution inside this hotspot?",
          "Check this area for hair, ruler, or border artifacts",
          "Compare ViT global vs. CNN local sensitivity here",
        ]
      : [
          "Audit spatial focus for non-lesion shortcut artifacts",
          "Where do the primary and competing focus maps differ?",
          "Summarize lesion vs. peripheral activation",
        ]
    : activeRegion
      ? [
          "Why did the model focus on this area?",
          "What pigment or vascular structures stand out here?",
          "Does this margin show border or color irregularity?",
        ]
      : [
          "Summarize the main dermoscopic cues across this lesion",
          "Where did the model focus most and why?",
          "Assess overall symmetry, border, and color variation",
        ];

  const lastCompletedAssistant = [...messages]
    .reverse()
    .find((m) => m.role === "assistant" && m.status === "completed");

  return (
    <section className="ws-panel dv-shell" aria-label="Interactive dermoscopy inspection and chat workbench">
      <header className="ws-workbench-header">
        <div className="ws-workbench-title-group">
          <span className="ws-workbench-icon">
            <ScanSearch size={19} />
          </span>
          <div>
            <span className="ws-workbench-kicker">
              {isReviewer ? "INTERACTIVE ATTRIBUTION CANVAS & REGION COPILOT" : "INTERACTIVE LESION INSPECTION & CHAT"}
            </span>
            <h3>{isReviewer ? "Dermoscopy Attribution Workbench" : "Lesion Focus Viewer & Clinical Chat"}</h3>
            <p>
              {isReviewer
                ? "Drag boxes on the 224 × 224 frame to pin numbered ROIs, compare branch heatmaps, and query visual + attribution evidence in a continuous thread."
                : "Drag across any part of the lesion to pin numbered areas (#1, #2, …) and ask follow-up questions side-by-side without losing earlier answers."}
            </p>
          </div>
        </div>
        <span className="ws-saliency-badge">{isReviewer ? "Frame verified" : "Not a lesion border"}</span>
      </header>

      <div className="dv-toolbar">
        <div className="dv-group">
          <span className="dv-label">{isReviewer ? "Class" : "Focus"}</span>
          <div className="dv-segment">
            <button
              type="button"
              className={slot === "primary" ? "is-active" : ""}
              onClick={() => setSlot("primary")}
            >
              {isReviewer
                ? saliency.primary.target_class.toUpperCase()
                : (CLASS_NAMES[saliency.primary.target_class] ?? saliency.primary.target_class.toUpperCase())}{" "}
              &middot; {percentage(saliency.primary.target_probability)}
            </button>
            {saliency.secondary && (
              <button
                type="button"
                className={slot === "secondary" ? "is-active" : ""}
                onClick={() => setSlot("secondary")}
              >
                {isReviewer
                  ? saliency.secondary.target_class.toUpperCase()
                  : (CLASS_NAMES[saliency.secondary.target_class] ?? saliency.secondary.target_class.toUpperCase())}{" "}
                &middot; {percentage(saliency.secondary.target_probability)}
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
                  onClick={() => setBranch(item)}
                >
                  {BRANCH_LABELS[item]}
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="dv-group">
          <span className="dv-label">Pointer</span>
          <div className="dv-segment">
            <button
              type="button"
              className={mode === "select" ? "is-active" : ""}
              onClick={() => setMode("select")}
            >
              <Crosshair size={13} /> Select area
            </button>
            <button
              type="button"
              className={mode === "pan" ? "is-active" : ""}
              onClick={() => setMode("pan")}
            >
              <Move size={13} /> Pan
            </button>
          </div>
        </div>

        {regions.length > 0 && (
          <div className="dv-group dv-pinned-strip">
            <span className="dv-label">Areas</span>
            <div className="dv-segment">
              {regions.map((reg) => (
                <button
                  type="button"
                  key={reg.id}
                  className={activeRegionId === reg.id ? "is-active" : ""}
                  onClick={() => setActiveRegionId((cur) => (cur === reg.id ? null : reg.id))}
                  title={`Focus ${reg.label} on image`}
                >
                  #{reg.index}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      <div className="dv-workbench">
        <div className="dv-canvas-column">
          <div
            className={`dv-viewport is-${mode}`}
            tabIndex={0}
            role="application"
            aria-label="Interactive lesion canvas. Drag to highlight an area, use plus or minus to zoom, Escape to deselect."
            onKeyDown={onKeyDown}
            onPointerDown={pointerDown}
            onPointerMove={pointerMove}
            onPointerUp={() => void pointerUp()}
            onPointerCancel={() => {
              dragRef.current = null;
              setDraftRect(null);
            }}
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
              <img className="dv-base" src={cropImageUrl} alt="Evaluated dermoscopic view" draggable={false} />
              {heatUrl && (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  className="dv-heat"
                  style={{ opacity: opacity / 100 }}
                  src={heatUrl}
                  alt={`${BRANCH_LABELS[resolvedBranch]} focus overlay`}
                  draggable={false}
                />
              )}

              {regions.map((reg) => {
                const isSelected = reg.id === activeRegionId;
                return (
                  <div
                    key={reg.id}
                    className={`dv-roi ${isSelected ? "is-active" : "is-pinned"}`}
                    style={rectCss(reg.rect)}
                  >
                    <button
                      type="button"
                      className="dv-roi-badge"
                      onClick={(ev) => {
                        ev.stopPropagation();
                        setActiveRegionId(reg.id);
                      }}
                      title={`Select ${reg.label}`}
                    >
                      #{reg.index}
                    </button>
                  </div>
                );
              })}

              {draftRect && <div className="dv-roi is-draft" style={rectCss(draftRect)} aria-hidden="true" />}
            </div>

            <span className="dv-hint">
              {mode === "select"
                ? "Drag on the lesion to highlight an area · click any # badge to switch areas"
                : "Drag to pan · use + / − to zoom"}
            </span>
          </div>

          <div className="dv-dock">
            <div className="dv-dock-main">
              <div className="dv-zoom-row">
                <button type="button" className="dv-icon-button" aria-label="Zoom out" onClick={() => zoomBy(-0.25)}>
                  <Minus size={14} />
                </button>
                <strong>{Math.round(zoom * 100)}%</strong>
                <button type="button" className="dv-icon-button" aria-label="Zoom in" onClick={() => zoomBy(0.25)}>
                  <Plus size={14} />
                </button>
                <button type="button" className="dv-icon-button" aria-label="Fit view" title="Reset zoom & pan" onClick={resetView}>
                  <Maximize2 size={14} />
                </button>
              </div>

              <label className="dv-inline-slider">
                <span>
                  {isReviewer ? "Heatmap" : "Focus overlay"} <code>{opacity}%</code>
                </span>
                <input
                  type="range"
                  min={0}
                  max={100}
                  value={opacity}
                  onChange={(event) => setOpacity(Number(event.target.value))}
                />
              </label>

              <button
                type="button"
                className={`dv-lighting-toggle${lightingOpen || brightness !== 100 || contrast !== 100 ? " is-active" : ""}`}
                onClick={() => setLightingOpen((open) => !open)}
              >
                <SlidersHorizontal size={13} /> Lighting
              </button>
            </div>

            {lightingOpen && (
              <div className="dv-lighting-drawer">
                <label className="dv-inline-slider">
                  <span>
                    Brightness <code>{brightness}%</code>
                  </span>
                  <input
                    type="range"
                    min={50}
                    max={150}
                    value={brightness}
                    onChange={(event) => setBrightness(Number(event.target.value))}
                  />
                </label>
                <label className="dv-inline-slider">
                  <span>
                    Contrast <code>{contrast}%</code>
                  </span>
                  <input
                    type="range"
                    min={50}
                    max={150}
                    value={contrast}
                    onChange={(event) => setContrast(Number(event.target.value))}
                  />
                </label>
                <button type="button" className="ws-ghost-button" onClick={resetLighting}>
                  <RotateCcw size={12} /> Reset display
                </button>
              </div>
            )}

            {isReviewer && (
              <div className="dv-reviewer-bar">
                <div className="dv-reviewer-metrics">
                  <span>
                    Focus area <strong>{percentage(activeMap?.focus_area_ratio)}</strong>
                  </span>
                  <span>
                    Peak <strong>({activeMap ? activeMap.peak_xy.x.toFixed(2) : "—"}, {activeMap ? activeMap.peak_xy.y.toFixed(2) : "—"})</strong>
                  </span>
                  {saliency.is_ensemble && (
                    <span>
                      ViT–CNN cos <strong>{activeMap?.spatial_cosine_similarity != null ? activeMap.spatial_cosine_similarity.toFixed(3) : "—"}</strong>
                    </span>
                  )}
                  {saliency.is_ensemble && (
                    <span>
                      IoU <strong>{activeMap?.hotspot_iou != null ? activeMap.hotspot_iou.toFixed(3) : "—"}</strong>
                    </span>
                  )}
                </div>
                {activeRegion && (
                  <div className="dv-reviewer-roi-row">
                    <span>
                      {activeRegion.label} ({(activeRegion.rect.x1 - activeRegion.rect.x0).toFixed(2)}&times;
                      {(activeRegion.rect.y1 - activeRegion.rect.y0).toFixed(2)})
                    </span>
                    {activeRegion.localStats ? (
                      <code>
                        mean {activeRegion.localStats.mean_activation.toFixed(3)} &middot; max{" "}
                        {activeRegion.localStats.max_activation.toFixed(3)} &middot; mass{" "}
                        {percentage(activeRegion.localStats.activation_mass)}
                      </code>
                    ) : (
                      <button
                        type="button"
                        className="ws-ghost-button"
                        disabled={measuringId === activeRegion.id}
                        onClick={() => void measureActiveRegion()}
                      >
                        {measuringId === activeRegion.id ? "Measuring…" : "Measure ROI"}
                      </button>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <aside className="dv-chat-panel" aria-label="Lesion inspection chat thread">
          <div className="dv-chat-header">
            <div className="dv-chat-title">
              <MessageSquare size={16} />
              <div>
                <h4>{isReviewer ? "Region & Attribution Chat" : "Clinical Lesion Chat"}</h4>
                <small>
                  {activeRegion
                    ? `Asking about ${activeRegion.label} · drag another box anytime for a new area`
                    : "Asking about whole lesion · drag on the image to target an area"}
                </small>
              </div>
            </div>
            {(messages.length > 0 || regions.length > 0) && (
              <button
                type="button"
                className="ws-ghost-button"
                onClick={clearAllChatAndRegions}
                title="Clear chat thread and areas"
              >
                <Trash2 size={12} /> Clear
              </button>
            )}
          </div>

          <div ref={chatScrollRef} className="dv-chat-messages" role="log" aria-live="polite">
            {messages.length === 0 ? (
              <div className="dv-chat-empty">
                <div className="dv-chat-empty-icon">
                  <Sparkles size={18} />
                </div>
                <strong>
                  {activeRegion
                    ? `${activeRegion.label} highlighted on lesion`
                    : "Inspect multiple areas in one conversation"}
                </strong>
                <p>
                  {activeRegion
                    ? "Pick a quick question below or type your own. Afterwards, drag anywhere else on the lesion to add Area #2 without losing this answer."
                    : "Drag a box over any pigment network, border, or hotspot on the left—or ask a question about the whole lesion below."}
                </p>
                <div className="dv-starter-chips">
                  {starterPrompts.map((promptText) => (
                    <button
                      type="button"
                      key={promptText}
                      className="dv-prompt-chip"
                      disabled={sending}
                      onClick={() => {
                        if (!aiConsent) {
                          setInput(promptText);
                          setComposerError("Click 'Enable AI chat' below once to start asking questions.");
                        } else {
                          void sendQuestion(promptText);
                        }
                      }}
                    >
                      <Sparkles size={12} />
                      <span>{promptText}</span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) =>
                msg.role === "user" ? (
                  <article key={msg.id} className="dv-msg dv-msg-user">
                    <div className="dv-msg-meta">
                      <button
                        type="button"
                        className={`dv-area-chip${msg.regionId && msg.regionId === activeRegionId ? " is-selected" : ""}`}
                        disabled={!msg.regionId}
                        onClick={() => msg.regionId && setActiveRegionId(msg.regionId)}
                        title={msg.regionId ? `Highlight ${msg.regionLabel} on lesion` : "Whole lesion"}
                      >
                        {msg.thumbnailUrl && (
                          // eslint-disable-next-line @next/next/no-img-element
                          <img src={msg.thumbnailUrl} alt={msg.regionLabel} />
                        )}
                        <span>{msg.regionLabel}</span>
                      </button>
                    </div>
                    <p className="dv-msg-bubble-user">{msg.text}</p>
                  </article>
                ) : (
                  <article key={msg.id} className="dv-msg dv-msg-assistant">
                    <div className="dv-msg-assistant-head">
                      <span className="dv-assistant-avatar">
                        <Bot size={14} />
                      </span>
                      <strong>{isReviewer ? "Attribution Copilot" : "Clinical Assistant"}</strong>
                      <span className="dv-msg-scope-tag">{msg.regionLabel}</span>
                    </div>

                    {msg.status === "streaming" && (
                      <div className="dv-msg-streaming">
                        <LoaderCircle size={15} className="ws-spin" />
                        <span>{PHASE_COPY[msg.phase ?? "queued"] ?? "Inspecting lesion…"}</span>
                      </div>
                    )}

                    {msg.status === "failed" && (
                      <div className="ws-board-error" role="alert">
                        <CircleAlert size={15} />
                        <span>{msg.errorText ?? "Assistant could not complete this reply."}</span>
                      </div>
                    )}

                    {msg.status === "cancelled" && <p className="dv-consent-note">Reply cancelled.</p>}

                    {msg.status === "completed" && (
                      <div className="dv-msg-assistant-body">
                        <p>{msg.text}</p>

                        {msg.bullets && msg.bullets.length > 0 && (
                          <ul className="dv-msg-bullets">
                            {msg.bullets.map((b) => (
                              <li key={b}>{b}</li>
                            ))}
                          </ul>
                        )}

                        {msg.caveats && msg.caveats.length > 0 && (
                          <p className="dv-msg-caveat">
                            <strong>Visual note:</strong> {msg.caveats.join(" ")}
                          </p>
                        )}

                        {isReviewer && msg.stats && (
                          <div className="dv-msg-telemetry">
                            <code>
                              {BRANCH_LABELS[msg.stats.branch] ?? msg.stats.branch} &middot; mean{" "}
                              {msg.stats.mean_activation.toFixed(3)} &middot; max {msg.stats.max_activation.toFixed(3)}{" "}
                              &middot; mass {percentage(msg.stats.activation_mass)} &middot; area{" "}
                              {percentage(msg.stats.area_ratio)}
                            </code>
                          </div>
                        )}

                        {msg.citations && msg.citations.length > 0 && (
                          <div className="dv-msg-citations">
                            {msg.citations.map((cit) => {
                              const href = safeUrl(cit.url);
                              return href ? (
                                <a key={cit.id} href={href} target="_blank" rel="noreferrer noopener">
                                  {cit.publisher}: {cit.title} <ExternalLink size={10} />
                                </a>
                              ) : (
                                <span key={cit.id}>
                                  {cit.publisher}: {cit.title}
                                </span>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    )}
                  </article>
                ),
              )
            )}

            {!sending &&
              lastCompletedAssistant?.followUps &&
              lastCompletedAssistant.followUps.length > 0 && (
                <div className="dv-followup-row">
                  {lastCompletedAssistant.followUps.map((suggestion) => (
                    <button
                      type="button"
                      key={suggestion}
                      className="dv-prompt-chip is-followup"
                      onClick={() => void sendQuestion(suggestion)}
                    >
                      <Sparkles size={11} />
                      <span>{suggestion}</span>
                    </button>
                  ))}
                </div>
              )}
          </div>

          <div className="dv-chat-composer">
            <div className="dv-composer-target">
              {activeRegion ? (
                <span className="dv-active-area-pill">
                  {activeRegion.thumbnailUrl && (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={activeRegion.thumbnailUrl} alt={activeRegion.label} />
                  )}
                  <strong>{activeRegion.label}</strong>
                  <small>attached</small>
                  <button
                    type="button"
                    aria-label={`Detach ${activeRegion.label} and ask about whole lesion`}
                    onClick={detachActiveRegion}
                    title="Ask about whole lesion instead"
                  >
                    <X size={12} />
                  </button>
                </span>
              ) : (
                <span className="dv-whole-lesion-pill">
                  <Crosshair size={12} />
                  <span>Target: <strong>Whole lesion</strong> (drag on image to attach an area)</span>
                </span>
              )}
              {aiConsent && <span className="dv-ai-active-tag">AI active</span>}
            </div>

            {!aiConsent && (
              <div className="dv-consent-banner">
                <span>
                  Send this lesion view, highlighted areas, and questions to the AI assistant for this session (notes &amp; filenames are never sent).
                </span>
                <button
                  type="button"
                  className="ws-secondary-button"
                  onClick={() => {
                    onConsentChange(true);
                    setComposerError("");
                  }}
                >
                  Enable AI chat
                </button>
              </div>
            )}

            <div className="dv-composer-input-row">
              <textarea
                rows={2}
                maxLength={500}
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    if (aiConsent && input.trim() && !sending) {
                      void sendQuestion();
                    } else if (!aiConsent && input.trim()) {
                      setComposerError("Click 'Enable AI chat' above once to send your message.");
                    }
                  }
                }}
                placeholder={
                  activeRegion
                    ? `Ask about ${activeRegion.label} (press Enter to send)…`
                    : "Ask about this lesion or drag a box on the image…"
                }
              />
              {sending ? (
                <button type="button" className="ws-secondary-button dv-send-btn" onClick={() => void stopActiveRun()}>
                  <Square size={14} /> Stop
                </button>
              ) : (
                <button
                  type="button"
                  className="button button-primary dv-send-btn"
                  disabled={!input.trim() || !aiConsent}
                  onClick={() => void sendQuestion()}
                >
                  <Send size={14} /> Send
                </button>
              )}
            </div>

            {composerError && (
              <p className="ws-board-error" role="alert">
                <CircleAlert size={14} /> {composerError}
              </p>
            )}

            <small className="dv-chat-disclaimer">
              Educational decision support only &middot; does not change triage scores or establish a diagnosis.
            </small>
          </div>
        </aside>
      </div>
    </section>
  );
}
