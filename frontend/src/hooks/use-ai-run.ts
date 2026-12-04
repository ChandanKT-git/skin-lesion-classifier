"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type AiRunStatus = "queued" | "running" | "completed" | "failed" | "cancelled" | "expired";

export type AiRunState = {
  run_id: string;
  evidence_id: string;
  kind: "board" | "region";
  status: AiRunStatus;
  phase: string;
  created_at: string;
  expires_at: string;
  output: Record<string, unknown> | null;
  error: string | null;
};

export type AiRunEvent = { id?: number; event: string; data: Record<string, unknown> };
export type ConnectionState = "idle" | "connecting" | "live" | "reconnecting" | "closed" | "error";

const EVENT_NAMES = [
  "state", "reset", "phase", "references", "advocate", "retry", "completed", "failed", "cancelled",
] as const;

export function useAiRun(initial: AiRunState | null = null) {
  const [run, setRun] = useState<AiRunState | null>(initial);
  const [events, setEvents] = useState<AiRunEvent[]>([]);
  const [connection, setConnection] = useState<ConnectionState>(initial ? "connecting" : "idle");
  const [error, setError] = useState("");
  const sourceRef = useRef<EventSource | null>(null);

  const close = useCallback(() => {
    sourceRef.current?.close();
    sourceRef.current = null;
  }, []);

  const connect = useCallback((runId: string) => {
    close();
    setError("");
    setConnection("connecting");
    const source = new EventSource(`/api/ai-runs/${encodeURIComponent(runId)}/events`);
    sourceRef.current = source;
    const handle = (name: string) => (message: MessageEvent<string>) => {
      let data: Record<string, unknown> = {};
      try {
        data = JSON.parse(message.data) as Record<string, unknown>;
      } catch {
        return;
      }
      setConnection("live");
      if (name === "state" || name === "reset") {
        setRun(data as unknown as AiRunState);
        return;
      }
      const event: AiRunEvent = {
        id: message.lastEventId ? Number(message.lastEventId) : undefined,
        event: name,
        data,
      };
      setEvents((current) => (current.some((item) => item.id === event.id && item.event === name) ? current : [...current, event].slice(-128)));
      if (name === "phase") {
        setRun((current) => (current ? { ...current, status: "running", phase: String(data.phase ?? current.phase) } : current));
      } else if (name === "completed") {
        const output = (data.output && typeof data.output === "object" ? data.output : null) as Record<string, unknown> | null;
        setRun((current) => (current ? { ...current, status: "completed", phase: "completed", output } : current));
        setConnection("closed");
        close();
      } else if (name === "failed") {
        setRun((current) => (current ? { ...current, status: "failed", error: String(data.code ?? "failed") } : current));
        setConnection("closed");
        close();
      } else if (name === "cancelled") {
        setRun((current) => (current ? { ...current, status: "cancelled" } : current));
        setConnection("closed");
        close();
      }
    };
    for (const name of EVENT_NAMES) {
      source.addEventListener(name, handle(name) as EventListener);
    }
    source.onerror = () => {
      if (sourceRef.current !== source) return;
      setConnection(source.readyState === EventSource.CLOSED ? "error" : "reconnecting");
    };
    source.onopen = () => setConnection("live");
  }, [close]);

  const track = useCallback((next: AiRunState) => {
    setRun(next);
    setEvents([]);
    if (next.status === "completed" || next.status === "failed" || next.status === "cancelled" || next.status === "expired") {
      close();
      setConnection("closed");
      return;
    }
    connect(next.run_id);
  }, [close, connect]);

  const cancel = useCallback(async (runId: string) => {
    const response = await fetch(`/api/ai-runs/${encodeURIComponent(runId)}`, {
      method: "DELETE",
      headers: { Origin: window.location.origin },
    });
    const body = (await response.json().catch(() => ({}))) as { run?: AiRunState; detail?: unknown };
    if (!response.ok) throw new Error(typeof body.detail === "string" ? body.detail : "The run could not be cancelled.");
    if (body.run) setRun(body.run);
    setConnection("closed");
    close();
  }, [close]);

  const initialRef = useRef(initial);
  useEffect(() => {
    const start = initialRef.current;
    if (!start) return;
    if (start.status === "completed" || start.status === "failed" || start.status === "cancelled" || start.status === "expired") return;
    connect(start.run_id);
  }, [connect]);

  useEffect(() => () => close(), [close]);

  return { run, events, connection, error, setError, track, cancel, connect, close };
}
