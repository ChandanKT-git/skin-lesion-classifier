export class WorkspaceApiError extends Error {
  status: number;
  detail: Record<string, unknown> | null;

  constructor(message: string, status: number, detail: Record<string, unknown> | null = null) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

export async function workspaceJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...init, cache: "no-store" });
  const data = (await response.json().catch(() => ({}))) as Record<string, unknown>;
  if (!response.ok) {
    const detail = data.detail;
    if (typeof detail === "string") throw new WorkspaceApiError(detail, response.status);
    if (detail && typeof detail === "object") {
      const obj = detail as Record<string, unknown>;
      const message = typeof obj.message === "string" ? obj.message : JSON.stringify(detail);
      throw new WorkspaceApiError(message, response.status, obj);
    }
    throw new WorkspaceApiError(`Request failed (${response.status}).`, response.status);
  }
  return data as T;
}
