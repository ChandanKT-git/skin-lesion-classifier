import { NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

type RouteContext = { params: Promise<{ path: string[] }> };

async function proxy(request: Request, context: RouteContext) {
  const { path } = await context.params;
  const apiOrigin = process.env.DERMAAI_API_ORIGIN ?? "http://127.0.0.1:8000";
  const target = new URL(`/api/${path.map(encodeURIComponent).join("/")}`, apiOrigin);
  target.search = new URL(request.url).search;

  const headers = new Headers();
  for (const name of [
    "accept", "content-type", "cookie", "origin", "x-dermaai-track", "x-dermaai-save-consent",
    "x-dermaai-clinical-note", "x-dermaai-filename", "x-dermaai-ai-consent", "last-event-id",
    "idempotency-key",
  ]) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }

  const method = request.method.toUpperCase();
  let body: ArrayBuffer | undefined;
  if (method !== "GET" && method !== "HEAD") {
    const contentLength = Number(request.headers.get("content-length") ?? 0);
    if (contentLength > 21_000_000) {
      return NextResponse.json({ detail: "Request body exceeds the upload limit." }, { status: 413 });
    }
    body = await request.arrayBuffer();
    if (body.byteLength > 21_000_000) {
      return NextResponse.json({ detail: "Request body exceeds the upload limit." }, { status: 413 });
    }
  }

  let upstream: globalThis.Response;
  try {
    upstream = await fetch(target, {
      method,
      headers,
      body,
      cache: "no-store",
      redirect: "manual",
      signal: request.signal,
    });
  } catch {
    return NextResponse.json({ detail: "DermaAI Python services are unavailable." }, { status: 503 });
  }

  const responseHeaders = new Headers();
  for (const name of ["content-type", "content-disposition", "cache-control", "www-authenticate", "x-accel-buffering"]) {
    const value = upstream.headers.get(name);
    if (value) responseHeaders.set(name, value);
  }
  for (const cookie of upstream.headers.getSetCookie()) responseHeaders.append("set-cookie", cookie);
  return new NextResponse(upstream.body, { status: upstream.status, headers: responseHeaders });
}

export const GET = proxy;
export const POST = proxy;
export const PUT = proxy;
export const PATCH = proxy;
export const DELETE = proxy;
