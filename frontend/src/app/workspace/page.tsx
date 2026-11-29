import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import { WorkspaceHeader } from "@/components/workspace-header";
import { WorkspaceClient } from "@/components/workspace-client";

type WorkspaceData = {
  user: { user_id: string; username: string; role: "doctor" | "ml_reviewer"; display_name: string | null; is_demo: boolean };
  tracks: { id: string; label: string; architecture: string; available: boolean }[];
  default_track_id: string;
};

export default async function WorkspacePage() {
  const apiOrigin = process.env.DERMAAI_API_ORIGIN ?? "http://127.0.0.1:8000";
  const cookieHeader = (await cookies()).toString();
  let response: Response;
  try {
    response = await fetch(`${apiOrigin}/api/workspace`, {
      headers: { cookie: cookieHeader },
      cache: "no-store",
      signal: AbortSignal.timeout(5000),
    });
  } catch {
    return (
      <>
        <WorkspaceHeader user={null} />
        <main className="document-page page-shell"><section className="document-panel"><h1>Workspace service unavailable</h1><p>Start the DermaAI Python API, then refresh this page. Your sign-in session has not been changed.</p></section></main>
        <footer className="site-footer workspace-footer page-shell">
          <span className="workspace-footer-brand"><span>DermaAI</span> &middot; Dermoscopy Intelligence Platform</span>
          <span className="workspace-footer-disclaimer">
            <i className="ws-footer-dot" aria-hidden="true" />
            <span className="ws-footer-tag">Research purpose only</span>
            <span className="ws-footer-sub">&middot; Not a certified diagnostic device</span>
          </span>
        </footer>
      </>
    );
  }

  if (response.status === 401) redirect("/login");
  if (!response.ok) {
    return (
      <>
        <WorkspaceHeader user={null} />
        <main className="document-page page-shell"><section className="document-panel"><h1>Workspace could not load</h1><p>The DermaAI service returned an error ({response.status}). Please try again.</p></section></main>
        <footer className="site-footer workspace-footer page-shell">
          <span className="workspace-footer-brand"><span>DermaAI</span> &middot; Dermoscopy Intelligence Platform</span>
          <span className="workspace-footer-disclaimer">
            <i className="ws-footer-dot" aria-hidden="true" />
            <span className="ws-footer-tag">Research purpose only</span>
            <span className="ws-footer-sub">&middot; Not a certified diagnostic device</span>
          </span>
        </footer>
      </>
    );
  }

  const initialData = await response.json() as WorkspaceData;
  return (
    <>
      <WorkspaceClient initialData={initialData} />
      <footer className="site-footer workspace-footer page-shell">
        <span className="workspace-footer-brand"><span>DermaAI</span> &middot; Dermoscopy Intelligence Platform</span>
        <span className="workspace-footer-disclaimer">
          <i className="ws-footer-dot" aria-hidden="true" />
          <span className="ws-footer-tag">Research purpose only</span>
          <span className="ws-footer-sub">&middot; Not a certified diagnostic device</span>
        </span>
      </footer>
    </>
  );
}
