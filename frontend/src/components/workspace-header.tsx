"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { Bell, ChartNoAxesCombined, ChevronDown, CircleHelp, LogOut, ScanSearch, Stethoscope, UserRound } from "lucide-react";

type WorkspaceUser = {
  username: string;
  role: "doctor" | "ml_reviewer";
  display_name: string | null;
  is_demo: boolean;
};

export function WorkspaceHeader({ user }: { user: WorkspaceUser | null }) {
  const router = useRouter();
  const [menuOpen, setMenuOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [signingOut, setSigningOut] = useState(false);
  const roleLabel = user?.role === "doctor" ? "Doctor Workspace" : "ML Reviewer Workspace";
  const RoleIcon = user?.role === "doctor" ? Stethoscope : ChartNoAxesCombined;

  async function signOut() {
    if (signingOut) return;
    setSigningOut(true);
    try {
      await fetch("/api/auth/logout", { method: "POST", cache: "no-store" });
    } finally {
      router.replace("/");
      router.refresh();
    }
  }

  return (
    <header className="workspace-global-header">
      <div className="workspace-global-inner page-shell">
        <Link className="brand workspace-brand" href="/workspace" aria-label="DermaAI workspace">
          <span className="brand-symbol" aria-hidden="true"><ScanSearch size={29} strokeWidth={1.8} /></span>
          <span className="brand-copy"><strong>DermaAI</strong><span>Dermoscopy Intelligence</span></span>
        </Link>
        {user ? <>
          <span className="workspace-role-pill"><RoleIcon size={18} />{roleLabel}</span>
          <div className="workspace-header-tools">
            <button type="button" className="workspace-header-icon" aria-label="Notifications" title="Notifications are not configured yet" disabled><Bell size={23} /><i /></button>
            <Link className="workspace-header-icon" href="/documentation" target="_blank" rel="noopener noreferrer" aria-label="Help and documentation" title="Help opens in a new tab"><CircleHelp size={23} /></Link>
            <span className="workspace-header-divider" aria-hidden="true" />
          </div>
          <div className="workspace-profile-wrap">
            <button type="button" className="workspace-profile-trigger" aria-expanded={menuOpen} onClick={() => { setMenuOpen((open) => !open); setProfileOpen(false); }}>
              <span className="workspace-profile-avatar"><UserRound size={18} /></span>
              <span className="workspace-profile-name">{user.display_name || user.username}<small>{user.role === "doctor" ? "Doctor" : "ML Reviewer"}</small></span>
              <ChevronDown size={16} />
            </button>
            {menuOpen && <div className="workspace-profile-menu" role="menu">
              {!profileOpen ? <>
                <button type="button" role="menuitem" onClick={() => setProfileOpen(true)}><UserRound size={16} /> Profile</button>
                <button type="button" role="menuitem" className="workspace-signout-item" disabled={signingOut} onClick={() => void signOut()}><LogOut size={16} />{signingOut ? "Signing out…" : "Sign Out"}</button>
              </> : <>
                <button type="button" className="workspace-profile-back" onClick={() => setProfileOpen(false)}>← Account menu</button>
                <strong className="workspace-profile-title">Profile</strong>
                <span className="workspace-profile-field"><small>Name</small>{user.display_name || user.username}</span>
                <span className="workspace-profile-field"><small>Username</small>@{user.username}</span>
                <span className="workspace-profile-field"><small>Role</small>{user.role === "doctor" ? "Doctor" : "ML Reviewer"}</span>
                {user.is_demo && <span className="workspace-profile-demo">Shared demo account</span>}
              </>}
            </div>}
          </div>
        </> : <span className="workspace-role-pill">Workspace service</span>}
      </div>
    </header>
  );
}
