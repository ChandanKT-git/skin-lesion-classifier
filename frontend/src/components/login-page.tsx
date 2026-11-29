"use client";

import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";
import {
  ArrowRight,
  BookOpen,
  Eye,
  EyeOff,
  FlaskConical,
  Info,
  Layers3,
  LockKeyhole,
  Stethoscope,
  UserRound,
} from "lucide-react";
import { CustomSelect } from "@/components/custom-select";
import { SiteHeader } from "@/components/site-header";

type AuthTab = "signin" | "signup";

export function LoginPage() {
  const router = useRouter();
  const [tab, setTab] = useState<AuthTab>("signin");
  const [signupRole, setSignupRole] = useState<"doctor" | "ml_reviewer">("doctor");
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirmation, setShowConfirmation] = useState(false);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const username = String(form.get("username") ?? "");
    const password = String(form.get("password") ?? "");
    if (tab === "signin" && username.includes("@")) {
      setMessage("Enter your DermaAI username. This account system does not use email addresses for sign-in.");
      return;
    }
    if (tab === "signup" && password !== String(form.get("confirmPassword") ?? "")) {
      setMessage("Passwords do not match.");
      return;
    }
    const payload = tab === "signup"
      ? { username, password, role: String(form.get("role") ?? "doctor"), display_name: String(form.get("displayName") ?? "") || null }
      : { username, password };
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`/api/auth/${tab === "signup" ? "register" : "login"}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Account access could not be completed.");
      router.replace("/workspace");
      router.refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Authentication service is unavailable.");
    } finally {
      setBusy(false);
    }
  }

  async function enterDemo(role: "doctor" | "ml_reviewer") {
    setBusy(true);
    setMessage("");
    try {
      const response = await fetch(`/api/auth/demo/${role}`, { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail ?? "Demo access could not be completed.");
      router.replace("/workspace");
      router.refresh();
    } catch (error) {
      setMessage(error instanceof Error ? error.message : "Authentication service is unavailable.");
    } finally {
      setBusy(false);
    }
  }

  function changeTab(next: AuthTab) {
    setTab(next);
    setMessage("");
  }

  return (
    <>
      <SiteHeader />
      <main className="login-page page-shell">
        <section className="login-intro" aria-labelledby="login-heading">
          <span className="login-kicker">DERMOSCOPY TRIAGE &amp; MODEL AUDIT WORKSTATION</span>
          <h1 id="login-heading"><span>Access the Analysis</span><span>Workspace</span></h1>
          <p className="login-lead">Sign in to run dermoscopic analysis, explore model telemetry, and review cases using a dedicated research workspace.</p>

          <div className="login-prototype-note">
            <FlaskConical size={20} aria-hidden="true" />
            <strong>Research Prototype</strong>
            <span className="login-note-divider" />
            <span>Not a certified diagnostic device. Dermoscopic images only.</span>
          </div>

          <div className="login-demo-heading"><strong>QUICK DEMO ACCESS</strong><span>Pre-configured evaluation personas</span></div>
          <div className="login-demo-grid">
            <article className="login-demo-card">
              <span className="login-demo-icon doctor"><Stethoscope size={26} strokeWidth={1.8} /></span>
              <div className="login-demo-copy">
                <span className="login-persona-badge doctor">DOCTOR PERSONA</span>
                <h2>Clinical Triage View</h2>
                <p>Risk alerts, clinical notes, and case history.</p>
              </div>
              <button className="login-demo-button primary" type="button" disabled={busy} onClick={() => void enterDemo("doctor")}>{busy ? "Connecting…" : "Enter as Demo Doctor"} <ArrowRight size={16} /></button>
            </article>
            <article className="login-demo-card">
              <span className="login-demo-icon reviewer"><Layers3 size={26} strokeWidth={1.8} /></span>
              <div className="login-demo-copy">
                <span className="login-persona-badge reviewer">ML REVIEWER PERSONA</span>
                <h2>Model Telemetry &amp; Audit Queue</h2>
                <p>Quality traces, cross-case review, and audit metrics.</p>
              </div>
              <button className="login-demo-button" type="button" disabled={busy} onClick={() => void enterDemo("ml_reviewer")}>{busy ? "Connecting…" : "Enter as Demo ML Reviewer"} <ArrowRight size={16} /></button>
            </article>
          </div>
          <p className="login-demo-notice"><Info size={15} /> Demo personas are shared accounts; cases saved under a demo account may be visible to other demo users.</p>
        </section>

        <section className="login-panel" aria-label="Account access">
          <div className="login-tabs" role="tablist" aria-label="Account options">
            <button id="signin-tab" role="tab" aria-selected={tab === "signin"} aria-controls="signin-panel" type="button" onClick={() => changeTab("signin")}>Sign In</button>
            <button id="signup-tab" role="tab" aria-selected={tab === "signup"} aria-controls="signup-panel" type="button" onClick={() => changeTab("signup")}>Create Account</button>
          </div>

          {tab === "signin" ? (
            <form id="signin-panel" role="tabpanel" aria-labelledby="signin-tab" className="login-form" onSubmit={handleSubmit}>
              <label htmlFor="login-username">Username</label>
              <div className="login-input-wrap"><UserRound size={18} aria-hidden="true" /><input id="login-username" name="username" autoComplete="username" placeholder="e.g. dr.smith" required /></div>
              <label htmlFor="login-password">Password</label>
              <div className="login-input-wrap"><LockKeyhole size={18} aria-hidden="true" /><input id="login-password" name="password" type={showPassword ? "text" : "password"} autoComplete="current-password" placeholder="Enter your password" required /><button className="password-toggle" type="button" onClick={() => setShowPassword((shown) => !shown)} aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? <EyeOff size={19} /> : <Eye size={19} />}</button></div>
              <button className="login-submit" type="submit" disabled={busy}>{busy ? "Signing in…" : "Sign In"}</button>
              {message && <p className="login-form-message" role="alert">{message}</p>}
            </form>
          ) : (
            <form id="signup-panel" role="tabpanel" aria-labelledby="signup-tab" className="login-form signup-form" onSubmit={handleSubmit}>
              <label htmlFor="signup-username">Username</label>
              <input id="signup-username" name="username" autoComplete="username" placeholder="3–32 letters, digits, ., _, -" required minLength={3} maxLength={32} />
              <label htmlFor="signup-display-name">Display name <span>(optional)</span></label>
              <input id="signup-display-name" name="displayName" autoComplete="name" placeholder="e.g. Dr. Priya Sharma" />
              <label htmlFor="signup-role">Workspace role</label>
              <CustomSelect
                id="signup-role"
                name="role"
                value={signupRole}
                onChange={(val) => setSignupRole(val as "doctor" | "ml_reviewer")}
                options={[
                  { value: "doctor", label: "Doctor", detail: "Clinical triage, risk alerts & personal case notes", badge: "Clinical" },
                  { value: "ml_reviewer", label: "ML Reviewer", detail: "Inference lab telemetry, cross-case audit & OOF metrics", badge: "Audit" },
                ]}
              />
              <label htmlFor="signup-password">Password <span>(minimum 8 characters)</span></label>
              <div className="login-input-wrap"><input id="signup-password" name="password" type={showPassword ? "text" : "password"} autoComplete="new-password" minLength={8} placeholder="Create a password" required /><button className="password-toggle" type="button" onClick={() => setShowPassword((shown) => !shown)} aria-label={showPassword ? "Hide password" : "Show password"}>{showPassword ? <EyeOff size={19} /> : <Eye size={19} />}</button></div>
              <label htmlFor="signup-confirm">Confirm password</label>
              <div className="login-input-wrap"><input id="signup-confirm" name="confirmPassword" type={showConfirmation ? "text" : "password"} autoComplete="new-password" minLength={8} placeholder="Re-enter your password" required /><button className="password-toggle" type="button" onClick={() => setShowConfirmation((shown) => !shown)} aria-label={showConfirmation ? "Hide confirmation password" : "Show confirmation password"}>{showConfirmation ? <EyeOff size={19} /> : <Eye size={19} />}</button></div>
              <button className="login-submit" type="submit" disabled={busy}>{busy ? "Creating account…" : "Create Account"}</button>
              {message && <p className="login-form-message" role="alert">{message}</p>}
            </form>
          )}
          <div className="login-or-divider"><span>or</span></div>
          <p className="login-integration-note"><BookOpen size={15} /> Account access uses the DermaAI authentication service. This research prototype is not a certified diagnostic device.</p>
        </section>
        <div className="login-waves" aria-hidden="true">
          <svg viewBox="0 0 1600 190" preserveAspectRatio="none">
            <path className="login-wave login-wave-teal" d="M-30 93 C140 20 280 174 440 111 S720 41 900 117 1160 178 1340 102 1510 60 1640 103" />
            <path className="login-wave login-wave-amber" d="M-40 127 C150 58 280 202 490 138 S750 72 930 141 1170 198 1370 129 1530 88 1650 130" />
            <path className="login-wave login-wave-sand" d="M-40 157 C150 104 300 218 510 167 S770 106 960 166 1190 217 1390 160 1540 129 1650 163" />
          </svg>
        </div>
      </main>
      <footer className="site-footer page-shell"><span>DermaAI · Dermoscopy Intelligence</span><span>Research use only</span></footer>
    </>
  );
}
