"""Authentication gate, cookie session persistence, and role guards for Streamlit."""
from __future__ import annotations

from datetime import datetime, timezone
from html import escape
import json
from typing import Any, Dict, Mapping, Optional

import streamlit as st
import streamlit.components.v1 as st_components

from skin_lesion.dataclasses import Role, UserRecord
from skin_lesion.exceptions import AuthenticationError, DuplicateUserError
from skin_lesion.persistence.users import UserRepository

AUTH_KEY = "derma_auth_user"
SESSION_TOKEN_KEY = "derma_session_token"
PENDING_COOKIE_SCRIPT_KEY = "derma_pending_cookie_script"
DEFAULT_COOKIE_NAME = "derma_session"
DEFAULT_COOKIE_TTL_DAYS = 7

ROLE_DISPLAY_LABELS: Dict[str, str] = {
    "doctor": "Doctor · Clinical Triage",
    "ml_reviewer": "ML Reviewer · Model Audit",
}

ROLE_SHORT_BADGE: Dict[str, str] = {
    "doctor": "DOCTOR",
    "ml_reviewer": "ML REVIEWER",
}


class _CookieStore:
    """Thin abstraction around Streamlit request cookies and browser document.cookie writes.

    Can be overridden or monkeypatched in tests so cookie restoration and revocation
    run deterministically without a live browser DOM.
    """

    def get(self, cookie_name: str) -> Optional[str]:
        try:
            ctx = getattr(st, "context", None)
            cookies = getattr(ctx, "cookies", None) if ctx is not None else None
            if cookies is not None:
                val = cookies.get(cookie_name)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        except Exception:
            pass
        return None

    def queue_set(self, cookie_name: str, token: str, ttl_days: float = DEFAULT_COOKIE_TTL_DAYS) -> None:
        max_age = max(60, int(float(ttl_days) * 86400))
        cookie_str = f"{cookie_name}={token}; Path=/; Max-Age={max_age}; SameSite=Lax"
        st.session_state[PENDING_COOKIE_SCRIPT_KEY] = f"document.cookie = {json.dumps(cookie_str)};"

    def queue_clear(self, cookie_name: str) -> None:
        cookie_str = f"{cookie_name}=; Path=/; Max-Age=0; SameSite=Lax"
        st.session_state[PENDING_COOKIE_SCRIPT_KEY] = f"document.cookie = {json.dumps(cookie_str)};"


cookie_store = _CookieStore()


def flush_pending_cookie_script() -> None:
    """Emits any queued cookie mutation script in a zero-height iframe once per rerun."""
    script = st.session_state.pop(PENDING_COOKIE_SCRIPT_KEY, None)
    if script:
        try:
            st_components.html(f"<script>{script}</script>", height=0, width=0)
        except Exception:
            pass


def _user_to_session_dict(user: UserRecord) -> Dict[str, Any]:
    return {
        "user_id": user.user_id,
        "username": user.username,
        "role": user.role,
        "display_name": user.display_name,
        "is_demo": bool(user.is_demo),
        "created_at": user.created_at,
        "last_login_at": user.last_login_at,
        "signed_in_at": datetime.now(timezone.utc),
    }


def _session_dict_to_user(data: Mapping[str, Any]) -> Optional[UserRecord]:
    try:
        role = data["role"]
        if role not in ("doctor", "ml_reviewer"):
            return None
        return UserRecord(
            user_id=str(data["user_id"]),
            username=str(data["username"]),
            role=role,
            display_name=data.get("display_name"),
            is_demo=bool(data.get("is_demo", False)),
            created_at=data.get("created_at"),
            last_login_at=data.get("last_login_at"),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _cookie_settings(auth_cfg: Optional[Mapping[str, Any]]) -> tuple[str, float]:
    cfg = dict(auth_cfg or {})
    name = str(cfg.get("cookie_name") or DEFAULT_COOKIE_NAME).strip() or DEFAULT_COOKIE_NAME
    ttl = float(cfg.get("cookie_ttl_days") or DEFAULT_COOKIE_TTL_DAYS)
    return name, ttl


def current_user(
    users_repo: Optional[UserRepository] = None,
    auth_cfg: Optional[Mapping[str, Any]] = None,
) -> Optional[UserRecord]:
    """Returns the database-validated user for the current opaque session token.

    Streamlit session state is useful for UI state, but is not an authentication
    credential. Resolve the token on every rerun so revoked/expired sessions and
    changed account roles take effect immediately.
    """
    if users_repo is None:
        st.session_state.pop(AUTH_KEY, None)
        st.session_state.pop(SESSION_TOKEN_KEY, None)
        return None

    cookie_name, _ = _cookie_settings(auth_cfg)
    raw_token = st.session_state.get(SESSION_TOKEN_KEY) or cookie_store.get(cookie_name)
    if raw_token:
        restored = users_repo.resolve_session(raw_token)
        if restored is not None:
            st.session_state[AUTH_KEY] = _user_to_session_dict(restored)
            st.session_state[SESSION_TOKEN_KEY] = raw_token
            return restored

    # Never continue using an identity cached in Streamlit after token failure.
    st.session_state.pop(AUTH_KEY, None)
    st.session_state.pop(SESSION_TOKEN_KEY, None)
    return None


def sign_in(
    user: UserRecord,
    users_repo: Optional[UserRepository] = None,
    auth_cfg: Optional[Mapping[str, Any]] = None,
    *,
    rerun: bool = True,
) -> UserRecord:
    """Wipes previous session state, issues a DB-backed cookie session token, and stores the active user."""
    cookie_name, ttl_days = _cookie_settings(auth_cfg)
    raw_token: Optional[str] = None
    if users_repo is not None:
        raw_token = users_repo.create_session(user.user_id, ttl_days=ttl_days)

    st.session_state.clear()
    st.session_state[AUTH_KEY] = _user_to_session_dict(user)
    if raw_token:
        st.session_state[SESSION_TOKEN_KEY] = raw_token
        cookie_store.queue_set(cookie_name, raw_token, ttl_days=ttl_days)

    if rerun:
        st.rerun()
    return user


def sign_out(
    users_repo: Optional[UserRepository] = None,
    auth_cfg: Optional[Mapping[str, Any]] = None,
    *,
    rerun: bool = True,
) -> None:
    """Records logout, revokes the active session token, expires the cookie, and clears session state."""
    user = current_user()
    cookie_name, _ = _cookie_settings(auth_cfg)
    raw_token = st.session_state.get(SESSION_TOKEN_KEY) or cookie_store.get(cookie_name)

    if users_repo is not None:
        if user is not None:
            try:
                users_repo.record_auth_event(
                    "logout",
                    user_id=user.user_id,
                    username=user.username,
                    details={"role": user.role},
                )
            except Exception:
                pass
        if raw_token:
            try:
                users_repo.revoke_session(raw_token)
            except Exception:
                pass

    st.session_state.clear()
    cookie_store.queue_clear(cookie_name)
    if rerun:
        st.rerun()


def require_role(user: Optional[UserRecord], *allowed_roles: Role) -> UserRecord:
    """Enforces that ``user`` is authenticated and holds one of ``allowed_roles``; otherwise stops rendering."""
    if user is None:
        st.error("Authentication required to view this workspace page.")
        st.stop()
    if allowed_roles and user.role not in allowed_roles:
        st.error(
            f"Access denied: this view requires role {' or '.join(allowed_roles)} "
            f"(signed in as {user.role})."
        )
        st.stop()
    return user


def render_auth_gate(
    users_repo: Optional[UserRepository],
    auth_cfg: Optional[Mapping[str, Any]] = None,
) -> None:
    """Renders the DermaAI authentication card (Sign In, Register, and 1-Click Demo personas)."""
    flush_pending_cookie_script()
    cfg = dict(auth_cfg or {})
    demo_enabled = bool(cfg.get("demo_accounts_enabled", True))
    reg_enabled = bool(cfg.get("self_registration_enabled", True))
    allowed_reg_roles = list(cfg.get("self_registration_roles", ["doctor", "ml_reviewer"]))

    with st.container(key="auth-screen"):
        st.markdown('<span class="auth-screen-marker" aria-hidden="true"></span>', unsafe_allow_html=True)
        intro_column, form_column = st.columns([1.58, 1], gap="large")

        with intro_column:
            with st.container(key="auth-left"):
                st.markdown(
                    '<div class="auth-brand">'
                    '<span class="auth-brand-mark">D</span>'
                    '<span class="auth-brand-copy"><strong>DermaAI</strong>'
                    '<small>Dermoscopy Intelligence</small></span></div>'
                    '<div class="auth-kicker">DERMOSCOPY TRIAGE &amp; MODEL AUDIT WORKSTATION</div>'
                    '<h1 class="auth-title">Access the Analysis Workspace</h1>'
                    '<p class="auth-subtitle">Sign in to run dermoscopic analysis, explore model telemetry, and review cases using a dedicated research workspace.</p>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    '<div class="disclaimer"><span class="disclaimer-icon" aria-hidden="true">⚗</span>'
                    '<strong>Research Prototype</strong><span class="disclaimer-divider"></span>'
                    '<span>Not a certified diagnostic device. Dermoscopic images only.</span></div>',
                    unsafe_allow_html=True,
                )

                if demo_enabled and users_repo is not None:
                    st.markdown(
                        '<div class="section-heading auth-demo-heading"><span>QUICK DEMO ACCESS</span>'
                        '<small>Zero-friction portfolio preview · pre-configured personas</small></div>',
                        unsafe_allow_html=True,
                    )
                    dcol1, dcol2 = st.columns(2, gap="medium")
                    with dcol1:
                        with st.container(key="auth-persona-doctor"):
                            st.markdown(
                                '<div class="auth-persona-content">'
                                '<div class="auth-persona-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M6 4v6a3 3 0 0 0 6 0V4M9 13v2a4 4 0 0 0 8 0v-2a3 3 0 1 0-3-3"/><circle cx="6" cy="3.5" r="1.5"/><circle cx="12" cy="3.5" r="1.5"/></svg></div>'
                                '<div><div class="role-badge doctor">DOCTOR PERSONA</div>'
                                '<div class="auth-persona-title">Clinical Triage View</div>'
                                '<div class="metric-note">Streamlined risk alerts, plain-language triage summary, clinical notes, and personal case history.</div></div>'
                                '</div>',
                                unsafe_allow_html=True,
                            )
                            if st.button("Enter as Demo Doctor", key="auth_demo_doctor_btn", width="stretch"):
                                user = users_repo.login_demo("doctor")
                                sign_in(user, users_repo, cfg)
                    with dcol2:
                        with st.container(key="auth-persona-reviewer"):
                            st.markdown(
                                '<div class="auth-persona-content">'
                                '<div class="auth-persona-icon auth-reviewer-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5M3 16l9 5 9-5"/></svg></div>'
                                '<div><div class="role-badge ml_reviewer">ML REVIEWER PERSONA</div>'
                                '<div class="auth-persona-title">Model Telemetry &amp; Audit Queue</div>'
                                '<div class="metric-note">Full QualityGate &amp; DecisionPolicy traces, cross-case review queue, OOF metrics, and adjudication tools.</div></div>'
                                '</div>',
                                unsafe_allow_html=True,
                            )
                            if st.button("Enter as Demo ML Reviewer", key="auth_demo_reviewer_btn", width="stretch"):
                                user = users_repo.login_demo("ml_reviewer")
                                sign_in(user, users_repo, cfg)
                    st.markdown(
                        '<div class="auth-shared-note"><span aria-hidden="true">ⓘ</span>'
                        'Demo personas are shared accounts for quick evaluation. Cases saved under a demo account are visible to other demo viewers.</div>',
                        unsafe_allow_html=True,
                    )

        with form_column:
            with st.container(border=True, key="auth-panel"):
                if users_repo is None:
                    st.error("Authentication database is unavailable. Check persistence configuration.")
                else:
                    tab_names = ["Sign in", "Create account"] if reg_enabled and allowed_reg_roles else ["Sign in"]
                    tabs = st.tabs(tab_names)

                    with tabs[0]:
                        with st.form("derma_login_form", clear_on_submit=False):
                            login_username = st.text_input("Username", placeholder="e.g. dr.smith", key="auth_login_username")
                            login_password = st.text_input("Password", type="password", key="auth_login_password")
                            login_submitted = st.form_submit_button("Sign in", width="stretch")
                        if login_submitted:
                            try:
                                user = users_repo.authenticate(login_username, login_password)
                            except AuthenticationError as exc:
                                st.error(str(exc))
                            else:
                                if user is None:
                                    st.error("Invalid username or password.")
                                else:
                                    sign_in(user, users_repo, cfg)

                    if len(tabs) > 1:
                        with tabs[1]:
                            with st.form("derma_register_form", clear_on_submit=False):
                                reg_username = st.text_input(
                                    "Username",
                                    placeholder="3-32 lowercase letters, digits, ., _, -",
                                    key="auth_reg_username",
                                )
                                reg_display = st.text_input(
                                    "Display name (optional)",
                                    placeholder="e.g. Dr. Priya Sharma",
                                    key="auth_reg_display_name",
                                )
                                reg_role = st.selectbox(
                                    "Workspace role",
                                    options=allowed_reg_roles,
                                    format_func=lambda r: ROLE_DISPLAY_LABELS.get(r, str(r)),
                                    key="auth_reg_role",
                                )
                                reg_password = st.text_input(
                                    "Password (minimum 8 characters)",
                                    type="password",
                                    key="auth_reg_password",
                                )
                                reg_confirm = st.text_input(
                                    "Confirm password",
                                    type="password",
                                    key="auth_reg_password_confirm",
                                )
                                reg_submitted = st.form_submit_button("Create account & sign in", width="stretch")
                            if reg_submitted:
                                if reg_password != reg_confirm:
                                    st.error("Passwords do not match.")
                                else:
                                    try:
                                        created = users_repo.register(
                                            username=reg_username,
                                            password=reg_password,
                                            role=reg_role,
                                            display_name=reg_display,
                                        )
                                    except (DuplicateUserError, ValueError) as exc:
                                        st.error(str(exc))
                                    except Exception as exc:
                                        st.error(f"Account could not be created: {exc}")
                                    else:
                                        sign_in(created, users_repo, cfg)

        st.markdown(
            '<div class="auth-wave-wrap" aria-hidden="true"><svg viewBox="0 0 1600 220" preserveAspectRatio="none">'
            '<path class="auth-wave auth-wave-teal" d="M-40 132 C170 28 265 193 475 113 S740 44 920 128 1190 204 1370 112 1540 65 1650 120" />'
            '<path class="auth-wave auth-wave-sand" d="M-50 158 C145 81 286 214 490 150 S770 60 930 147 1195 219 1382 143 1540 104 1650 151" />'
            '<path class="auth-wave auth-wave-taupe" d="M-50 185 C140 120 285 227 500 178 S750 102 940 177 1195 234 1390 172 1540 138 1650 180" />'
            '</svg></div>',
            unsafe_allow_html=True,
        )


def render_sidebar_user_card(
    user: UserRecord,
    users_repo: Optional[UserRepository],
    auth_cfg: Optional[Mapping[str, Any]] = None,
) -> None:
    """Renders the signed-in user identity, role badge, demo tag, and sign-out button in the sidebar."""
    badge_text = ROLE_SHORT_BADGE.get(user.role, str(user.role).upper())
    demo_pill = '<span class="demo-pill">DEMO</span>' if user.is_demo else ""
    display = escape(user.display_name or user.username)
    handle = escape(f"@{user.username}")
    st.markdown(
        f'<div class="sidebar-user-card">'
        f'<div class="sidebar-user-top"><span class="role-badge {escape(user.role)}">{escape(badge_text)}</span>{demo_pill}</div>'
        f'<div class="sidebar-user-name">{display}</div>'
        f'<div class="sidebar-user-handle">{handle}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if st.button("Sign out", key="sidebar_sign_out_btn", width="stretch"):
        sign_out(users_repo, auth_cfg)
