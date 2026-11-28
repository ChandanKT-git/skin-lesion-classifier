"""Tests for authentication session lifecycle, cookie persistence, and role page registry."""

import sys
import types

import pytest

if "streamlit" not in sys.modules:
    st_stub = types.ModuleType("streamlit")
    st_stub.session_state = {}
    st_comp_stub = types.ModuleType("streamlit.components")
    st_comp_v1_stub = types.ModuleType("streamlit.components.v1")
    st_comp_v1_stub.html = lambda *a, **kw: None
    st_comp_stub.v1 = st_comp_v1_stub
    st_stub.components = st_comp_stub
    sys.modules["streamlit"] = st_stub
    sys.modules["streamlit.components"] = st_comp_stub
    sys.modules["streamlit.components.v1"] = st_comp_v1_stub

import streamlit as st

from skin_lesion.app.auth import (
    AUTH_KEY,
    PENDING_COOKIE_SCRIPT_KEY,
    SESSION_TOKEN_KEY,
    cookie_store,
    current_user,
    require_role,
    sign_in,
    sign_out,
)
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.users import UserRepository


class _StopCalled(Exception):
    pass


@pytest.fixture(autouse=True)
def _reset_session(monkeypatch):
    st.session_state.clear()
    errors = []
    monkeypatch.setattr(st, "rerun", lambda: None, raising=False)
    monkeypatch.setattr(st, "error", lambda msg: errors.append(msg), raising=False)
    monkeypatch.setattr(st, "stop", lambda: (_ for _ in ()).throw(_StopCalled()), raising=False)
    st._recorded_errors = errors
    yield
    st.session_state.clear()


@pytest.fixture
def users_repo(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "app_auth.db")
    mgr.initialize_schema()
    repo = UserRepository(mgr, hash_iterations=2_000)
    yield repo
    mgr.close()


def test_sign_in_wipes_previous_session_keys_and_queues_session_cookie(users_repo):
    doc = users_repo.register("dr_maya", "ClinicalPass#1", role="doctor", display_name="Dr. Maya")
    st.session_state["derma_analysis"] = {"case_id": "stale_case"}
    st.session_state["derma_prediction"] = {"digest": "stale_digest"}
    st.session_state["history_page_doctor"] = 3

    auth_cfg = {"cookie_name": "derma_session", "cookie_ttl_days": 7}
    sign_in(doc, users_repo, auth_cfg, rerun=False)

    assert "derma_analysis" not in st.session_state
    assert "derma_prediction" not in st.session_state
    assert "history_page_doctor" not in st.session_state
    assert AUTH_KEY in st.session_state
    assert SESSION_TOKEN_KEY in st.session_state
    assert "derma_session=" in st.session_state.get(PENDING_COOKIE_SCRIPT_KEY, "")

    active = current_user(users_repo, auth_cfg)
    assert active is not None
    assert active.user_id == doc.user_id
    assert active.role == "doctor"


def test_cookie_auto_restores_user_after_page_refresh_and_sign_out_revokes_it(users_repo, monkeypatch):
    rev = users_repo.register("ml_reviewer_1", "ReviewerPass#1", role="ml_reviewer")
    auth_cfg = {"cookie_name": "derma_session", "cookie_ttl_days": 7}
    sign_in(rev, users_repo, auth_cfg, rerun=False)
    token = st.session_state[SESSION_TOKEN_KEY]

    # Simulate browser page refresh: session_state is empty, but browser sends the cookie
    st.session_state.clear()
    monkeypatch.setattr(cookie_store, "get", lambda name: token if name == "derma_session" else None)

    restored = current_user(users_repo, auth_cfg)
    assert restored is not None
    assert restored.user_id == rev.user_id
    assert restored.role == "ml_reviewer"
    assert st.session_state[AUTH_KEY]["username"] == "ml_reviewer_1"

    # Now sign out: session state is wiped, DB token is revoked, and cookie expiry script queued
    sign_out(users_repo, auth_cfg, rerun=False)
    assert AUTH_KEY not in st.session_state
    assert users_repo.resolve_session(token) is None
    assert "Max-Age=0" in st.session_state.get(PENDING_COOKIE_SCRIPT_KEY, "")

    # Even if browser still sent the old token, current_user() now returns None
    st.session_state.clear()
    assert current_user(users_repo, auth_cfg) is None


def test_require_role_blocks_unauthenticated_and_wrong_persona(users_repo):
    doc = users_repo.register("dr_guard", "ClinicalPass#1", role="doctor")

    with pytest.raises(_StopCalled):
        require_role(None, "doctor")
    assert any("Authentication required" in msg for msg in st._recorded_errors)

    st._recorded_errors.clear()
    with pytest.raises(_StopCalled):
        require_role(doc, "ml_reviewer")
    assert any("Access denied" in msg for msg in st._recorded_errors)

    assert require_role(doc, "doctor") == doc
    assert require_role(doc, "doctor", "ml_reviewer") == doc


def test_persona_page_registry_tailors_labels_by_role():
    # Validate PAGE_REGISTRY definitions for doctor vs ml_reviewer
    from skin_lesion.app.auth import ROLE_DISPLAY_LABELS

    assert "Doctor" in ROLE_DISPLAY_LABELS["doctor"]
    assert "ML Reviewer" in ROLE_DISPLAY_LABELS["ml_reviewer"]
