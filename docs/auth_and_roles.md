# Dual Personas, Authentication, Cookie Sessions & Role-Scoped Audit (`docs/auth_and_roles.md`)

## 1. Overview

DermaAI supports two distinct workspace personas inside the Streamlit application and SQLite persistence layer (`docs/schema.sql`, Schema v2):

- **Doctor (`doctor`):** Streamlined clinical dermoscopy triage view (`Upload & Triage`, `My Case History`, `Model Evidence`, `Model Card`). Focuses on primary triage category, calibrated confidence, inconclusive referral alerts, independent high-risk escalation banners (`mel`, `bcc`, `akiec`), deterministic plain-language takeaway, and personal clinical notes.
- **ML Reviewer (`ml_reviewer`):** Full technical telemetry and cross-case adjudication (`Inference Lab`, `Review Queue`, `Metrics & Audit`, `Model Card`). Surfaces raw `QualityGate` Laplacian variance scores, `DecisionPolicy.explain()` threshold rule traces, bundle/LoRA metadata, a `"View as Doctor"` read-only preview toggle, a filterable cross-user Review Queue with CSV export, review analytics, and the authentication access log.

## 2. Permission Matrix

| Capability | Anonymous | Doctor (`doctor`) | ML Reviewer (`ml_reviewer`) |
|---|:-:|:-:|:-:|
| View workspace or load model bundle | ❌ (blocked at Auth Gate) | ✅ | ✅ |
| Run dermoscopy image inference | ❌ | ✅ | ✅ |
| Save case to SQLite (requires explicit opt-in consent) | ❌ | ✅ (owned by self) | ✅ (owned by self) |
| Attach / append `clinical_note` (`case_reviews`) | ❌ | ✅ (own cases only) | 👁 Read-only |
| List / inspect saved cases | ❌ | Own cases only | All saved cases across users |
| Submit `ml_review` verdict, reference label & failure-mode tags | ❌ | ❌ (verdicts hidden per D4) | ✅ |
| Delete saved case & sanitized image | ❌ | Own cases only | ❌ (cannot delete doctor cases per D3) |
| Pooled OOF confusion matrix, ROC/PR curves, ECE & review analytics | ❌ | Summary only (`Model Evidence`) | ✅ Full (`Metrics & Audit`) |
| Authentication access log (`auth_events`) | ❌ | ❌ | ✅ |

All data-access rules are enforced inside `HistoryManager` (service layer) in addition to UI role guards (`require_role()`).

## 3. Password Hashing, Lockout & 1-Click Demo Personas

- **Password Storage (`src/skin_lesion/persistence/security.py`):**
  - Uses Python standard-library `hashlib.pbkdf2_hmac("sha256", ...)` with a 16-byte `secrets.token_bytes` salt and 600,000 iterations by default (`auth.pbkdf2_iterations` in `configs/config.yaml`).
  - Encoded format: `pbkdf2_sha256$<iterations>$<salt_b64>$<hash_b64>`.
  - Verified with `hmac.compare_digest`. Unknown usernames execute a dummy hash verification to equalize timing.
  - Password length is bounded to `8..128` characters.
- **Failed-Login Throttling:**
  - `UserRepository.is_locked_out()` counts `login_failed` rows in `auth_events` within `lockout_window_seconds` (default 5 attempts in 300 seconds) and temporarily blocks sign-in when exceeded.
- **1-Click Demo Personas:**
  - `UserRepository.ensure_demo_users()` idempotently provisions `demo_doctor` and `demo_reviewer` with `is_demo = 1` and an unusable password hash (`'!'`).
  - Demo accounts cannot be entered via the username/password form; they are accessed exclusively through the **Enter as Demo Doctor** and **Enter as Demo ML Reviewer** buttons on the authentication gate (when `auth.demo_accounts_enabled: true`).

## 4. Browser Cookie Session Persistence (`user_sessions`)

- On sign-in, `UserRepository.create_session(user_id, ttl_days=7)` generates a 32-byte `secrets.token_urlsafe(32)` token, stores **only its SHA-256 hex digest** in `user_sessions`, and sets the `derma_session` browser cookie (`SameSite=Lax`, `Path=/`, `Max-Age`).
- On each app rerun, `current_user()` resolves the opaque token from Streamlit session state or `st.context.cookies["derma_session"]` via `UserRepository.resolve_session(token)` (requiring `revoked_at IS NULL` and `expires_at > now`). Cached identity fields in `st.session_state` are not accepted as credentials; the user and role are refreshed from SQLite.
- On sign-out, `sign_out()` records a `logout` event in `auth_events`, revokes the token in `user_sessions`, expires the browser cookie (`Max-Age=0`), and clears `st.session_state`.

## 5. Non-Destructive Annotations (`case_reviews`) & Schema v2 Migration

- Clinical notes (`review_kind = 'clinical_note'`) and ML reviews (`review_kind = 'ml_review'`) are append-only rows in `case_reviews`. Original rows in `predictions` and `prediction_probabilities` are never mutated.
- On startup, `SQLiteConnectionManager.initialize_schema()` runs `migrations.migrate_if_needed()` before replaying `docs/schema.sql`, upgrading any pre-v2 database in place, purging unowned pre-v2 prediction rows while preserving `model_versions`, rebuilding `audit_events` with `actor_user_id` and `actor_role`, verifying `PRAGMA foreign_key_check`, and setting `PRAGMA user_version = 2`.

## 6. Known Limitations

- **Shared Demo Accounts:** Cases saved while signed into `demo_doctor` or `demo_reviewer` are visible to other viewers using the same demo persona.
- **Local Research Scope:** Authentication is self-contained inside Streamlit + SQLite and does not integrate external OAuth/OIDC identity providers.
- **Browser Cookie Limits:** The current cookie is written through browser JavaScript, so it cannot use `HttpOnly`; use HTTPS in deployment and disable demo accounts outside controlled evaluation. Authentication is not independently audited or production certified.
