-- DermaAI SQLite Schema v3 (Adds Consent-Scoped Copilot Reports)
-- Fresh installs execute this DDL directly; legacy v1/v2 databases are upgraded first by
-- src/skin_lesion/persistence/migrations.py before this script is replayed.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS model_versions (
    model_version TEXT PRIMARY KEY,
    backbone_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    bundle_path TEXT NOT NULL,
    temperature REAL NOT NULL CHECK (temperature > 0),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE
        CHECK (length(username) BETWEEN 3 AND 32),
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('doctor','ml_reviewer')),
    display_name TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0,1)),
    created_at TEXT NOT NULL,
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS user_sessions (
    session_token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    predicted_class TEXT NOT NULL CHECK (predicted_class IN
        ('akiec','bcc','bkl','df','mel','nv','vasc')),
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    inconclusive INTEGER NOT NULL CHECK (inconclusive IN (0,1)),
    risk_flags_json TEXT NOT NULL DEFAULT '[]',
    quality_gate_passed INTEGER NOT NULL CHECK (quality_gate_passed IN (0,1)),
    image_storage_key TEXT,
    retention_expires_at TEXT,
    user_id TEXT REFERENCES users(user_id),
    blur_score REAL,
    config_hash TEXT,
    latency_ms REAL CHECK (latency_ms IS NULL OR latency_ms >= 0),
    FOREIGN KEY (model_version) REFERENCES model_versions(model_version)
);

CREATE TABLE IF NOT EXISTS prediction_probabilities (
    prediction_id TEXT NOT NULL,
    class_label TEXT NOT NULL CHECK (class_label IN
        ('akiec','bcc','bkl','df','mel','nv','vasc')),
    probability REAL NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    PRIMARY KEY (prediction_id, class_label),
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN
        ('saved','viewed','deleted','expired','note_added','review_submitted')),
    event_at TEXT NOT NULL,
    actor_user_id TEXT,
    actor_role TEXT CHECK (actor_role IS NULL OR actor_role IN ('doctor','ml_reviewer','system')),
    details_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (actor_user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS case_reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    author_user_id TEXT NOT NULL,
    author_role TEXT NOT NULL CHECK (author_role IN ('doctor','ml_reviewer')),
    review_kind TEXT NOT NULL CHECK (review_kind IN ('clinical_note','ml_review')),
    clinical_notes TEXT CHECK (clinical_notes IS NULL OR length(clinical_notes) <= 4000),
    review_status TEXT CHECK (review_status IS NULL OR review_status IN
        ('confirmed','disagree','uncertain','excluded')),
    reviewer_label TEXT CHECK (reviewer_label IS NULL OR reviewer_label IN
        ('akiec','bcc','bkl','df','mel','nv','vasc','indeterminate')),
    failure_mode_tags_json TEXT NOT NULL DEFAULT '[]',
    failure_mode_notes TEXT CHECK (failure_mode_notes IS NULL OR length(failure_mode_notes) <= 4000),
    created_at TEXT NOT NULL,
    CHECK (
        (review_kind = 'clinical_note' AND author_role = 'doctor'
            AND clinical_notes IS NOT NULL AND review_status IS NULL AND reviewer_label IS NULL)
     OR (review_kind = 'ml_review' AND author_role = 'ml_reviewer'
            AND review_status IS NOT NULL AND clinical_notes IS NULL)
    ),
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (author_user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS auth_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT REFERENCES users(user_id),
    username TEXT,
    event_type TEXT NOT NULL CHECK (event_type IN
        ('registered','login','demo_login','login_failed','logout')),
    event_at TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS copilot_reports (
    report_id TEXT PRIMARY KEY,
    prediction_id TEXT NOT NULL,
    persona TEXT NOT NULL CHECK (persona IN ('doctor','ml_reviewer')),
    generation_mode TEXT NOT NULL CHECK (generation_mode IN ('vlm','deterministic_fallback')),
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    verifier_passed INTEGER NOT NULL CHECK (verifier_passed IN (0,1)),
    report_json TEXT NOT NULL,
    latency_ms REAL CHECK (latency_ms IS NULL OR latency_ms >= 0),
    created_at TEXT NOT NULL,
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_class_created ON
    predictions(predicted_class, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_inconclusive ON
    predictions(inconclusive, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_model_version ON
    predictions(model_version);
CREATE INDEX IF NOT EXISTS idx_predictions_user_created ON
    predictions(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audit_actor ON
    audit_events(actor_user_id, event_at);
CREATE INDEX IF NOT EXISTS idx_case_reviews_case_kind ON
    case_reviews(prediction_id, review_kind, review_id);
CREATE INDEX IF NOT EXISTS idx_auth_events_user_time ON
    auth_events(username, event_at);
CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON
    user_sessions(user_id, expires_at);
CREATE INDEX IF NOT EXISTS idx_copilot_reports_case ON
    copilot_reports(prediction_id, persona, created_at);
