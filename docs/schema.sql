PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS model_versions (
    model_version TEXT PRIMARY KEY,
    backbone_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    bundle_path TEXT NOT NULL,
    temperature REAL NOT NULL CHECK (temperature > 0),
    created_at TEXT NOT NULL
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
        ('saved','viewed','deleted','expired')),
    event_at TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_class_created ON
    predictions(predicted_class, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_inconclusive ON
    predictions(inconclusive, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_model_version ON
    predictions(model_version);
