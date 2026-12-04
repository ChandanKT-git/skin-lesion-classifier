# Skin Lesion Classifier — DINOv2 Implementation Plan (Revised)

**Document Version:** 1.8.0 (Source-verified `plan.md` feature audit, completion boundaries, and prioritized next steps)

**Audit Date:** 2026-12-04 (Current roadmap audit at `7d314ed`; historical Phases 0–8 audited at `49e0c35`, Phase 9 completed 2026-11-28, Phases 10–11 audited at `33ba653`, and Phases 12–13 audited at `a17a07f`)

**Git Revision:** `7d314ed` (`main`)

**Scope:** This existing, tracked document is the implementation checklist referred to as `implementation_plan.md`. Section 6 maps all six proposals in root `plan.md` to current source. Historical phase completion is not completion of that new roadmap.

**Primary Backbone:** Pretrained DINOv2 Vision Transformer (`dinov2_vits14`, 384-dim, 14×14 patch size) + 7-class linear head  
**Extended Backbones & Ensembles:** DINOv2-LoRA (`r=8, alpha=16`), ConvNeXt-Tiny (Stage 3 + Head fine-tuned), ViT + CNN Late Fusion Ensemble  
**Dataset:** HAM10000 (10,015 dermatoscopic images, 7 classes)  
**Intended Use:** Research prototype for dermoscopy triage screening support. **Not a certified diagnostic device.**

---

## 1. Requirements Precedence & Approved Deviations

Before finalizing the operational steps, conflicts between the PRD and the Software Design Document (SDD) have been resolved as follows:

| Topic | PRD Reference | SDD Reference | Authoritative Decision |
|---|---|---|---|
| **Backbone Architecture** | EfficientNet/ResNet required; ViT optional (§6 F-04) | Standardized frozen DINOv2 ViT (`dinov2_vits14`) + 7-class head (§1.6) | **Reconciled & Extended:** DINOv2 ViT-S/14 frozen baseline delivered for MVP. Advanced modeling (LoRA adaptation, ConvNeXt-Tiny CNN, and ViT+CNN late fusion) completed in Phase 8 without altering baseline configs or checkpoints. |
| **Imbalance Ablation** | 3 strategies on 1 fold, full CV on winner (F-03) | Compare across 5 folds (§3.5); deferred in §8 roadmap | **Reconciled:** MVP baseline trained 5-fold CV using primary `weighted_ce`. Single-fold ablation runner implemented in `trainer.py` satisfies PRD F-03. |
| **Deployment Checkpoint** | Best fold model with its own calibration (§13) | Median OOF-performance fold (§2.5) | **Reconciled:** Served bundle is the top fold selected by inner-validation criterion (max high-risk recall at specificity $\ge 0.80$). Model card explicitly distinguishes single-fold bundle from pooled 5-fold CV metrics. |
| **Data Persistence & Privacy** | UC-02 implies automatic storage after inference | Strict opt-in consent only (§1.6, §3.8) | **Follows SDD:** Strict opt-in user consent. Uploads and predictions remain in memory by default; stored only when user explicitly toggles consent. |
| **High-Risk Specificity** | Point estimates at $\ge 80\%$ specificity (§9) | Sensitivity targets listed without explicit per-class formula (§3.7) | **Follows PRD & SDD:** Threshold search explicitly enforces a hard constraint of per-class specificity $\ge 0.80$. |
| **Users, Roles & Authentication** | Not specified (single anonymous user) | Not specified | **Phase 9 & Phase 11 Extension:** Two personas (`doctor`, `ml_reviewer`) with username/password + 1-click demo sign-in and revocable cookie sessions, implemented in SQLite + Streamlit (Phase 9) and exposed via FastAPI + HttpOnly cookies for the Next.js web frontend (Phase 11). |
| **Visual RAG & Reference Atlas** | Not specified | Optional interpretability extension | **Phase 10 Extension:** Cosine similarity retrieval over L2-normalized 384-d `DINOv2-LoRA` embeddings (`DINOv2Classifier.extract_features`) with strict **`lesion_id` deduplication** and persona-tailored views (Doctor Reference Atlas vs. ML Reviewer Embedding Neighborhood & OOF Counterfactual Inspector). |

---

## 2. Phase-by-Phase Implementation Plan

### Phase 0: Environment, Scaffolding & Configuration (Complete)

#### Step 0.1 — Repository Structure & Packaging
- Setup packaging and environment files:
  - `pyproject.toml` (setuptools build, `src/` layout, pytest config)
  - `requirements.txt` (torch, torchvision, numpy, pandas, scikit-learn, scipy, albumentations, opencv-python-headless, Pillow, PyYAML, streamlit, fastapi, uvicorn, matplotlib, plotly, seaborn, pytest)
  - `README.md` (project overview, dataset instructions, directory map)
  - `configs/config.yaml` (full schema per SDD §10.3)
  - `docs/schema.sql` (complete SQLite DDL with all 4 tables, indexes, cascading deletes)
  - `data/HAM10000/README.md` (download and unpack instructions)

#### Step 0.2 — Domain Types & Exception Hierarchy
- `src/skin_lesion/exceptions.py`: Define `SkinClassifierError`, `DataLoadError`, `SplitIntegrityError`, `TrainingError`, `InferenceError`, `QualityGateError`, `PersistenceError`, `ConfigError`.
- `src/skin_lesion/dataclasses.py`: Define `ImageRecord`, `PredictionResult`, `FoldMetrics`, `CheckpointMetadata`, `HistoryRecord`.

#### Step 0.3 — Configuration Manager & Reproducibility Core
- `src/skin_lesion/config/manager.py`:
  - `ConfigManager.load()`: Read YAML, validate all mandatory sections (`system`, `data`, `model`, `training`, `checkpoint`, `quality_gate`, `evaluation`, `persistence`).
  - `ConfigManager.hash_config()`: Compute SHA-256 hash of canonicalized YAML.
- `src/skin_lesion/utils/reproducibility.py`:
  - `seed_everything(seed=42)`: Set deterministic seeds for Python `random`, `numpy`, `torch` (CPU + CUDA), and set `torch.backends.cudnn.deterministic = True`.
  - DataLoader worker initialization hook (`seed_worker`, `get_generator`).
- `tests/test_config.py`: Unit tests for config loading, validation errors, hashing, and seeding determinism.

---

### Phase 1: Dataset Ingestion & Leakage-Safe Splitting (Complete)

#### Step 1.1 — HAM10000 Loader
- `src/skin_lesion/data/loader.py`:
  - `load_dataset()`: Parse CSV, validate 10,015 records, resolve image paths across both `images_part1` and `images_part2`, check 7 classes, return `List[ImageRecord]`.
  - `get_class_distribution()`: Return sample counts per class.
  - `validate_image_paths()`: Verify every resolved image exists and is decodable.

#### Step 1.2 — Grouped Split Generator & Minority Class Logging
- `src/skin_lesion/data/splits.py`:
  - `generate_outer_folds(df, n_splits=5)`: `StratifiedGroupKFold` grouped on `lesion_id`.
  - `generate_inner_validation(train_df, val_fraction=0.15)`: Carve ~15% disjoint lesion-grouped inner validation split.
  - `validate_split_integrity(train, val, test)`: Assert zero `lesion_id` overlap; raise `SplitIntegrityError` if leakage detected.
  - Log per-class sample counts per fold and split; log warnings if rare classes have low representation.

#### Step 1.3 — PyTorch Dataset Wrapper
- `src/skin_lesion/data/dataset.py`:
  - `HAM10000Dataset(Dataset)`: Wraps records, manages label-to-index mapping, routes `split="train"` to stochastic augmentation and evaluation splits to deterministic preprocessing.

#### Step 1.4 — Dataset Download Script
- `scripts/download_ham10000.py`: Download via `kagglehub`, unpack and sort into `data/HAM10000/`.

#### Step 1.5 — Data Layer Tests
- `tests/test_label_mapping_integrity.py`: 7-class bijective index mapping.
- `tests/test_dataset_resolution.py`: Path resolution, duplicate detection, corrupted metadata rejection.
- `tests/test_zero_lesion_leakage.py`: Cross-split disjointness assertions.
- `tests/test_dataset.py`: Tensor shapes, dtype, and transform routing.

---

### Phase 2: Preprocessing, Augmentation & Quality Gate (Complete)

#### Step 2.1 — DINOv2 Preprocessor & Configurable Options
- `src/skin_lesion/model/preprocessor.py`:
  - Deterministic evaluation transform: Resize shortest edge (256px) $\to$ CenterCrop (224×224) $\to$ ToTensor $\to$ ImageNet normalization.
  - Training transform: RandomResizedCrop, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter.
  - Modular configuration hooks for `hair_removal` and `vignette_crop` flags.
  - `load_image()`: Decode check, format validation (JPEG/PNG), RGB conversion.
- `tests/test_preprocessor.py`: Parity tests, augmentation variation, corrupted/unsupported image rejection.

#### Step 2.2 — Quality Gate (Blur Detection & EXIF Stripping)
- `src/skin_lesion/inference/quality_gate.py`:
  - Magic byte verification (JPEG/PNG).
  - Minimum dimension verification ($\ge 224 \times 224$ pixels) and maximum dimension/pixel caps.
  - EXIF metadata stripping: reconstruct sanitized RGB PIL image with orientation preserved.
  - Laplacian variance blur detection via OpenCV: reject if variance $< 20.0$, warn if $< 35.0$.
  - Returns typed `QualityGateResult` compatible with 4-tuple unpacking.
- `tests/test_quality_gate.py`: Verification on corrupt bytes, tiny images, blur, and EXIF removal.

---

### Phase 3: DINOv2 Model, Calibration & Checkpoint Selection (Complete)

#### Step 3.1 — DINOv2 Classifier
- `src/skin_lesion/model/classifier.py`:
  - Pretrained `dinov2_vits14` visual backbone via `torch.hub`.
  - Freeze backbone parameters (`param.requires_grad = False`).
  - Append 7-class linear head: `nn.Linear(384, 7)`.
  - Forward pass returns unnormalized logits $[B, 7]$ with NaN/Inf detection guards.

#### Step 3.2 — Post-Hoc Temperature Scaling
- `src/skin_lesion/training/calibration.py`:
  - `TemperatureScaler.fit(val_logits, val_labels)`: Minimize negative log-likelihood (NLL) on validation logits via L-BFGS-B (bounds $[0.05, 10.0]$).
  - `apply(logits)`: Scale logits by $1/T$.
  - `get_calibrated_probs(logits)`: Softmax on temperature-scaled logits.
  - `compute_ece(probs, labels, n_bins=15)`: Compute multi-class Expected Calibration Error across 15 equal-width bins.

#### Step 3.3 — Threshold Optimizer with Specificity Constraints
- `src/skin_lesion/training/thresholds.py`:
  - `fit_high_risk_thresholds(val_probs, val_labels, class_names)`:
    - Target: Recall $\ge 0.85$ for `mel` and `bcc`, $\ge 0.70$ for `akiec`.
    - Hard Constraint: Per-class specificity $\ge 0.80$.
    - Fallback: Select threshold maximizing recall subject to specificity $\ge 0.80$.
  - `fit_global_threshold(val_probs, val_labels)`: Calibrate $\tau_{\text{global}}$ to identify low-confidence predictions.

#### Step 3.4 — Inner-Validation Checkpoint Selection Engine
- `src/skin_lesion/training/checkpoint.py`:
  - Selection rule: maximize mean high-risk recall subject to mean high-risk specificity $\ge 0.80$, breaking ties with macro-F1.

#### Step 3.5 — Decision Policy Engine
- `src/skin_lesion/inference/decision_policy.py`:
  - Rank classes in descending order of calibrated probabilities.
  - Global confidence gating: `is_inconclusive = (max(probs) < global_thresh)`.
  - Independent High-Risk Gating: escalate `mel`, `bcc`, `akiec` if $p_c \ge \tau_c$ regardless of class rank.

#### Step 3.6 — Model Bundle Specification & Multi-Backbone Loader
- `src/skin_lesion/model/bundle.py`:
  - Multi-backbone dynamic dispatch (`dinov2_vits14`, `convnext_tiny`).
  - Self-contained serialization: weights, calibration scalar $T$, thresholds, preprocessing config, semver, and SHA-256 hash.

#### Step 3.7 — Prediction Service (Inference Coordinator)
- `src/skin_lesion/inference/prediction_service.py`:
  - Coordinates QualityGate $\to$ Preprocessor $\to$ Classifier $\to$ TemperatureScaler $\to$ DecisionPolicy.

---

### Phase 4: Cross-Validation Training & OOF Artifact Pipeline (Complete)

#### Step 4.1 — DINOv2 Trainer & Imbalance Ablation
- `src/skin_lesion/training/trainer.py`:
  - `compute_class_weights()`, `run_imbalance_ablation()`, AdamW optimizer, and early stopping.

#### Step 4.2 — 5-Fold Cross-Validation Pipeline & Checkpoint Export
- `scripts/train.py`:
  - Complete 5-fold CV runner with leakage-safe inner-validation threshold policies.
  - Exports top-performing validation bundle to `artifacts/baseline/bundles/model_bundle.pth` and fold checkpoints to `artifacts/baseline/checkpoints/`.

#### Step 4.3 — Out-of-Fold (OOF) Prediction Artifact Serialization
- `src/skin_lesion/training/oof_recorder.py`:
  - Schema-validated Parquet and CSV exports across all 10,015 images with zero leakage.

#### Step 4.4 — Training Smoke Test
- `tests/test_training_pipeline_smoke.py`:
  - Lightweight synthetic dataset smoke test validating multi-fold execution and checkpoint resume.

---

### Phase 5: Evaluation Metrics, OOF Analysis & Model Card (Complete)

#### Step 5.1 & 5.2 — OOFEvaluator & Lesion-Grouped Bootstrap CIs
- `src/skin_lesion/evaluation/oof.py`:
  - Comprehensive metrics: per-class recall, precision, F1, specificity, ROC/PR curves, ECE, `mel`-vs-`nv` confusion rates.
  - 1,000-iteration lesion-cluster bootstrap confidence intervals.

#### Step 5.3 — Offline Evaluation CLI Script
- `scripts/evaluate.py`:
  - CLI runner exporting `artifacts/reports/oof_evaluation.json`.

#### Step 5.4 — Automated Model Card Generator
- `src/skin_lesion/evaluation/model_card.py` & `scripts/generate_model_card.py`:
  - Generates `artifacts/model_cards/model_card.md` covering intended use, caveats, data representation, and 5-fold evaluation.

---

### Phase 6: Persistence DAL, Audit Logging & Retention Policy (Complete)

#### Step 6.1 — SQLite Connection Manager with Strict Foreign Keys
- `src/skin_lesion/persistence/connection.py`: WAL mode + mandatory `PRAGMA foreign_keys = ON;`.

#### Step 6.2 — Private EXIF-Sanitized Image Store
- `src/skin_lesion/persistence/image_store.py`: Sanitized RGB PNG storage in `data/sanitized_images/` with UUID keys.

#### Step 6.3 — Prediction Repository for All Entities
- `src/skin_lesion/persistence/repository.py`: Atomic transactions, audit event logging, and cascade deletes.

#### Step 6.4 — History Manager with Opt-In Consent & Automated Retention
- `src/skin_lesion/persistence/history.py`: Strict opt-in consent enforcement, 90-day retention purge, and startup lifecycle hook.

---

### Phase 7: Streamlit UI Dashboard & Usability Milestone (Complete)

#### Step 7.1 — Main App Shell & Automated Lifecycle Hook
- `src/skin_lesion/app/streamlit_app.py`, `scripts/run_app.py`, `src/skin_lesion/app/styles/theme.css`:
  - Responsive wide layout with dark modern aesthetic and sidebar navigation across all four pages.
  - Persistent non-diagnostic disclaimer banner and real-time model bundle status indicator.
  - Automated 90-day retention cleanup hook executed at startup.

#### Step 7.2 — Upload & Triage View
- `src/skin_lesion/app/pages/upload.py`, `src/skin_lesion/app/components.py`:
  - Drag-and-drop JPEG/PNG upload with pre-inference quality gate inspection (blur score, resolution, format).
  - Side-by-side presentation of sanitized image and ranked class probabilities.
  - Independent high-risk escalation banners for `mel`, `bcc`, and `akiec` regardless of rank order.
  - Inconclusive warning banner for low-confidence inputs.
  - Opt-in consent checkbox required before saving any case to persistent history.

#### Step 7.3 — Metrics, Model Card & History Views
- `src/skin_lesion/app/pages/metrics.py`: Interactive Plotly confusion matrix (raw/normalized toggle), per-class clinical metrics table (high-risk first), ROC/PR curves, calibration plots, and false-negative melanoma gallery.
- `src/skin_lesion/app/pages/model_card.py`: Dynamic viewer for `model_card.md`.
- `src/skin_lesion/app/pages/history.py`: Paginated audit log of saved cases with filters, thumbnail previews, confidence breakdown, and individual deletion.

#### Step 7.4 — Usability Protocol & End-to-End Milestone
- `tests/test_e2e_workflow.py`: End-to-end integration test validating upload $\to$ gate $\to$ prediction $\to$ independent flags $\to$ opt-in save $\to$ database retrieval $\to$ deletion.
- `docs/usability_evaluation.md`: Scripted usability review protocol for 3 external clinical reviewers.
- `docs/quality_gate_calibration.md`: Empirical calibration of blur and resolution thresholds.

---

### Phase 8: Advanced Modeling & Ensembling (Complete)

#### Step 8.1 — Parameter-Efficient Fine-Tuning (DINOv2-LoRA)
- `configs/config_lora.yaml`, `artifacts/lora/`:
  - LoRA adaptation ($r=8, \alpha=16$) on attention QKV layers of top 4 transformer blocks (51,847 trainable parameters, 0.23% of total).
  - Reaches **70.02% Top-1 Accuracy**, **0.5786 Macro-F1**, and **69.19% High-Risk Sensitivity** at 90% specificity (+9.72% over baseline).

#### Step 8.2 — Modern Convolutional Backbone (ConvNeXt-Tiny)
- `src/skin_lesion/model/classifier.py`, `configs/config_convnext.yaml`, `artifacts/convnext/`:
  - 5-fold cross-validation with ConvNeXt-Tiny (frozen backbone + Stage 3 fine-tuned + 7-class linear head).
  - Reaches **69.28% Top-1 Accuracy** and drops Melanoma-Nevus confusion rate to **12.89%**.

#### Step 8.3 — ViT + CNN Late Fusion Ensemble Pipeline
- `scripts/ensemble.py`, `configs/config_ensemble.yaml`, `artifacts/ensemble/`:
  - Late-fusion soft voting combining DINOv2-LoRA and ConvNeXt-Tiny across all 10,015 OOF samples.
  - Establishes project state-of-the-art: **73.30% Top-1 Accuracy** (+7.78% vs baseline), **72.38% Balanced Accuracy** (+7.73%), **88.88% Top-2 Accuracy**, **0.6145 Macro-F1** (+21.4% relative gain), and **88.52% BCC Recall**.

#### Step 8.4 — Visual Telemetry & Pareto Optimization Dashboards
- `src/skin_lesion/visualization/training_visualizer.py`:
  - 4-panel training progression curves, normalized confusion matrices, multi-class ROC & PR curves, and ensemble blend weight sweep ($w_{\text{ViT}}$ vs $w_{\text{CNN}}$).

---

### Phase 9: Dual Personas, Authentication & Role-Scoped Case History / Audit (Complete)

**Goal:** Turn the single-user research workspace into a two-persona workstation — a **Doctor** who triages and keeps their own case notes, and an **ML Reviewer** who inspects model telemetry and adjudicates every saved case — without leaving Streamlit + SQLite.

**Out of scope for Phase 9:** Visual RAG / FAISS, VLM/LLM copilot, longitudinal multi-visit tracking, external identity providers (OAuth/OIDC). *(Note: FastAPI and Next.js were out of scope for Phase 9 and subsequently delivered in Phase 11.)*

#### Step 9.0 — Codebase Findings Driving the Design

Inspection of `docs/schema.sql`, `src/skin_lesion/persistence/`, `src/skin_lesion/app/`, and `tests/` (rev `b1d587c`) surfaced constraints the plan must respect:

| # | Finding | Location | Consequence for Phase 9 |
|:-:|---|---|---|
| F1 | `initialize_schema()` replays `docs/schema.sql` via `executescript`; every statement is `CREATE … IF NOT EXISTS`. | `connection.py` L69–77 | Adding columns to `CREATE TABLE predictions` will **not** reach existing DBs, and any new `CREATE INDEX … (user_id)` would **crash startup** on a legacy DB (`no such column`). Migrations must run **before** the DDL replay. |
| F2 | `audit_events.event_type` has a `CHECK (… IN ('saved','viewed','deleted','expired'))`. | `schema.sql` L39–40 | New event types (`note_added`, `review_submitted`) require a SQLite **table rebuild** (CHECKs cannot be altered), which needs `PRAGMA foreign_keys = OFF` *outside* a transaction. |
| F3 | The local DB (`data/skin_classifier.db{,-wal,-shm}`) currently has 0 saved predictions (only 1 `model_versions` row). | `data/skin_classifier.db{,-wal,-shm}` | Per **D2**, any unattributed (`user_id IS NULL`) legacy prediction rows found during v1→v2 migration are purged rather than retained; `migrations.py` still performs a safe schema upgrade so existing DB files never fail on startup. |
| F4 | History page runs raw, **unscoped** SQL for KPI cards and class counts. | `pages/history.py` L22–32 | Would leak cross-user totals to doctors. Replace with a scoped `HistoryManager.summary_counts(actor)`. |
| F5 | `_build_where` appends the `max_confidence` clause **twice**. | `repository.py` L171–173 & L179–181 | Harmless today; fix while adding new filter keys and `p.`-qualified columns for joins. |
| F6 | `blur_score`, `config_hash`, and latency are not persisted (`config_hash` only lives in the `saved` audit JSON); `analysis_view()` returns `None` for them on saved cases. | `history.py` L90–97, `context.py` L72–78 | Reviewer queue cannot show telemetry for saved cases → add nullable telemetry columns to `predictions`. |
| F7 | `PredictionResult` carries no decision thresholds; they live on `ModelBundle` (`global_confidence_threshold`, `high_risk_thresholds`, `temperature`, `use_lora`, `lora_rank`, `backbone_name`). The served bundle is single-backbone; ensemble fusion exists only offline (Phase 8). | `dataclasses.py`, `model/bundle.py` L16–38 | Reviewer "DecisionPolicy trace" is reconstructed from `service.model_bundle` via a policy-owned `explain()` method; ensemble breakdown is shown as "N/A — single-backbone bundle; see Metrics for offline ensemble". |
| F8 | `main()` loads the model bundle before any page logic; session keys in use: `derma_analysis`, `derma_prediction`, `last_saved_digest`, `case_consent_*`, `history_page`, `history_filter_signature`, `history_viewed_*`, `confirm_delete_*`, `derma_navigation`. | `streamlit_app.py`, pages | Auth gate must run right after `set_page_config`/theme and **before** bundle loading; sign-in/sign-out must wipe all of these keys; nav radio key must be role-scoped (option lists differ per role). |
| F9 | `ConfigManager` validates a fixed `MANDATORY_SECTIONS` list; `persistence` already lives in `config.yaml`. | `config/manager.py` | New `auth` section is **optional** (validated only if present) so `config_lora.yaml` / `config_convnext.yaml` keep loading. Note: editing `config.yaml` changes its SHA-256 for *future* runs only; served bundles keep their stamped hash. |
| F10 | `HistoryRecord` / `PredictionResult` are constructed positionally/by keyword across tests. | `tests/test_repository.py`, `test_history_manager.py`, `test_e2e_workflow.py` | New `HistoryRecord` fields must be **optional with `None` defaults** to stay backward compatible. |

#### Step 9.1 — Schema v2 & Idempotent, Versioned Migration

- **`docs/schema.sql`** becomes the authoritative **v2** DDL for fresh installs (tables + all indexes). A frozen copy of the current file is saved as `tests/fixtures/schema_v1.sql` for migration tests.
- **New / changed tables (v2):**

```sql
CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,                       -- uuid4 hex
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE
                  CHECK (length(username) BETWEEN 3 AND 32),
    password_hash TEXT NOT NULL,                          -- 'pbkdf2_sha256$<iters>$<salt_b64>$<hash_b64>' or '!' (unusable, demo)
    role          TEXT NOT NULL CHECK (role IN ('doctor','ml_reviewer')),
    display_name  TEXT,
    is_demo       INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0,1)),
    created_at    TEXT NOT NULL,
    last_login_at TEXT
);

-- predictions: new nullable columns (nullable so fresh and migrated schemas are identical;
-- ownership is enforced as REQUIRED for new saves in HistoryManager)
--   user_id     TEXT REFERENCES users(user_id)
--   blur_score  REAL
--   config_hash TEXT
--   latency_ms  REAL CHECK (latency_ms IS NULL OR latency_ms >= 0)

-- audit_events (rebuilt): expanded event types + actor attribution
CREATE TABLE IF NOT EXISTS audit_events (
    event_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    event_type    TEXT NOT NULL CHECK (event_type IN
        ('saved','viewed','deleted','expired','note_added','review_submitted')),
    event_at      TEXT NOT NULL,
    actor_user_id TEXT,                                   -- NULL = legacy / unattributed
    actor_role    TEXT CHECK (actor_role IS NULL OR actor_role IN ('doctor','ml_reviewer','system')),
    details_json  TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (actor_user_id) REFERENCES users(user_id)
);

-- Persona annotations: append-only, never mutate predictions. "Current" = latest row per (prediction_id, review_kind).
CREATE TABLE IF NOT EXISTS case_reviews (
    review_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id      TEXT NOT NULL,
    author_user_id     TEXT NOT NULL,
    author_role        TEXT NOT NULL CHECK (author_role IN ('doctor','ml_reviewer')),
    review_kind        TEXT NOT NULL CHECK (review_kind IN ('clinical_note','ml_review')),
    clinical_notes     TEXT CHECK (clinical_notes IS NULL OR length(clinical_notes) <= 4000),
    review_status      TEXT CHECK (review_status IS NULL OR review_status IN
                           ('confirmed','disagree','uncertain','excluded')),
    reviewer_label     TEXT CHECK (reviewer_label IS NULL OR reviewer_label IN
                           ('akiec','bcc','bkl','df','mel','nv','vasc','indeterminate')),
    failure_mode_tags_json TEXT NOT NULL DEFAULT '[]',   -- e.g. ["blur","hair_occlusion","mel_nv_confusion","ood"]
    failure_mode_notes TEXT CHECK (failure_mode_notes IS NULL OR length(failure_mode_notes) <= 4000),
    created_at         TEXT NOT NULL,
    CHECK (
        (review_kind = 'clinical_note' AND author_role = 'doctor'
            AND clinical_notes IS NOT NULL AND review_status IS NULL AND reviewer_label IS NULL)
     OR (review_kind = 'ml_review' AND author_role = 'ml_reviewer'
            AND review_status IS NOT NULL AND clinical_notes IS NULL)
    ),
    FOREIGN KEY (prediction_id)  REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (author_user_id) REFERENCES users(user_id)
);

-- Authentication events have no case, so they live outside audit_events.
CREATE TABLE IF NOT EXISTS auth_events (
    event_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      TEXT REFERENCES users(user_id),         -- NULL when username is unknown
    username     TEXT,                                    -- normalized attempted username
    event_type   TEXT NOT NULL CHECK (event_type IN
        ('registered','login','demo_login','login_failed','logout')),
    event_at     TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
);

-- Server-validated browser cookie sessions (opaque random token -> SHA-256 hash stored in DB).
CREATE TABLE IF NOT EXISTS user_sessions (
    session_token_hash TEXT PRIMARY KEY,                  -- SHA-256 hex of opaque browser cookie token
    user_id            TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at         TEXT NOT NULL,
    expires_at         TEXT NOT NULL,
    revoked_at         TEXT
);

CREATE INDEX IF NOT EXISTS idx_predictions_user_created ON predictions(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audit_actor ON audit_events(actor_user_id, event_at);
CREATE INDEX IF NOT EXISTS idx_case_reviews_case_kind ON case_reviews(prediction_id, review_kind, review_id);
CREATE INDEX IF NOT EXISTS idx_auth_events_user_time ON auth_events(username, event_at);
CREATE INDEX IF NOT EXISTS idx_user_sessions_user ON user_sessions(user_id, expires_at);
```

- **New module `src/skin_lesion/persistence/migrations.py`** (`SCHEMA_VERSION = 2`), called by `SQLiteConnectionManager.initialize_schema()` in this order:
  1. Read `PRAGMA user_version`. If `>= 2` → skip to step 4.
  2. If the DB is **fresh** (no `predictions` table) → nothing to migrate.
  3. If **legacy v1** (tables exist, `user_version = 0`, `predictions` lacks `user_id`):
     - `PRAGMA foreign_keys = OFF` (outside any transaction) → `BEGIN IMMEDIATE` → re-check `user_version` under the write lock (guards a concurrent CLI + app start).
     - **Per D2 (Fresh DB / Purge Pre-v2 Cases):** delete any pre-v2 unowned rows (`DELETE FROM audit_events; DELETE FROM prediction_probabilities; DELETE FROM predictions;`) so every v2 case is strictly user-owned, while keeping registered `model_versions` intact.
     - `CREATE TABLE users …`; then `ALTER TABLE predictions ADD COLUMN …` for each missing column (`user_id`, `blur_score`, `config_hash`, `latency_ms` — guarded by `PRAGMA table_info`, so each step is individually idempotent).
     - Rebuild `audit_events` with the expanded `CHECK` constraint and `actor_user_id` / `actor_role` columns.
     - Create `case_reviews`, `auth_events`, and `user_sessions`.
     - `PRAGMA foreign_key_check` must return zero rows, else `ROLLBACK` and raise `PersistenceError`.
     - `PRAGMA user_version = 2` → `COMMIT`; `finally:` restore `PRAGMA foreign_keys = ON` and re-assert it equals 1.
  4. Replay `docs/schema.sql` (now a no-op for tables, creates any missing indexes) and set `user_version = 2` for fresh DBs.

#### Step 9.2 — Password Hashing & `UserRepository`

- **New `src/skin_lesion/persistence/security.py`** (stdlib only):
  - `hash_password(password, iterations=600_000) -> str` — 16-byte `secrets.token_bytes` salt, PBKDF2-HMAC-SHA256, encoded `pbkdf2_sha256$<iters>$<salt_b64>$<hash_b64>`.
  - `verify_password(password, encoded) -> bool` — `hmac.compare_digest`; any string starting with `!` or malformed never verifies.
  - `needs_rehash(encoded, iterations)`; `validate_username()` (`^[a-z0-9_.-]{3,32}$`, lower-cased); `validate_password()` (min 8, **max 128** chars to bound hashing cost).
- **New `src/skin_lesion/persistence/users.py` — `UserRepository(connection_manager, hash_iterations)`:**
  - `register(username, password, role, display_name=None) -> UserRecord` (raises `DuplicateUserError` on case-insensitive clash; `ValueError` on invalid role/username/password); writes `auth_events('registered')`.
  - `authenticate(username, password) -> Optional[UserRecord]` — runs a dummy hash for unknown users (uniform timing), updates `last_login_at`, logs `login` / `login_failed`, upgrades hash if `needs_rehash`.
  - `is_locked_out(username, max_failed, window_s)` — counts recent `login_failed` rows in `auth_events` (cross-session throttle).
  - `get_by_id`, `get_by_username`, `ensure_demo_users() -> dict[role, UserRecord]` (idempotent `INSERT OR IGNORE` of `demo_doctor` / `demo_reviewer`, `is_demo = 1`, unusable `'!'` password so the password form can never log into them), `record_auth_event(...)`.
  - **Cookie session management (`user_sessions`):**
    - `create_session(user_id, ttl_days=7) -> str` — generates a 32-byte `secrets.token_urlsafe(32)` token, stores only its SHA-256 hex digest in `user_sessions` with `expires_at`, and returns the raw token for the browser cookie.
    - `resolve_session(raw_token) -> Optional[UserRecord]` — hashes `raw_token`, looks up an unrevoked, non-expired row in `user_sessions` joined to `users`, and returns the `UserRecord` (or `None`).
    - `revoke_session(raw_token)` & `purge_expired_sessions()` — revokes on logout and cleans up expired session rows during retention cleanup.
- **Domain types (`dataclasses.py`):** `Role = Literal["doctor", "ml_reviewer"]`; frozen `UserRecord(user_id, username, role, display_name, is_demo, created_at, last_login_at)` — **never carries the password hash**; `CaseReview`; `HistoryRecord` gains optional `user_id`, `owner_username`, `blur_score`, `config_hash`, `latency_ms`, `review_status`, `reviewer_label` (all default `None`).
- **Exceptions (`exceptions.py`):** `AuthenticationError`, `AuthorizationError`, `DuplicateUserError` (all subclass `SkinClassifierError`).

#### Step 9.3 — Actor-Aware Repository & Role-Scoped `HistoryManager`

Authorization lives in the **service layer** (`HistoryManager`), not only in the UI, so a stale session key or a page bug cannot leak another user's cases.

- **`PredictionRepository`:**
  - `insert_prediction(record, audit_details, actor=None, clinical_note=None)` — one transaction: prediction (+ `user_id` + telemetry) → probabilities → `saved` audit (with actor) → optional `case_reviews` clinical note + `note_added` audit.
  - `_insert_audit(conn, …, actor_user_id, actor_role)`; `AUDIT_EVENT_TYPES` extended.
  - `_build_where` gains `user_id`, `model_version`, `risk_flag` (`EXISTS (SELECT 1 FROM json_each(p.risk_flags_json) WHERE value = ?)`), `review_status` (incl. `'unreviewed'` → no `ml_review` row), `owner_username`, `quality_warning`; all columns `p.`-qualified; duplicate `max_confidence` clause removed (F5).
  - `list_predictions` / `count_predictions` `LEFT JOIN` the latest `ml_review` per case and `users` for `owner_username`.
  - `summary_counts(filters)` → total / high-risk / inconclusive / per-class / unreviewed (replaces raw SQL in `history.py`, F4).
  - `distinct_model_versions()`, `insert_review(...)`, `list_reviews(prediction_id, kind=None)`, `list_audit_events(prediction_id)` joined with `users.username`, `list_auth_events(limit)`.
- **`HistoryManager`** — every read/write takes `actor: UserRecord`:
  - `save_prediction(result, image, consent_given, actor, latency_s=None, clinical_note=None)` — actor required; image cleanup on failure unchanged.
  - `list_history(actor, **filters)` / `count_history(actor, **filters)` / `summary_counts(actor, **filters)` — **doctor:** `user_id` forced to `actor.user_id` (owner filters from a doctor raise `AuthorizationError`); **ml_reviewer:** all saved cases across users, all filters allowed.
  - `get_case(actor, prediction_id)` → `None` if a doctor is not the owner (does not reveal existence).
  - `record_view(actor, prediction_id, surface)`, `delete_record(actor, prediction_id)` (owner doctor only — D3), `add_clinical_note(actor, …)` (owner doctor only), `submit_review(actor, prediction_id, status, reviewer_label, tags, notes)` (ml_reviewer only), `list_reviews(actor, prediction_id)` (doctors see only clinical notes — D4).
  - `run_retention_cleanup()` stays actor-less (system); `case_reviews` rows cascade with their prediction, consistent with the 90-day policy.
- `persistence/__init__.py` exports `UserRepository`, `build_persistence`.

#### Step 9.4 — Persistence Wiring & Auth Configuration

- **`history.py`:** new `build_persistence(persistence_cfg, auth_cfg, base_dir) -> PersistenceServices(db, history, users)` sharing **one** `SQLiteConnectionManager` (migration runs once); `build_history_manager()` kept as a thin wrapper for existing callers/tests; `ensure_demo_users()` invoked when demo accounts are enabled.
- **`app/services.py`:** `get_persistence()` (`st.cache_resource`) replaces the body of `get_history_manager()`; add `get_user_repository()`. Optional `DERMAAI_DB_PATH` env override for tests/demos.
- **`configs/config.yaml`** — new optional section (validated by `ConfigManager` only when present):

```yaml
auth:
  demo_accounts_enabled: true          # 1-click Demo Doctor / Demo ML Reviewer
  self_registration_enabled: true
  self_registration_roles: ["doctor", "ml_reviewer"]
  password_min_length: 8
  pbkdf2_iterations: 600000
  max_failed_attempts: 5
  lockout_window_seconds: 300
  cookie_name: "derma_session"
  cookie_ttl_days: 7
```

#### Step 9.5 — Authentication Gate, Cookie Persistence & Session State

- **New `src/skin_lesion/app/auth.py`:**
  - `AUTH_KEY = "derma_auth_user"` holding a plain dict `{user_id, username, role, display_name, is_demo, signed_in_at}` (no password hash).
  - **Browser cookie persistence (per D6):**
    - **Reading:** on startup when `st.session_state.get(AUTH_KEY)` is missing, read `st.context.cookies.get(cookie_name)` (with fallback to `CookieManager` / component state if present), call `users_repo.resolve_session(token)`, and if valid, populate `st.session_state[AUTH_KEY]` so page refreshes keep the user signed in.
    - **Writing / Clearing:** on sign-in, issue `token = users_repo.create_session(user.user_id, ttl_days)` and write the `derma_session` browser cookie (`SameSite=Lax`, `Path=/`, `Max-Age`); on sign-out, call `users_repo.revoke_session(token)` and expire the browser cookie (`Max-Age=0`). Cookie read/write is wrapped behind a small `_CookieStore` helper so `AppTest` and unit tests work deterministically without a live browser DOM.
  - `current_user(users_repo=None, auth_cfg=None)`, `require_role(*roles)` (renders an access-denied notice and `st.stop()`s — defense in depth for every page).
  - `sign_in(user, users_repo, auth_cfg)` — **clears the whole `st.session_state` first** (prevents carry-over of a previous user's `derma_prediction` / `derma_analysis`), creates and sets the session cookie, stores `AUTH_KEY`, and reruns.
  - `sign_out(users_repo, auth_cfg)` — logs `logout`, revokes the DB session token, expires the browser cookie, runs `st.session_state.clear()`, and triggers `st.rerun()`.
  - `render_auth_gate(users_repo, auth_cfg)` — centered card with tabs **Sign in** / **Register** (`st.form`, `type="password"`, generic *"Invalid username or password"*, lockout message) and, when enabled, two prominent buttons **Demo Doctor** / **Demo ML Reviewer** (calls `ensure_demo_users()` → `demo_login` event → `sign_in`). A short caption explains demo accounts are shared and data may be visible to other demo viewers.
- **`streamlit_app.py`:** after `set_page_config` + `inject_theme`, `user = current_user(users_repo, auth_cfg)` (which transparently restores from cookie if valid); if `None` → `render_auth_gate(...)`; `st.stop()` (model bundle is not loaded for anonymous visitors).
- **`context.py`:** `set_upload_context` / `set_history_context` stamp `owner_user_id`; `current_context()` returns `None` if the stamp ≠ signed-in user; `analysis_view()` fills `blur_score`, `config_hash`, `latency_ms`, `owner_username` from persisted records (F6); new `clear_analysis_state()` helper for explicit resets.

#### Step 9.6 — Persona-Aware Sidebar & Navigation

- Replace the flat `PAGES` dict with a registry keyed by stable page IDs:

| Page ID | Doctor label | ML Reviewer label | Module |
|---|---|---|---|
| `triage` | Upload & Triage | Inference Lab | `pages/upload.py` |
| `cases` | My Case History | Review Queue | `pages/history.py` |
| `evidence` | Model Evidence (summary) | Metrics & Audit (full) | `pages/metrics.py` |
| `model_card` | Model Card | Model Card | `pages/model_card.py` |

- Nav radio key becomes `derma_navigation_<role>`; router dispatches by page ID and passes `user` to every page.
- Sidebar user card: display name, `@username`, role badge (`.role-badge.doctor` teal / `.role-badge.ml_reviewer` violet in `theme.css`), "Demo" tag, **Sign out** button; existing active-analysis and system-status blocks retained. `components.render_page_header` shows the persona label.

#### Step 9.7 — Upload & Triage Persona Views (`pages/upload.py`, `components.py`)

- `render(service, history_manager, user)`; shared upload → quality gate → cached inference flow unchanged; result rendering split into `_render_doctor_result()` and `_render_reviewer_telemetry()`.
- **Doctor view:** predicted class (or *Inconclusive — clinician review required*), confidence, `risk_flags` banners, QualityGate **Pass / Borderline focus** (no raw score), top-3 classes, and a deterministic `plain_language_takeaway(view) -> str` (template-based, unit-tested, always ends with the non-diagnostic disclaimer). Save block: consent checkbox + optional **Clinical note** `text_area` (≤ 4,000 chars) → `save_prediction(..., actor=user, latency_s=elapsed, clinical_note=...)`.
- **ML Reviewer view:** QualityGate blur score vs. `blur_threshold` / `blur_warning_threshold` and resolution; **DecisionPolicy trace** table from new `DecisionPolicy.explain(probs, global_threshold, high_risk_thresholds)` (same comparison operators as `decide()` so UI cannot drift): max-prob vs. τ_global → inconclusive trigger, each `p_c` vs. τ_c → flag triggered; full calibrated probability table + chart; bundle panel (`backbone_name`, LoRA rank/alpha if `use_lora`, temperature, `class_order`, `model_version`, full `config_hash`, bundle metadata/fold); ensemble breakdown → "N/A — single-backbone served bundle" (F7); latency (ms) and device.
- **"View as Doctor" toggle** (reviewer only, session key `reviewer_preview_as_doctor`) renders the doctor view read-only; it never changes permissions or ownership.

#### Step 9.8 — Case History & Review Queue (`pages/history.py`)

- `render(manager, user)` → `_render_my_cases(manager, user)` or `_render_review_queue(manager, user)`; shared pagination/case-detail helpers; all counts from `summary_counts(actor)` (F4).
- **Doctor — My Case History:** KPI cards (my saved, my high-risk, my inconclusive, expiring ≤ 14 days); table (case ID, date, class, confidence / inconclusive, risk flags, **retention expiry**, latest note snippet); case detail with image, analysis context, clinical-note timeline + "Add note", own case audit trail, delete (own cases only).
- **ML Reviewer — Review Queue:** filters for `inconclusive` (any/yes/no), `risk_flags` (multiselect mel/bcc/akiec/any), `model_version` (from `distinct_model_versions()`), `review_status` (unreviewed/confirmed/disagree/uncertain/excluded), owner, date range, QG warning; default sort "needs attention" (unreviewed + risk-flagged first). Columns add owner, review status, reviewer label, blur score, short `config_hash`. Case detail: persisted telemetry, full probabilities, image, doctor's clinical notes (read-only), review history, **review form** (status, `reviewer_label`, failure-mode tags, `failure_mode_notes`) → `submit_review()`; full audit trail with actor username + role. `st.download_button` CSV export of the filtered queue (no images).
- Session keys namespaced by role (`history_page_<role>`, `history_filter_signature_<role>`).

#### Step 9.9 — Metrics & Audit Gating (`pages/metrics.py`)

- **Doctor — Model Evidence:** current-analysis summary, headline pooled OOF metrics (balanced accuracy, high-risk sensitivity with CIs), deployed bundle identity, limitations + disclaimer. Confusion matrix, ROC/PR, calibration, and FN galleries are hidden.
- **ML Reviewer — Metrics & Audit:** existing full page unchanged, plus **Review Analytics** (status distribution, reviewer-label vs. predicted-class agreement, per-`model_version` counts, failure-mode tag frequency — labelled *"adjudicated saved cases, not validated ground truth; never mixed with OOF metrics"*) and an **Access Log** expander (`auth_events`, latest 200).
- Case audit section uses `HistoryManager` scoped methods instead of `repository` directly.

#### Step 9.10 — Tests & Verification

| Suite | Coverage |
|---|---|
| `tests/test_security.py` (new) | Encoding format; unique salts; verify ok/wrong/tampered; `'!'` & malformed never verify; max length; `needs_rehash`. |
| `tests/test_user_repository.py` (new) | Register; case-insensitive duplicate rejected; invalid role rejected by repository **and** by DB `CHECK` (raw insert); authenticate success / wrong password / unknown user; demo users cannot password-login; `ensure_demo_users` idempotent; `last_login_at` + `auth_events` written; lockout window; `UserRecord` has no hash attribute; cookie session lifecycle (`create_session`, `resolve_session`, expiry, `revoke_session`). |
| `tests/test_schema_migration.py` (new) | Build v1 DB from `tests/fixtures/schema_v1.sql` + pre-v2 rows → `initialize_schema()`: new columns/tables (`users`, `case_reviews`, `auth_events`, `user_sessions`) exist, `user_version = 2`, pre-v2 unowned predictions purged per D2 while `model_versions` preserved, `foreign_key_check` empty, `PRAGMA foreign_keys = 1` afterwards, re-run idempotent, injected mid-migration failure rolls back cleanly, fresh-v2 and migrated-v2 schemas equivalent (`PRAGMA table_info` per table). |
| `tests/test_foreign_keys_v2.py` (new) | Unknown `predictions.user_id` rejected; `case_reviews` with unknown prediction/author rejected; `case_reviews` kind/role `CHECK` enforced; deleting a prediction cascades `case_reviews` + `audit_events`; deleting a user cascades `user_sessions`. |
| `tests/test_role_scoped_history.py` (new) | Doctor A sees only own cases; doctor B gets `None` / `AuthorizationError` on A's case (get, delete, note); reviewer sees all cases across doctors and filters by `inconclusive`, `risk_flag`, `model_version`, `review_status` (incl. `unreviewed`), and `owner_username`; scoped `summary_counts`; doctor cannot `submit_review`, reviewer cannot `add_clinical_note` or delete a doctor's case; latest review wins; audit rows carry `actor_user_id/actor_role`; save-with-note atomic (forced note failure ⇒ no prediction row, image removed). |
| `tests/test_app_auth.py` (new, `streamlit.testing.v1.AppTest`, services monkeypatched to a tmp DB, no bundle) | Anonymous → only login/demo UI, no nav; Demo Doctor → doctor labels; Demo ML Reviewer → reviewer labels; valid session cookie token auto-restores signed-in user across fresh session; revoked/expired cookie falls back to login gate; failed login shows generic error; sign-out revokes session and clears `derma_auth_user` and `derma_analysis`; injected doctor session cannot render Review Queue. |
| Pure-function tests | `DecisionPolicy.explain()` agrees with `decide()` on random probability vectors; `plain_language_takeaway()` for confident / inconclusive / risk-flagged cases; page registry per role. |
| Existing suites updated | `test_persistence_connection` (new tables, `user_version`), `test_repository`, `test_history_manager`, `test_e2e_workflow` (pass an actor), `test_app_context` (owner stamp, persisted telemetry). |

- **Manual verification:** run app against `data/skin_classifier.db` → confirm automatic v2 migration, cookie persistence across browser refresh, and both demo personas end-to-end (upload → save with note → review → audit trail → sign-out clears cookie).

#### Step 9.11 — Documentation

- Update `README.md` (personas, demo sign-in, cookie session notes), `docs/schema.sql` header comment (v2, migration notes), `docs/usability_evaluation.md` (persona-specific scripts), and add `docs/auth_and_roles.md` (role/permission matrix, hashing parameters, cookie token lifecycle, migration procedure).

#### Step 9.12 — Resolved Design Decisions (Signed Off)

| ID | Decision | Approved Choice |
|:-:|---|---|
| D1 | May anyone self-register as `ml_reviewer`? | **Approved (Recommended):** Yes for portfolio/demo accessibility, configurable via `auth.self_registration_roles`. |
| D2 | Legacy pre-v2 cases (no owner) | **Approved:** Local DB is fresh (0 saved predictions); migration purges any pre-v2 unowned prediction rows so all v2 cases are strictly user-attributed. |
| D3 | Can ML Reviewers save / delete cases? | **Approved (Recommended):** Save: yes (owned by them). Delete: no — only the owning doctor or retention cleanup. |
| D4 | Do doctors see ML review outcomes on their cases? | **Approved (Recommended):** No (hidden in this phase to keep the clinical workflow clean). |
| D5 | Audit rows on case deletion | **Approved (Recommended):** Keep `ON DELETE CASCADE` (privacy-consistent; matches `test_delete_cascades`). |
| D6 | Session persistence across page refresh | **Approved:** Persist via browser cookie (`derma_session`) storing an opaque random token validated against `user_sessions` (SHA-256 token hash + expiry/revocation in SQLite). |

#### Phase 9 Permission Matrix

| Capability | Anonymous | Doctor | ML Reviewer |
|---|:-:|:-:|:-:|
| Run inference | ❌ | ✅ | ✅ |
| Save case (with consent) | ❌ | ✅ own | ✅ own |
| Clinical notes | ❌ | ✅ own cases | 👁 read-only |
| View saved cases | ❌ | Own only | All saved cases |
| Submit ML review / reviewer label | ❌ | ❌ | ✅ |
| Delete case | ❌ | Own only | ❌ |
| Full telemetry / CV-OOF audit views | ❌ | ❌ (summary only; reviewer can preview doctor view) | ✅ |
| Access log (`auth_events`) | ❌ | ❌ | ✅ |

```mermaid
flowchart TD
    A["Visitor opens app"] --> B{"derma_auth_user in session or valid derma_session cookie?"}
    B -- No --> C["Auth gate: Sign in / Register / Demo buttons"]
    C -->|"authenticate() or demo_login"| D["sign_in(): clear session, issue DB session + cookie, store user"]
    D --> B
    B -- Yes --> E{"role"}
    E -- doctor --> F["Upload & Triage · My Case History · Model Evidence · Model Card"]
    E -- ml_reviewer --> G["Inference Lab · Review Queue · Metrics & Audit · Model Card"]
    F --> H["HistoryManager(actor) enforces ownership"]
    G --> H
    H --> I[("SQLite v2: users · user_sessions · predictions · case_reviews · audit_events · auth_events")]
```

---

### Phase 10: Visual RAG Atlas & Persona-Tailored Nearest-Neighbor Retrieval (Complete)

**Goal:** Provide a transparent **Visual Reference Atlas** lookup over 384-dimensional L2-normalized **DINOv2-LoRA** embeddings (`DINOv2Classifier.extract_features`), strictly deduplicated by `lesion_id` and tailored to each persona. The code calls this Visual RAG, but currently implements retrieval only: no generative model consumes the results, and the index uses NumPy rather than FAISS.

#### Step 10.1 — Visual RAG Engine & Lesion-Deduplicated Cosine Index (`src/skin_lesion/inference/visual_rag.py`)
- **Vector Index Format (`artifacts/rag/ham10000_rag_index.npz`):**
  - Compact NumPy `.npz` archive storing L2-normalized `float32` embeddings ($N \times 384$), `image_id`, `lesion_id`, `dx` (ground-truth label), `dx_type` (confirmation method: `histo`, `follow_up`, `consensus`, `confocal`), `age`, `sex`, `localization`, `oof_predicted_class`, `oof_confidence`, and `oof_fold`.
  - Exact inner-product (`embeddings @ query_vec`) search uses NumPy without external vector-DB dependencies. The local artifact inspected on 2026-12-04 contains **210 vectors × 384 dimensions, 210 distinct lesions, 30 per class**; the builder supports a larger index. Retrieval latency was not benchmarked in this audit.
- **Best-Practice Retrieval Rules (`VisualRAGIndex.query()`):**
  - **Strict `lesion_id` Deduplication:** HAM10000 contains multiple serial photos of the same lesion. Retrieval retains only the highest-similarity image per unique `lesion_id` so the Top-$K$ gallery never shows duplicate views of one patient lesion.
  - **Self-Match Suppression:** If a user uploads a HAM10000 test image itself (cosine similarity $> 0.9995$), an optional `exclude_exact_match=True` filter skips the identical image ID or flags it as an exact archive match.
  - **Counterfactual / Contrastive Lookup:** Alongside overall Top-$K$ neighbors, `query()` computes the **nearest neighbor from the top competing / high-risk differential class** ($c \neq \hat{y}$) so reviewers can inspect boundary ambiguity (`mel` vs. `nv`).
  - **Neighborhood Consensus Summary (`RAGQueryResult`):** Computes similarity-weighted class vote distribution across Top-$K$ neighbors, agreement with the classifier's top-1 prediction (`agreement_ratio`), mean cosine similarity, and an **Out-of-Distribution (OOD) / Low-Density Warning** if $\max_i \cos(q, e_i) < 0.55$.

#### Step 10.2 — Index Builder CLI & Automatic Stratified Bootstrap (`scripts/build_rag_index.py`)
- CLI script `scripts/build_rag_index.py` supporting `--limit-per-class` (fast stratified index, e.g., 50–100 unique lesions per class = 350–700 images) or `--full` (all 10,015 HAM10000 images), joining `data/HAM10000/HAM10000_metadata.csv` with `artifacts/lora/reports/oof_predictions.parquet` so every indexed neighbor carries both ground-truth pathology and held-out OOF model behavior.
- Resolves and thumbnails or loads original dermoscopic images on demand from `data/HAM10000/images_part1` & `images_part2`.

#### Step 10.3 — Feature Embedding Extraction in `PredictionService` & `EnsemblePredictionService`
- `PredictionService.predict()` captures pre-head features in `service.last_embedding` during inference; `EnsemblePredictionService` reuses the ViT member's embedding. DINOv2 features are 384-dimensional; ConvNeXt features are 768-dimensional. Capture does not L2-normalize: `VisualRAGIndex.query()` normalizes its query. Reusing DINOv2 features avoids an additional embedding forward pass; this is not a zero-overhead guarantee. Shared mutable `last_embedding` requires request isolation before concurrent evidence generation.

#### Step 10.4 — Persona-Differentiated Visual RAG UI (`src/skin_lesion/app/pages/upload.py`)
- **Recommended Persona Differentiation:**
  - **Doctor Persona — *"Similar Reference Cases (HAM10000 Clinical Atlas)"*:**
    - Displays **Top-3 distinct reference lesions** (`lesion_id`-deduplicated) with dermoscopic thumbnails, **Ground-Truth Diagnosis** (`Melanoma`, `Melanocytic nevus`, etc.), **Confirmation Method Badge** (`Histopathology confirmed`, `Follow-up`, `Expert consensus`), **Patient & Anatomical Metadata** (`Age · Sex · Localization`, e.g., `55y · male · back`), and a qualitative similarity badge (`High visual match · 89%`).
    - Shows a concise **Atlas Consensus Banner**: e.g., *"3 of 3 visually similar reference lesions were confirmed as Melanocytic nevus (consistent with primary triage category)"* or an amber divergence advisory when any retrieved neighbor is a confirmed high-risk malignancy (`mel`, `bcc`, `akiec`).
  - **ML Reviewer Persona — *"Embedding Space Neighborhood & Counterfactual Inspector"*:**
    - Interactive controls for $K \in \{3, 5, 8\}$ and class filter (`All classes` or specific class).
    - Full telemetry cards & table: exact **Cosine Similarity** (`0.9142`), **L2 Distance**, `image_id`, `lesion_id`, `dx` (ground truth) vs. **`oof_predicted_class` (`oof_confidence`)** and `oof_fold`, highlighting whether the model got that historical neighbor right or wrong during 5-fold CV (**Neighbor Error Correlation**).
    - **Contrastive / Counterfactual Neighbor Card:** Automatically surfaces the closest neighbor from the top competing / high-risk class so reviewers can visually compare why the query landed on one side of the decision boundary.

#### Step 10.5 — Visual RAG Verification Suite (`tests/test_visual_rag.py`)
- `tests/test_visual_rag.py` covers normalization, ranking/deduplication, counterfactual retrieval, neighborhood summaries, low-density behavior, save/load, and real-artifact/service integration. It does not contain persona-specific browser/AppTest assertions; those are not claimed as verified by this suite.

---

### Phase 11: FastAPI Service Adapter, Next.js Web Frontend & Demo Seeding (Complete)

**Goal:** Expose the Python inference, Visual RAG, authentication, and persistence services over an HTTP API (`FastAPI`) and deliver a modern Next.js web frontend (`dermaai-web`) alongside the Streamlit dashboard.

#### Step 11.1 — FastAPI Backend Adapter (`src/skin_lesion/api/main.py`, `scripts/run_api.py`)
- `create_app()` in `src/skin_lesion/api/main.py` exposes REST endpoints (`/api/health`, `/api/auth/*`, `/api/workspace`, `/api/images/quality-check`, `/api/predictions/analyze`, `/api/predictions/compare`, `/api/predictions/{analysis_id}/save`, `/api/cases`, `/api/cases/export.csv`, `/api/cases/{prediction_id}/*`, `/api/reference-atlas/{image_id}`, `/api/metrics`, `/api/model-card`).
- Enforces HttpOnly `SameSite=Lax` cookie sessions (`derma_session`), origin validation (`DERMAAI_ALLOWED_ORIGINS`, defaulting to `http://localhost:3000,http://127.0.0.1:3000`), role-based access (`doctor` vs. `ml_reviewer`), and short-lived server-side pending analysis tokens for post-inference consent.
- `scripts/run_api.py` launches Uvicorn on `DERMAAI_API_HOST:DERMAAI_API_PORT` (default `127.0.0.1:8000`).

#### Step 11.2 — Next.js Web Application (`frontend/`)
- Built with Next.js 16, React 19, Tailwind CSS v4, Framer Motion, and Lucide (`frontend/package.json`, `frontend/next.config.ts`).
- Routes & components:
  - `/` (`src/app/page.tsx`, `src/components/landing-page.tsx`, `src/components/research-workflow.tsx`, `src/components/site-header.tsx`)
  - `/login` (`src/app/login/page.tsx`, `src/components/login-page.tsx`)
  - `/workspace` (`src/app/workspace/page.tsx`, `src/components/workspace-client.tsx`, `src/components/workspace-header.tsx`)
  - `/model-card` (`src/app/model-card/page.tsx`) and `/documentation` (`src/app/documentation/page.tsx`)
- Server-side Node.js API proxy (`frontend/src/app/api/[...path]/route.ts`) forwards `/api/*` requests and `Set-Cookie` headers to `DERMAAI_API_ORIGIN` (default `http://127.0.0.1:8000`).

#### Step 11.3 — Demo Data Seeding (`scripts/seed_demo_data.py`)
- Idempotently seeds realistic demo clinical cases, clinical notes, and ML reviews for `demo_doctor` and `demo_reviewer`, enabling 1-click sample Visual RAG and review queue exploration.

#### Step 11.4 — API Integration Tests (`tests/test_api.py`)
- HTTP integration suite using FastAPI `TestClient` and isolated SQLite databases covering signup/login/demo/logout, HttpOnly cookies, origin enforcement, quality gate, prediction analysis, post-inference consent saving, role-scoped case history, clinical notes, ML reviews, and CSV export.

#### Step 11.5 — Multi-Backbone Grad-CAM & Ensemble Late-Fusion Saliency (`src/skin_lesion/inference/saliency.py`, `tests/test_saliency.py`)
- **Hybrid Branch-Specific Attribution Engine:**
  - **DINOv2 (`dinov2_vits14` / `lora`):** $16 \times 16$ patch-grid last-block Grad-CAM blended with LayerNormed patch-token linear-head projection (`Token-CAM`).
  - **ConvNeXt-Tiny (`convnext_tiny`):** $7 \times 7$ spatial Grad-CAM on Stage-3 convolutional features (`backbone.features`).
  - **ViT + CNN Ensemble (`ensemble`):** Bicubic-upsampled $224 \times 224$ late-fusion consensus map ($0.50 \cdot H_{\text{ViT}} + 0.50 \cdot H_{\text{CNN}}$) with quantitative branch overlap metrics (`spatial_cosine_similarity`, `hotspot_iou`, `focus_area_ratio`, and `peak_xy`).
  - **Contrastive Target Selection:** Automatically computes attribution for both the **Primary Top-1 Class ($\hat{y}$)** and a **Secondary Contrastive Class ($c_{\text{alt}}$)** (prioritizing any triggered high-risk alert class $\neq \hat{y}$, or the #2 ranked differential class).
- **Persona-Differentiated Surfaces (Streamlit & Next.js + FastAPI):**
  - **Doctor (`Upload & Triage` and `My Case History` Case Details):** Side-by-side $224 \times 224$ evaluated field and Consensus Grad-CAM focus overlay with a toggle between Primary Category and High-Risk / #2 Differential focus.
  - **ML Reviewer (`Inference Lab` and `Review Queue` Case Details):** 3-panel architectural decomposition (**DINOv2-LoRA $16\times16$** vs. **ConvNeXt-Tiny $7\times7$** vs. **Late-Fusion Consensus**), target class switcher, and spatial agreement telemetry (`ViT–CNN spatial cosine`, `hotspot IoU`, `hotspot area %`, `peak (x, y)`) to support shortcut/artifact auditing.

---

### Phase 12: Out-of-Distribution (OOD) Dermoscopy Domain Gate (Complete)

**Goal:** Prevent non-dermoscopic uploads (general photography, animals, objects, screenshots) from receiving 7-class dermatology predictions or entering case history.

#### Step 12.1 — Cosine Manifold OOD Gate (`src/skin_lesion/inference/ood_gate.py`)
- Implements `OODGateResult` and `check_dermoscopy_domain(query_embedding, rag_index, threshold=0.45)`.
- Compares the L2-normalized 384-d DINOv2-LoRA query embedding against `artifacts/rag/ham10000_rag_index.npz`, computing `top_similarity` and `mean_top5_similarity`.
- Fails open (`None`) when the reference index or embedding is absent (preserving mocked/unit-test compatibility) and rejects out-of-domain images with an explanatory message when `top_similarity < threshold`.
- Configured via `quality_gate.ood_similarity_threshold: 0.45` in `configs/config.yaml`.

#### Step 12.2 — API, Streamlit & Next.js Persona UI Integration
- **FastAPI (`src/skin_lesion/api/main.py`):** Evaluates `check_dermoscopy_domain()` in `/api/predictions/analyze` before saving or returning results; returns HTTP `422` with structured `ood_rejected: true`, `top_similarity`, and `threshold`.
- **Streamlit (`src/skin_lesion/app/pages/upload.py`):** Invokes `check_dermoscopy_domain()` before rendering predictions.
- **Next.js (`frontend/src/components/workspace-client.tsx`, `globals.css`):** Renders persona-aware OOD rejection cards (clinical retake guidance for Doctors vs. manifold similarity vs. threshold telemetry for ML Reviewers).

#### Step 12.3 — OOD Gate Verification (`tests/test_ood_gate.py`)
- Unit and FastAPI `TestClient` integration tests verifying orthogonal/out-of-domain rejection (`422`), in-domain acceptance, and fail-open behavior when the index is unavailable.

---

### Phase 13: Containerization, Vultr Deployment Assets & UI Polish (Implementation Complete; Runtime Not Reverified)

**Goal:** Package DermaAI for reproducible cloud deployment with HTTPS reverse proxying, lightweight asset bundling, and production UI documentation.

#### Step 13.1 — Docker & Multi-Service Compose (`Dockerfile.api`, `frontend/Dockerfile`, `docker-compose.yml`)
- `Dockerfile.api`: `python:3.12-slim` image installing CPU-only PyTorch wheels, pre-caching the `dinov2_vits14` hub architecture/repo (`pretrained=False`, not pretrained weights), seeding demo data, and serving Uvicorn on port `8000`; Compose configures `/api/health` checks. Trained model bundles and referenced dataset images remain required runtime assets.
- `frontend/Dockerfile`: Builds and serves the Next.js 16 production app (`web:3000`).
- `docker-compose.yml`, `.dockerignore`, `.env.example`: Orchestrates `api`, `web`, and `caddy` services with persistent `./data` and `./artifacts` volumes.

#### Step 13.2 — Vultr VM Bootstrap, Caddy & Systemd (`deploy/`)
- `deploy/Caddyfile`: Configured 22 MB max request body, zstd/gzip compression, and reverse proxy to Next.js.
- `deploy/systemd/dermaai-api.service` & `dermaai-web.service`: Managed systemd unit definitions.
- `deploy/vultr_setup.sh`: Automated Ubuntu 24.04 LTS bootstrap (2 GB swapfile, Node.js 22, Caddy, CPU PyTorch `.venv`, UFW firewall rules) backing the live demo (`https://dermaai.139.84.144.176.sslip.io/`).

#### Step 13.3 — Deployment Asset Packaging (`scripts/export_deployment_assets.py`)
- Packages git-ignored runtime assets—the 107 MB ConvNeXt bundle (`artifacts/convnext/bundles/model_bundle.pth`) plus only the ~25–35 MB of HAM10000 JPEGs referenced in `artifacts/rag/ham10000_rag_index.npz` (avoiding the 2.6 GB full dataset)—into `dist_assets/dermaai_vultr_assets.tar.gz`.

#### Step 13.4 — UI Polish & Documentation (`README.md`, `frontend/src/app/globals.css`, `docs/screenshots/`)
- Captured 6 production UI screenshots in `docs/screenshots/`, updated `README.md` with architecture diagrams and live demo instructions, and fixed Clinical Notes form layout in `frontend/src/app/globals.css` (`a17a07f`).

---

## 3. Progress Audit Summary

**Audit Date:** 2026-12-04 | **Revision:** `7d314ed` (`main`)

The table below retains the historical Phase 0–13 milestone statuses; it is not a fresh certification of every earlier acceptance criterion. Section 6 is the authoritative status of the six `plan.md` proposals. Deployment files are implemented; current cloud availability and a fresh container deployment were not verified in this audit.

| Step | Milestone | Status | Details |
|:---:|---|:---:|---|
| **0.1** | Repo Structure & Packaging | ✅ Complete | Directory tree, pyproject.toml, requirements.txt, schema.sql, configs all verified |
| **0.2** | Domain Types & Exceptions | ✅ Complete | `exceptions.py` (8 classes) and `dataclasses.py` (5 dataclasses) verified |
| **0.3** | ConfigManager & Reproducibility | ✅ Complete | Full schema validation, deterministic SHA256 hashing, seed_everything verified |
| **1.1** | HAM10000 Loader | ✅ Complete | Fully implemented with all 10,015-image integrity checks |
| **1.2** | Grouped Split Generator | ✅ Complete | StratifiedGroupKFold on `lesion_id` + inner validation + integrity assertion verified |
| **1.3** | Dataset Wrapper | ✅ Complete | `HAM10000Dataset` with train/eval transform routing verified |
| **1.4** | Download Script | ✅ Complete | `scripts/download_ham10000.py` functional via `kagglehub` |
| **1.5** | Data Layer Tests | ✅ Complete | 4 test suites passing (`test_dataset_resolution`, `test_zero_lesion_leakage`, etc.) |
| **2.1** | DINOv2 Preprocessor | ✅ Complete | Bicubic resize, CenterCrop, ImageNet normalization, augmentations implemented |
| **2.2** | Preprocessor Tests | ✅ Complete | Determinism and augmentation tests passing |
| **2.3** | Quality Gate | ✅ Complete | Magic byte validation, min dimensions, EXIF stripping, Laplacian blur detection |
| **2.4** | Preprocessing Options (Hair/Vignette) | ✅ Complete | DullRazor morphological inpainting & vignette crop hooks in preprocessor & config |
| **3.1** | DINOv2 Classifier | ✅ Complete | dinov2_vits14 hub loading, frozen backbone, 7-class linear head, NaN/Inf guard |
| **3.2** | Temperature Scaler | ✅ Complete | NLL optimization via L-BFGS-B, probability calibration, 15-bin ECE calculation |
| **3.3** | Threshold Optimizer (Spec $\ge 0.80$) | ✅ Complete | Grid search optimizing high-risk recall subject to spec $\ge 0.80$; global cutoff |
| **3.4** | Checkpoint Selector | ✅ Complete | Inner-val selection rule: max mean high-risk recall subject to spec $\ge 0.80$ |
| **3.5** | Decision Policy | ✅ Complete | Rank-independent high-risk flags & inconclusive triage logic verified |
| **3.6** | Model Bundle Contract | ✅ Complete | `ModelBundle` serialization, loader contract, and multi-backbone dispatch verified |
| **3.7** | Prediction Service | ✅ Complete | End-to-end inference coordinator & latency benchmark (<3.0s CPU) verified |
| **4.1** | DINOv2 Trainer & Ablation | ✅ Complete | Training loop, class weights, early stopping, and hardened F-03 sampler checks (`cd75fa2`) |
| **4.2** | 5-Fold CV Pipeline | ✅ Complete | Full 5-fold CV runner with leakage-safe inner-val threshold policies (`a978955`) |
| **4.3** | OOF Artifact Serialization | ✅ Complete | Schema validation, zero-leakage, exact source coverage, Parquet/CSV export (`a978955`) |
| **4.4** | Training Smoke Test | ✅ Complete | Synthetic 2-fold end-to-end smoke test passing in `tests/test_training_pipeline_smoke.py` |
| **5.1** | Metrics Calculator | ✅ Complete | Full metrics calculation implemented in `OOFEvaluator` (`oof.py`) |
| **5.2** | OOF Evaluator (Bootstrap CIs) | ✅ Complete | Lesion-grouped bootstrap CI calculator implemented in `OOFEvaluator` (`oof.py`) |
| **5.3** | Offline Eval CLI | ✅ Complete | `scripts/evaluate.py` CLI runner exporting `oof_evaluation.json` |
| **5.4** | Model Card Generator | ✅ Complete | 8 mandatory sections, lesion-bootstrap CIs, pooled-CV vs. deployed-fold separation |
| **6.1** | SQLite Connection (FK=ON) | ✅ Complete | Per-thread connections, FK=ON + WAL on every connection, atomic transactions |
| **6.2** | Private Image Store | ✅ Complete | EXIF-free RGB PNGs, UUID keys, atomic writes, path-traversal-safe keys |
| **6.3** | Prediction Repository | ✅ Complete | Atomic prediction + probabilities + audit insert, filtered pagination, cascade delete |
| **6.4** | History Manager (Opt-In/Retention) | ✅ Complete | Strict consent gating, fail-soft save, 90-day purge with orphan reconciliation |
| **7.1** | Streamlit App Shell | ✅ Complete | Modern layout, theme.css, sidebar navigation & startup retention cleanup hook |
| **7.2** | Upload & Triage View | ✅ Complete | Drag-and-drop, quality gate feedback, independent risk escalation, opt-in consent |
| **7.3** | Metrics, Card & History Views | ✅ Complete | Interactive Plotly matrix, clinical metrics table, model card & case history |
| **7.4** | Usability Protocol & Milestone | ✅ Complete | E2E test passing (`test_e2e_workflow.py`), usability & quality gate calibration docs |
| **8.1** | DINOv2-LoRA Fine-Tuning | ✅ Complete | 70.02% Top-1 Acc, 69.19% HR Sens @ 90% Spec, 0.5786 Macro-F1 |
| **8.2** | ConvNeXt CNN Architecture | ✅ Complete | 69.28% Top-1 Acc, 12.89% Mel-NV confusion, 5-fold CV checkpoints & bundle |
| **8.3** | ViT+CNN Ensemble Pipeline | Implemented; evaluation caveats | Historical reported metrics retained in artifacts; row alignment, fusion threshold provenance, and calibration require the corrections in Section 5.1 before new clinical-performance claims. |
| **8.4** | Visual Telemetry Dashboards | Implemented; sweep correction pending | ROC/PR curves, confusion matrices, and training curves exist; ensemble weight-sweep Macro-F1 has a list-comparison bug (Section 5.1). |
| **9.1** | Schema v2 & Versioned Migration | ✅ Complete | `users`, `user_sessions`, `case_reviews`, `auth_events`; `predictions.user_id` + telemetry; `audit_events` rebuild with actor |
| **9.2** | Password Hashing & UserRepository | ✅ Complete | Stdlib PBKDF2-SHA256, register/authenticate/lookup, demo users, lockout, DB session tokens |
| **9.3** | Role-Scoped Repository & HistoryManager | ✅ Complete | Actor-aware saves/reads, ownership enforcement, review/notes APIs, scoped counts |
| **9.4** | Persistence Wiring & Auth Config | ✅ Complete | `build_persistence()`, cached services, optional `auth` config section (incl. cookie TTL) |
| **9.5** | Auth Gate, Cookies & Session State | ✅ Complete | Login/register/demo buttons, cookie session persistence, clean sign-in/sign-out, owner-stamped context |
| **9.6** | Persona Sidebar & Navigation | ✅ Complete | Role registry, role badge, sign-out, role-scoped nav key |
| **9.7** | Upload & Triage Persona Views | ✅ Complete | Doctor triage + clinical note; reviewer telemetry, decision trace, "View as Doctor" |
| **9.8** | Case History & Review Queue | ✅ Complete | My Case History (own) vs. cross-case Review Queue with filters & review form |
| **9.9** | Metrics & Audit Gating | ✅ Complete | Doctor summary vs. full reviewer audit + review analytics + access log |
| **9.10** | Tests & Verification | ✅ Complete | Hashing, users, cookie sessions, FKs, scoping, v1→v2 migration, auth & E2E flows (93 tests passing) |
| **9.11** | Documentation | ✅ Complete | README, `docs/auth_and_roles.md`, usability scripts, schema notes |
| **9.12** | Open Decisions Sign-off (tasks.md Task 9.0) | ✅ Complete | D1–D6 signed off (fresh DB purge for D2; cookie-backed sessions for D6; recommended defaults for D1, D3, D4, D5) |
| **10.1** | Visual RAG Engine & Lesion-Deduplicated Index | ✅ Complete | `VisualRAGIndex`, L2 cosine search, `lesion_id` dedup, counterfactual lookup, OOD density check |
| **10.2** | HAM10000 RAG Index Builder & OOF Join | ✅ Complete | `scripts/build_rag_index.py` joining HAM10000 metadata + OOF predictions into `artifacts/rag/ham10000_rag_index.npz` |
| **10.3** | Live Embedding Capture in Prediction Services | Implemented; concurrency caveat | Reuses DINOv2 forward-pass features; normalization occurs during retrieval. Mutable cached-service state needs request isolation (Section 5.1). |
| **10.4** | Persona-Differentiated Visual RAG UI | ✅ Complete | Doctor Reference Atlas (Top-3 + histo/site metadata) vs. ML Reviewer Embedding & Counterfactual Inspector |
| **10.5** | Visual RAG Unit & Service Integration Verification | Complete within tested scope | `tests/test_visual_rag.py` tests deduplication, cosine math, counterfactuals, serialization, and real-artifact/service integration; persona browser verification is not supplied by this suite. |
| **11.1** | FastAPI Service Adapter | ✅ Complete | `src/skin_lesion/api/main.py` & `scripts/run_api.py` exposing auth, inference, Visual RAG, cases, metrics & model card |
| **11.2** | Next.js Web Application & Proxy | ✅ Complete | `frontend/` (Next.js 16 + React 19 + Tailwind v4) with landing, login, workspace, model-card, docs & `/api/[...path]` proxy |
| **11.3** | Demo Data Seeding | ✅ Complete | `scripts/seed_demo_data.py` seeding demo cases, clinical notes & ML reviews |
| **11.4** | FastAPI Integration Tests | ✅ Complete | `tests/test_api.py` covering auth, cookies, origin checks, inference, scoping, reviews & CSV export |
| **11.5** | Multi-Backbone Grad-CAM & Ensemble Saliency | ✅ Complete | `src/skin_lesion/inference/saliency.py` & `tests/test_saliency.py` across Streamlit & Next.js/FastAPI personas |
| **12.1** | Cosine Manifold OOD Gate | ✅ Complete | `src/skin_lesion/inference/ood_gate.py` rejecting non-dermoscopic uploads (`top_similarity < 0.45`) |
| **12.2** | OOD Gate UI & API Wiring | ✅ Complete | FastAPI `422` `ood_rejected` response, Streamlit gate, and persona-aware Next.js error cards |
| **12.3** | OOD Gate Tests | ✅ Complete | `tests/test_ood_gate.py` unit and FastAPI integration tests |
| **13.1** | Docker & Multi-Service Compose | ✅ Complete | `Dockerfile.api`, `frontend/Dockerfile`, `docker-compose.yml` (`api` + `web` + `caddy`) |
| **13.2** | Vultr VM, Caddy & Systemd | ✅ Complete | `deploy/Caddyfile`, `deploy/systemd/*.service`, `deploy/vultr_setup.sh` |
| **13.3** | Deployment Asset Packaging | ✅ Complete | `scripts/export_deployment_assets.py` bundling ConvNeXt + RAG reference JPEGs |
| **13.4** | UI Polish & Screenshots | ✅ Complete | `docs/screenshots/`, `README.md` update, and Clinical Notes form layout fix (`a17a07f`) |

---

## 4. Summary

- **Historical Phase 0–13 milestone rows:** 68 (corrected from 67); historical completion labels apply only to their original scope.
- **New `plan.md` proposals fully delivered end-to-end:** 0 of 6.
- **Partially implemented proposals:** 4 — disagreement board inputs (#1), saliency-viewer foundations (#2), review workflow (#5), and audit/evaluation foundations (#6).
- **Proposed workflows not implemented:** 2 — longitudinal tracking (#3) and voice/FHIR/PDF referral generation (#4), despite reusable persistence and notes.
- **Pending work and recommended order:** See Sections 5–6; do not interpret historical completion as “nothing left to implement.”

---

## 5. Technical Debt & Suggested Improvements

### 5.1 Immediate Engineering Prerequisites (Not Implemented by This Audit)

- [x] **Current automated baseline:** `.venv/bin/python -m pytest -q` completed with **309 passed, 1 skipped, 3 warnings** in 75.57 s. `npm run lint` and `npx --no-install tsc --noEmit --incremental false` both passed in `frontend/`. These checks were rerun on 2026-12-04 at `7d314ed`; they do not validate nonexistent roadmap features.
- [ ] **Request-scoped evidence before streaming/concurrency:** Cached member services mutate `last_embedding`; the ensemble reads the ViT embedding after the CNN finishes (`src/skin_lesion/app/services.py:299–302,352–398`). Another request can overwrite that evidence. Return each request's prediction, embeddings, branch probabilities, and provenance together; add interleaved-request tests and account for shared-model saliency hooks.
- [ ] **Ensemble evaluation and policy provenance:** `scripts/ensemble.py:145–147` checks row count, not image/lesion/fold alignment; fusion copies ViT rows and their threshold metadata (`:170–191`). Its sweep compares a Python prediction list to a scalar class (`:51–65`), producing invalid zero Macro-F1 scores. Fix alignment and sweep tests, fit fusion policy on appropriate validation data, and evaluate on untouched held-out data. Serving averages member thresholds/temperatures (`src/skin_lesion/app/services.py:211–243`); that is not a separately calibrated ensemble. Do not tune disagreement thresholds on the final test set or reuse sweep scores as unbiased performance estimates.
- [ ] **Retrieval encoder provenance:** The NPZ stores a backbone tag, not checkpoint/preprocessing hashes (`src/skin_lesion/inference/visual_rag.py:150–167`). Query fallback checks 384-dimensional shape (`src/skin_lesion/app/services.py:527–542`), which does not establish compatible embeddings. Bind index, query, OOD gate, and later temporal comparisons to the same encoder/preprocessing version; handle incompatible or unavailable evidence explicitly.
- [ ] **API retention and production data boundaries:** Cleanup exists in `src/skin_lesion/persistence/history.py:429`, but is not scheduled by `src/skin_lesion/api/main.py` or `scripts/run_api.py`. Wire and test API retention enforcement. Public demo/reviewer self-registration is intentional demo behavior, not credentialed clinician verification (`src/skin_lesion/api/main.py:268–295`). Before real patient data or trusted feedback, restrict reviewer provisioning and isolate demo data; do not silently change these settings during a documentation audit.
- [ ] **CI and bounded inference workloads:** No `.github/workflows` implementation was found. Add automated Python tests, existing frontend lint/type checks, and targeted concurrency/policy tests. Add inference/agent request limits; existing login lockout is not inference rate limiting. Avoid making the red-team runner an unbounded load generator.
- [ ] **Analysis/job lifecycle:** Pending uploads are held in process-local memory, capped at 200 with lazy 900-second eviction (`src/skin_lesion/api/main.py:476–496,632–670`). Keep the initial deployment single-worker or design a bounded shared ephemeral store before scaling. Do not put unconsented images into durable SQLite/Redis persistence just to support more workers; preserve the current opt-in storage contract.

### 5.2 Scope and Safety Corrections to the Proposal

- Keep the working Next.js/FastAPI architecture, cookie sessions, and NumPy retrieval. JWT, FAISS, LangGraph, shadcn/ui, Postgres, and S3 are technology choices, not missing user capabilities that must be introduced first.
- Existing Grad-CAM/Token-CAM is attribution, **not attention rollout, lesion segmentation, proof of a dermoscopic finding, or calibrated disease risk**. Never turn a high-activation patch into an unsupported claim such as “this proves melanoma.”
- Preserve deterministic risk flags, uncertainty, and clinician-review requirements outside generated prose. Validate a structured draft before publishing it; stream execution status immediately, but do not expose unchecked clinical conclusions token-by-token.
- Replace “guaranteed 0% policy contradiction” with **zero observed violations of explicitly defined invariants on a versioned evaluation set**, reporting its size, failures, and limitations. Passing those checks is not proof of clinical safety or accuracy.
- Specify VLM provider, image/note data handling, user consent, and human sign-off before sending sensitive images to an external service. Synthetic or appropriately permitted research examples remain the default demo data.

---

## 6. Source-Verified `plan.md` Feature Checklist

**Status convention:** `[x]` means an implemented capability supported by source and the audit evidence; `[ ]` means remaining work, not approval to implement it. “Partial” does not mean that the complete advertised workflow exists. No application code was changed during this audit.

### 6.1 Foundations Already Delivered

- [x] FastAPI REST adapter with request validation, auth, inference, case/media endpoints, model comparisons, metrics, and CSV export (`src/skin_lesion/api/main.py:162–950`). `/api/predictions/compare` compares **models on one image**, not longitudinal visits.
- [x] Next.js/React/TypeScript/Tailwind frontend and same-origin proxy (`frontend/package.json:5–26`; `frontend/src/app/api/[...path]/route.ts:8–59`). It uses ordinary JSON requests, not SSE. The proxy already passes `upstream.body` through; end-to-end event streaming still needs implementation/testing.
- [x] DINOv2-LoRA and ConvNeXt inference, live weighted ensemble, branch disagreement telemetry, and saliency views (`src/skin_lesion/app/services.py:269–337`; `frontend/src/components/workspace-client.tsx:705–722,1135–1343`). Fusion calibration limitations are recorded in Section 5.1.
- [x] Reference retrieval over DINOv2 vectors with lesion deduplication and counterfactual neighbors (`src/skin_lesion/inference/visual_rag.py:242–349`). The local index has 210 unique lesions; it is not a full-dataset FAISS store or a generative pipeline.
- [x] Consent-based SQLite case persistence, private sanitized image storage, role-scoped reviews, and audit events (`docs/schema.sql:15–108`; `src/skin_lesion/persistence/history.py:74–139`; `src/skin_lesion/persistence/image_store.py:18–68`).
- [x] Docker/Compose, Caddy/systemd/Vultr deployment assets, and demo-seeding scripts exist (`Dockerfile.api:1–38`; `docker-compose.yml:1–60`; `deploy/vultr_setup.sh:53–84`). Current remote uptime, a clean container build, and new browser end-to-end checks were not verified. GitHub Actions CI is still missing.

### 6.2 Feature 1 — Model-Disagreement “Tumor Board”: Partial

- [x] Compute Jensen–Shannon divergence in bits, top-1 agreement, both branch probability distributions, and fusion weights (`src/skin_lesion/app/services.py:288–325`); show disagreement in the reviewer UI (`frontend/src/components/workspace-client.tsx:705–722`).
- [x] Supply reusable branch saliency and reference-neighbor evidence.
- [ ] Define and validate the disagreement trigger, including how top-1 mismatch and risk-flag differences affect review. Current `DecisionPolicy` only consumes fused probabilities; divergence does not force review (`src/skin_lesion/app/services.py:328–337`).
- [ ] Add a structured multimodal synthesizer, source-grounded evidence, deterministic output verification, and a server-owned `clinician_review_required` outcome.
- [ ] Add curated/versioned guideline retrieval with citations, separate ViT/CNN advocate nodes, and a bounded orchestration/state machine. No VLM/LLM or agent runtime exists today.
- [ ] Add an authenticated SSE endpoint, cancellation/error handling, and an execution-trace timeline. Current UI waits for a full JSON result (`frontend/src/components/workspace-client.tsx:147–160,389–406`).

**Value:** Highest portfolio differentiation per unit of new work because the real disagreement signal and visual evidence already exist. Implement a small validated synthesizer first; add multiple advocates only after an evaluation shows they improve the result. That MVP is not completion of the full four-node proposal.

### 6.3 Feature 2 — Interactive Canvas + Region Copilot: Partial

- [x] Primary/secondary-class saliency selection and ViT/CNN/fused overlay images exist (`frontend/src/components/workspace-client.tsx:1135–1343`). DINOv2 uses Grad-CAM plus Token-CAM; ConvNeXt uses spatial Grad-CAM (`src/skin_lesion/inference/saliency.py:155–224`).
- [ ] Add zoom/pan, brightness/contrast controls, independently adjustable overlay opacity, and bounding-box/lasso selection. Existing overlays are displayed as static images, not an interactive dermoscopy canvas.
- [ ] Expose aligned attribution data and map ROI coordinates through orientation, resize/center-crop, and any preprocessing. Drawing on the original image must not silently index the wrong 224×224 model patch.
- [ ] Add full-image + ROI-crop multimodal inspection, an appropriately named regional attribution statistic, and validated streamed answers. True attention rollout remains separate work if still desired.

**Value:** Strong full-stack demo and useful evidence navigation. Start with bounding boxes and viewer controls; lasso and true attention rollout are optional complexity, not prerequisites for a useful viewer.

### 6.4 Feature 3 — Longitudinal Evolution Tracker: Not Implemented

- [x] Reusable timestamped saved predictions, images, final probabilities, and DINOv2 feature extraction exist.
- [ ] Add patient/case → anatomical lesion → visit relationships, ownership and consent rules, and authorized longitudinal media access. Current schema stores flat predictions (`docs/schema.sql:35–61`); HAM10000 reference `lesion_id` deduplication is not patient follow-up tracking.
- [ ] Persist or reproducibly regenerate versioned visit embeddings and model/preprocessing provenance; neither embeddings nor branch JSD are stored in saved predictions today.
- [ ] Add background comparison jobs, cosine drift and comparable probability deltas, paired-image VLM analysis, and a before/after swipe UI.
- [ ] Define imaging comparability and human interpretation: device/lighting/crop/model changes can cause embedding drift without biological evolution. Resolve the default 90-day retention policy before promising three-month follow-ups; do not silently retain images longer.

**Value:** High workflow value, but larger schema, privacy, validation, and data-collection scope. Implement after the generative/evidence foundation and exports unless longitudinal clinical research is the primary goal.

### 6.5 Feature 4 — Voice Dictation + FHIR/PDF Referral: Not Implemented

- [x] Reusable free-text clinical notes, predictions, saliency, reference cases, and private saved images exist. Notes are plain text, not a structured clinical extraction schema (`docs/schema.sql:76–98`).
- [ ] **First slice:** Downloadable annotated PDF with input image, attribution, reference provenance, model probabilities/flags, clinician-approved summary, model/version identity, and research-use disclaimer.
- [ ] Add a FHIR `DiagnosticReport` export with an explicit FHIR version/profile, valid codes/references and validation tests. A JSON object named `DiagnosticReport` alone is not proof of FHIR compliance or EHR interoperability.
- [ ] Add browser audio capture, transcription, structured extraction of anatomical site/diameter/symptoms/history, and clinician confirmation before saving or exporting. No recording/transcription pipeline exists.

**Value:** PDF is the quickest bounded product improvement; FHIR is worthwhile for healthcare-integration roles. Voice is lower priority because it adds microphone permissions, audio privacy, transcription errors, and provider cost before the core workflow is mature. Neither export needs to wait for voice; an initial PDF can use the existing deterministic summary.

### 6.6 Feature 5 — Human-in-the-Loop Active Learning: Partial

- [x] `doctor`/`ml_reviewer` RBAC with revocable cookie sessions, consent-saved review queue, review status/label/tags/notes, and reviewer CSV export (`src/skin_lesion/api/main.py:208–295,717–751`; `src/skin_lesion/persistence/history.py:170–361`). JWT and the exact Analyst/Attending role names are not implemented, but equivalent basic access-control capabilities are.
- [ ] Add disagreement-based prioritization and explicit routing **only for consented cases**. The existing queue is not automatic retention of every inconclusive upload (`frontend/src/components/workspace-client.tsx:731–746`).
- [ ] Add trusted verifier identity, required diagnosis and confirmation method/evidence, clinical pearls, and approval provenance. `confirmed` currently permits no label and is reviewer adjudication, not biopsy-verified ground truth (`docs/schema.sql:83–95`).
- [ ] Add verified-case index updates with clinician-note metadata, consent-aware retrieval scope, correction/revocation/deletion propagation, and delivery to a VLM. The current index is offline-built and has no online upsert or generative consumer (`scripts/build_rag_index.py:38–161`; `src/skin_lesion/inference/visual_rag.py:149–195`).
- [ ] Add approved-label counting and a reproducible dataset-delta export/job with images, labels, provenance and lesion-safe split controls. Existing CSV export is not a training dataset. Keep new feedback separate from frozen evaluation sets; require evaluation and approval before serving updated weights.

**Value:** Strong ML-platform feature once reliable, consented labels exist. Do not market it as a self-improving system yet or immediately trust demo-user reviews as training truth.

### 6.7 Feature 6 — Red-Team, Guardrail Audit & Telemetry Console: Partial

- [x] Deterministic classification policy and trace, image-quality/OOD tests, classifier OOF metrics, saved-case review analytics, and inference latency exist (`src/skin_lesion/inference/decision_policy.py:20–106`; `frontend/src/components/workspace-client.tsx:675–702,1494–1604`).
- [ ] Instrument quality gate, each model, OOD, retrieval, saliency, VLM, and validation separately, plus total request time. Current API timing covers service acquisition/prediction, not all subsequent evidence generation (`src/skin_lesion/api/main.py:409–419,422–561`).
- [ ] Add P50/P95 distributions, VLM time-to-first-token, token usage/cost, and role-authorized telemetry views. Existing ROC/calibration charts are not live request telemetry.
- [ ] Add a bounded, reproducible runner for blur/exposure/rotation and untrusted-note prompt-injection probes, with recorded pass/fail evidence. Existing quality-gate tests are useful foundations, not this live runner.
- [ ] Add generated-output schema/policy tests, numeric faithfulness, guideline citation checks, and lesion-disjoint reference-retrieval evaluation (e.g. Precision@3). Report measured failures rather than an unqualified “0% contradiction” guarantee.

**Value:** Minimum safety/evaluation and stage timing belong in the first generative release. The polished live dashboard can follow; observability should not be postponed until every product feature is done.

### 6.8 Recommended Implementation Order

| Order | Deliverable | Why / dependency |
|---|---|---|
| 0 | Targeted prerequisites from Section 5.1 + minimum Feature 6 instrumentation/evaluation | Establish trustworthy per-request evidence, ensemble policy provenance, consent boundaries, and regression coverage before adding clinical prose. Multi-worker infrastructure migration is not required for the first demo. |
| 1 | **Feature 1 MVP: policy-grounded disagreement copilot with SSE trace** | Best fit for the plan's full-stack + Gen AI portfolio goal; reuses JSD, branch probabilities, saliency and reference retrieval. Start with one bounded synthesizer, then evaluate whether separate advocates/guideline nodes justify their latency and complexity. |
| 2 | Feature 2 viewer controls, then ROI copilot | Adds a visible, interactive workflow; reuses the validated generation/streaming path from Order 1. |
| 3 | Feature 4 PDF, then validated FHIR export | Turns existing evidence into a practical deliverable. A deterministic PDF can be pulled forward as an independent quick win. |
| 4 | Feature 3 longitudinal visits and comparison | Larger data-model and evaluation effort; needs durable versioned evidence and an explicit retention decision. |
| 5 | Feature 5 verified-feedback indexing and dataset delta | Worth doing once trusted labels and consent controls exist; no automatic retraining or unreviewed memory insertion. |
| Later | Feature 4 voice dictation; expanded Feature 6 live dashboard | Voice is optional workflow convenience. Dashboard polish follows measured evaluation coverage; basic safety/telemetry ships with Order 1. |

**First feature acceptance boundary:** For a validated disagreement trigger, gather evidence belonging to that request, enforce clinician review independently of the VLM, show real SSE execution status, and display only a schema/policy-validated memo with evidence provenance. Test agreement/non-agreement, missing reference evidence, malformed generation, prompt injection, provider timeout, concurrent requests, ownership, and cancelled streams. Preserve the original classifier probabilities/flags and never imply that an agent debate establishes a diagnosis.

**Not prioritized:** Replacing NumPy with FAISS just for the stack label, replacing working cookie sessions with JWT, adding LangGraph before a small state machine is justified, or moving SQLite to Postgres before actual persistence/concurrency needs demand it. These can increase infrastructure work without delivering any of the missing user workflows.
