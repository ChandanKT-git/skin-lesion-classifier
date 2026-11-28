# Skin Lesion Classifier (DINOv2) — Implementation Task Tracker (`tasks.md`)

**Document Version:** 1.4.0 (Phase 9 planned: Dual Personas, Authentication & Role-Scoped Audit)  
**Audit Date:** 2026-11-28 (Phases 0–8 audited 2026-11-24 at `49e0c35`)  
**Repository Git Revision:** `b1d587c` (`main`)  
**Standardized Backbone:** Pretrained DINOv2 Vision Transformer (`dinov2_vits14`, 384-dim, 14×14 patch size) + 7-class linear head  
**Extended Backbones & Ensembles:** DINOv2-LoRA (`r=8, alpha=16`), ConvNeXt-Tiny (Stage 3 + Head fine-tuned), ViT + CNN Late Fusion Ensemble  
**Dataset:** HAM10000 (10,015 dermatoscopic images, 7 classes)  
**Intended Use:** Research prototype for dermoscopy triage screening support. **Not a certified diagnostic device.**

---

## Requirements Precedence & Approved Design Decisions

To resolve conflicts between the PRD and the Software Design Document (SDD), the following binding decisions govern the implementation:

1. **Backbone Architecture (Design §1.6 & §3.5 takes precedence):**
   - Standardize on `dinov2_vits14` with a frozen backbone and trained 7-class linear head for the MVP baseline.
   - Advanced modeling extensions (LoRA fine-tuning, ConvNeXt-Tiny CNN, and ViT+CNN late-fusion ensemble) implemented and evaluated across all 5 folds without altering baseline configs or checkpoints.
2. **Class Imbalance Strategy & Ablation (Reconciled):**
   - MVP baseline trains full 5-fold cross-validation using the primary strategy: `weighted_ce` (inverse-frequency loss weights).
   - Single-fold ablation script supporting `plain_ce`, `weighted_ce`, and `weighted_ce_oversample` is provided for validation and experimentation per PRD F-03.
3. **Deployment Checkpoint Selection (Reconciled):**
   - The serving model bundle is selected based on best inner-validation performance: maximizing mean high-risk recall (`mel`, `bcc`, `akiec`) subject to mean specificity $\ge 0.80$.
   - The model card and UI explicitly disclose that reported performance reflects pooled 5-fold out-of-fold (OOF) cross-validation, while the deployed bundle is from the top-performing validation fold.
4. **Data Persistence & Privacy (Design §1.6 Principle 7 & §3.8 takes precedence):**
   - **Strict Opt-In Consent:** Predictions and uploaded images are transient in memory by default. Nothing is written to SQLite or disk without explicit user consent via the UI toggle.
   - Uploaded images saved to history have EXIF stripped and are stored in `data/sanitized_images/` with non-predictable UUID keys outside web access.
5. **High-Risk Thresholds & Specificity (PRD §9 & Design §3.7 Reconciled):**
   - Threshold fitting must optimize recall targets **subject to per-class specificity $\ge 0.80$**.
   - If a class cannot meet its recall target at $\ge 0.80$ specificity, the optimizer selects the highest-recall threshold satisfying the specificity constraint and flags the constraint violation in metadata.
6. **Users, Roles & Authentication (Phase 9 extension):**
   - Two personas — `doctor` and `ml_reviewer` — with username/password login, self-registration, and 1-click **Demo Doctor** / **Demo ML Reviewer** sign-in.
   - Implemented **only** with Streamlit `st.session_state` + SQLite. No FastAPI, Next.js, OAuth/OIDC, or external auth server. Passwords hashed with stdlib PBKDF2-HMAC-SHA256 (salted, 600k iterations); no new dependency.
   - Role scoping is enforced in `HistoryManager` (service layer), not only in the UI. Persona annotations are append-only rows in `case_reviews`; predictions are never overwritten.
7. **Phase 9 Scope Boundary:**
   - **Out of scope:** Visual RAG / FAISS, VLM/LLM multimodal copilot, longitudinal multi-visit tracking. Doctor "plain-language takeaway" is a deterministic template.

---

## Progress Dashboard

```
Total Tasks:     53  (36 MVP + Post-MVP complete, 12 Phase 9 complete, 5 Phase 10 complete)
[x] Completed:   53
[ ] Pending:     0
Progress:        [██████████████████████████████] 100.0%
```

| Phase | Milestone | Total Tasks | Completed | Status |
|:---:|---|:---:|:---:|:---:|
| **0** | Environment, Scaffolding & Configuration | 4 | 4 | ✅ Complete |
| **1** | Dataset Ingestion, Leakage-Safe Splits & Tests | 5 | 5 | ✅ Complete |
| **2** | Preprocessing, Augmentation & Quality Gate | 4 | 4 | ✅ Complete |
| **3** | DINOv2 Model, Calibration & Checkpoint Selection | 7 | 7 | ✅ Complete |
| **4** | Cross-Validation Training & OOF Artifact Pipeline | 4 | 4 | ✅ Complete |
| **5** | Evaluation Metrics, OOF Analysis & Model Card | 4 | 4 | ✅ Complete |
| **6** | Persistence DAL, Audit Logging & Retention Policy | 4 | 4 | ✅ Complete |
| **7** | Streamlit UI Dashboard & Usability Milestone | 4 | 4 | ✅ Complete |
| **8** | Post-MVP Advanced Modeling & Ensembling | 4 | 4 | ✅ Complete |
| **9** | Dual Personas, Authentication & Role-Scoped Audit | 12 | 12 | ✅ Complete |
| **10** | Visual RAG Atlas & Persona-Tailored Retrieval | 5 | 5 | ✅ Complete |

---

## Detailed Step-by-Step Task Breakdown

### Phase 0: Environment, Scaffolding & Configuration

- [x] **Task 0.1: Project Directory Structure & Package Packaging**
  - **Files:** `pyproject.toml`, `requirements.txt`, `README.md`, `configs/config.yaml`, `docs/schema.sql`, `.gitkeep` files
  - **Status:** Complete
  - **Acceptance:** Setuptools package `skin-lesion-classifier` installable in editable mode; all required dependencies installed.

- [x] **Task 0.2: Domain Exception Hierarchy**
  - **Files:** `src/skin_lesion/exceptions.py`
  - **Status:** Complete
  - **Acceptance:** Defines `SkinClassifierError`, `DataLoadError`, `SplitIntegrityError`, `TrainingError`, `InferenceError`, `QualityGateError`, `PersistenceError`, `ConfigError`.

- [x] **Task 0.3: Domain Dataclasses**
  - **Files:** `src/skin_lesion/dataclasses.py`
  - **Status:** Complete
  - **Acceptance:** Defines `ImageRecord`, `PredictionResult`, `FoldMetrics`, `CheckpointMetadata`, `HistoryRecord` with complete type annotations.

- [x] **Task 0.4: Configuration Manager & Reproducibility Core**
  - **Files:** `src/skin_lesion/config/manager.py`, `src/skin_lesion/utils/reproducibility.py`, `tests/test_config.py`
  - **Status:** Complete (10 tests passing)
  - **Acceptance:** `ConfigManager.load()` validates all 8 mandatory sections; `hash_config()` generates deterministic SHA-256; `seed_everything()` configures random, numpy, and torch determinism.

---

### Phase 1: Dataset Ingestion & Leakage-Safe Splits

- [x] **Task 1.1: Dataset Download Script**
  - **Files:** `scripts/download_ham10000.py`, `data/HAM10000/README.md`
  - **Status:** Complete
  - **Acceptance:** Downloads HAM10000 via `kagglehub`, resolves parts 1 & 2 into `data/HAM10000/images_part1` and `images_part2`.

- [x] **Task 1.2: HAM10000 Metadata & Image Integrity Loader**
  - **Files:** `src/skin_lesion/data/loader.py`
  - **Status:** Complete
  - **Acceptance:** Validates 10,015 images across both image folders; validates 7 diagnostic classes; raises `DataLoadError` on corrupted files, duplicates, or missing entries.

- [x] **Task 1.3: Lesion-Grouped 5-Fold Split Generator**
  - **Files:** `src/skin_lesion/data/splits.py`
  - **Status:** Complete
  - **Acceptance:** `StratifiedGroupKFold` grouped on `lesion_id` for 5 outer folds; disjoint ~15% inner validation split; strict lesion non-overlap assertion (`validate_split_integrity`).

- [x] **Task 1.4: PyTorch Dataset Wrapper**
  - **Files:** `src/skin_lesion/data/dataset.py`
  - **Status:** Complete
  - **Acceptance:** `HAM10000Dataset` provides `(image_tensor, label_idx, metadata)`; correctly dispatches training vs. evaluation transforms.

- [x] **Task 1.5: Data Pipeline Unit & Split Integrity Tests**
  - **Files:** `tests/test_label_mapping_integrity.py`, `tests/test_dataset_resolution.py`, `tests/test_zero_lesion_leakage.py`, `tests/test_dataset.py`
  - **Status:** Complete (all passing)

---

### Phase 2: Preprocessing, Augmentation & Quality Gate

- [x] **Task 2.1: DINOv2 Preprocessor & Augmentation Pipeline**
  - **Files:** `src/skin_lesion/model/preprocessor.py`
  - **Status:** Complete
  - **Acceptance:** Bicubic resize (shortest edge 256) + CenterCrop (224×224) + ImageNet normalization; training pipeline with random crop, flips, rotation, color jitter. Safe image loader handles RGB conversion and format checking.

- [x] **Task 2.2: Preprocessor Determinism & Transform Tests**
  - **Files:** `tests/test_preprocessor.py`
  - **Status:** Complete (all passing)

- [x] **Task 2.3: Quality Gate with Blur & EXIF Stripping**
  - **Files:** `src/skin_lesion/inference/quality_gate.py`, `tests/test_quality_gate.py`
  - **Status:** Complete (9 tests passing)
  - **Acceptance:** Validates magic bytes (JPEG/PNG), decodability, minimum dimensions ($224\times 224$), EXIF metadata removal, and OpenCV Laplacian variance blur rejection ($< 20.0$ threshold, $< 35.0$ advisory warning).

- [x] **Task 2.4: Preprocessing Options (Hair Removal & Vignette Flags)**
  - **Files:** `src/skin_lesion/model/preprocessor.py`, `configs/config.yaml`, `tests/test_preprocessor.py`
  - **Status:** Complete (all tests passing)
  - **Acceptance:** `hair_removal` (DullRazor morphological inpainting) and `vignette_crop` flags added to config and preprocessor; guaranteed identical execution at training, validation, and inference via `load_image()`.

---

### Phase 3: DINOv2 Model, Calibration & Checkpoint Selection

- [x] **Task 3.1: DINOv2 Classifier Module**
  - **Files:** `src/skin_lesion/model/classifier.py`, `tests/test_classifier.py`
  - **Status:** Complete (6 tests passing)
  - **Acceptance:** Loads `dinov2_vits14` via `torch.hub`, freezes backbone weights, attaches `nn.Linear(384, 7)` head, extracts 384-dim features, checks 4D shape, and guards against NaN/Inf logits.

- [x] **Task 3.2: Post-Hoc Temperature Scaling (NLL Optimization)**
  - **Files:** `src/skin_lesion/training/calibration.py`, `tests/test_calibration.py`
  - **Status:** Complete (6 tests passing)
  - **Acceptance:** Fits scalar $T > 0$ by minimizing negative log-likelihood via L-BFGS-B; applies scaling and softmax to logits; computes 15-bin Expected Calibration Error (ECE).

- [x] **Task 3.3: Threshold Optimizer with Specificity Constraints**
  - **Files:** `src/skin_lesion/training/thresholds.py`, `tests/test_thresholds.py`
  - **Status:** Complete (5 tests passing)
  - **Acceptance:** Optimizes individual thresholds for high-risk classes subject to a hard constraint of specificity $\ge 0.80$; flags infeasible targets; calibrates global confidence cutoff $\tau_{\text{global}}$ to flag low-confidence predictions as inconclusive.

- [x] **Task 3.4: Checkpoint Selection Engine**
  - **Files:** `src/skin_lesion/training/checkpoint.py`, `tests/test_checkpoint.py`
  - **Status:** Complete (6 tests passing)
  - **Acceptance:** Selects optimal inner-validation checkpoint maximizing mean high-risk recall subject to mean high-risk specificity $\ge 0.80$; breaks ties with macro-F1.

- [x] **Task 3.5: Decision Policy Engine**
  - **Files:** `src/skin_lesion/inference/decision_policy.py`, `tests/test_decision_policy.py`
  - **Status:** Complete (7 tests passing)
  - **Acceptance:** Ranks predictions by probability, evaluates global confidence gating (`confidence < global_thresh`), and applies independent risk escalation for `mel`, `bcc`, and `akiec` regardless of rank order. Returns typed `PredictionResult`.

- [x] **Task 3.6: Model Bundle Specification, Serialization & Loader**
  - **Files:** `src/skin_lesion/model/bundle.py`, `tests/test_model_bundle.py`
  - **Status:** Complete (6 tests passing)
  - **Acceptance:** Defines self-contained `ModelBundle` with weights, calibration temperature $T$, decision thresholds, preprocessor config, semver, and SHA-256 config hash. Supports multi-backbone dispatch (`dinov2_vits14`, `convnext_tiny`).

- [x] **Task 3.7: Prediction Service (End-to-End Inference Coordinator)**
  - **Files:** `src/skin_lesion/inference/prediction_service.py`, `tests/test_prediction_service.py`
  - **Status:** Complete (9 tests passing)
  - **Acceptance:** Coordinates the complete runtime inference chain: `QualityGate` $\to$ Preprocessor $\to$ Classifier $\to$ `TemperatureScaler` $\to$ `DecisionPolicy`. Supports byte buffers, PIL images, and file paths.

---

### Phase 4: Cross-Validation Training & OOF Artifact Pipeline

- [x] **Task 4.1: DINOv2 Trainer & Loss Functions**
  - **Files:** `src/skin_lesion/training/trainer.py`, `tests/test_trainer.py`
  - **Status:** Complete (15 tests passing)
  - **Acceptance:** Implemented `compute_class_weights()`, `log_class_distribution()`, `create_oversampling_sampler()`, and `DINOv2Trainer` with AdamW optimizer, validation gating with `CheckpointSelector`, early stopping, and `run_imbalance_ablation()`.

- [x] **Task 4.2: Full 5-Fold Cross-Validation & Checkpoint Export Pipeline**
  - **Files:** `scripts/train.py`, `tests/test_train_pipeline.py`
  - **Status:** Complete (2 tests passing)
  - **Acceptance:** Implemented complete 5-fold cross-validation pipeline in `scripts/train.py`. Handles lesion-grouped inner/outer splits with zero leakage, temperature scaling, threshold optimization, held-out outer fold test prediction, inner-validation-based deployment bundle selection, and artifact exports (`model_bundle.pth`, fold checkpoints, `cv_summary.json`).

- [x] **Task 4.3: Out-of-Fold (OOF) Predictions Artifact Serialization**
  - **Files:** `src/skin_lesion/training/oof_recorder.py`, `scripts/train.py`, `tests/test_oof_recorder.py`
  - **Status:** Complete (10 tests passing)
  - **Acceptance:** Implemented `OOFRecorder` validating 100% schema compliance (`image_id`, `lesion_id`, `dx`, `fold_idx`, `logits_*`, `prob_*`, `predicted_class`, `model_version`, `temperature`, `high_risk_threshold`, validation metrics). Enforces zero duplicate image IDs and exact 10,015 row coverage.

- [x] **Task 4.4: Training Pipeline End-to-End Smoke Test**
  - **Files:** `tests/test_training_pipeline_smoke.py`
  - **Status:** Complete (2 tests passing)
  - **Acceptance:** Lightweight smoke test using synthetic dataset asserting that training, calibration, checkpoint selection, and OOF artifact generation complete without errors, verifying both end-to-end multi-fold execution and checkpoint `--resume`.

---

### Phase 5: Evaluation Metrics, OOF Analysis & Model Card

- [x] **Task 5.1: Comprehensive Metrics Calculator**
  - **Files:** `src/skin_lesion/evaluation/oof.py`, `tests/test_oof_evaluation.py`
  - **Status:** Complete (17 tests passing)
  - **Acceptance:** Per-class precision, recall, specificity, F1-score; high-risk recall composite; macro-averaged and weighted F1; $7\times 7$ confusion matrix; `mel`-vs-`nv` directional and bidirectional confusion rates; ROC-AUC and PR-AUC per class; 15-bin ECE before/after scaling; leakage-safe high-risk sensitivity at 90% specificity.

- [x] **Task 5.2: OOF Evaluator with Lesion-Grouped Bootstrap Confidence Intervals**
  - **Files:** `src/skin_lesion/evaluation/oof.py`, `tests/test_oof_evaluation.py`
  - **Status:** Complete
  - **Acceptance:** Ingests validated `oof_predictions.parquet`. Computes 95% bootstrap confidence intervals (1,000 iterations) **resampled strictly by `lesion_id` groups**.

- [x] **Task 5.3: Offline Evaluation CLI Script**
  - **Files:** `scripts/evaluate.py`, `tests/test_oof_evaluation.py`
  - **Status:** Complete
  - **Acceptance:** CLI entry point reading schema-validated OOF artifact, executing `OOFEvaluator`, computing lesion-clustered bootstrap CIs, and exporting comprehensive JSON report to `artifacts/reports/oof_evaluation.json`.

- [x] **Task 5.4: Automated Model Card Generator**
  - **Files:** `src/skin_lesion/evaluation/model_card.py`, `scripts/generate_model_card.py`, `tests/test_model_card.py`
  - **Status:** Complete (10 tests passing)
  - **Acceptance:** Programmatically generates `artifacts/model_cards/model_card.md` with all 8 mandatory sections, disclaimers, training data breakdown, pooled 5-fold evaluation, and clear separation between pooled CV performance and deployed single-fold bundle.

---

### Phase 6: Persistence DAL, Audit Logging & Retention Policy

- [x] **Task 6.1: SQLite Connection Manager with Strict Foreign Keys**
  - **Files:** `src/skin_lesion/persistence/connection.py`, `tests/test_persistence_connection.py`
  - **Status:** Complete (8 tests passing)
  - **Acceptance:** SQLite connection pool with WAL mode (`PRAGMA journal_mode = WAL;`) and mandatory foreign key enforcement (`PRAGMA foreign_keys = ON;`). Auto-initializes schema from `docs/schema.sql`.

- [x] **Task 6.2: Private EXIF-Sanitized Image Store**
  - **Files:** `src/skin_lesion/persistence/image_store.py`, `tests/test_image_store.py`
  - **Status:** Complete (11 tests passing)
  - **Acceptance:** Stores images as EXIF-stripped RGB PNGs in `data/sanitized_images/` with non-predictable UUID storage keys.

- [x] **Task 6.3: Prediction Repository for All Entities**
  - **Files:** `src/skin_lesion/persistence/repository.py`, `tests/test_repository.py`
  - **Status:** Complete (11 tests passing)
  - **Acceptance:** Manages model versions, atomic prediction + probabilities inserts, audit event logging, paginated listing with filters, and cascade deletion.

- [x] **Task 6.4: History Manager with Opt-In Consent & Automated Retention**
  - **Files:** `src/skin_lesion/persistence/history.py`, `tests/test_history_manager.py`
  - **Status:** Complete (15 tests passing)
  - **Acceptance:** Strict opt-in consent gating (`consent_given == True`), 90-day retention cleanup purging expired records and orphan images, startup lifecycle hook, and fail-soft error handling.

---

### Phase 7: Streamlit UI Dashboard & Usability Milestone

- [x] **Task 7.1: Main Streamlit Application Shell & Navigation**
  - **Files:** `src/skin_lesion/app/streamlit_app.py`, `scripts/run_app.py`, `src/skin_lesion/app/styles/theme.css`
  - **Status:** Complete
  - **Acceptance:** Wide layout with responsive sidebar navigation across all four views (Upload & Triage, Metrics & Audit, Model Card, Case History). Persistent non-diagnostic disclaimer banner and real-time model availability status indicator. Automated 90-day retention cleanup executes on startup.

- [x] **Task 7.2: Upload & Triage View**
  - **Files:** `src/skin_lesion/app/pages/upload.py`, `src/skin_lesion/app/components.py`
  - **Status:** Complete
  - **Acceptance:** Drag-and-drop file uploader (JPEG/PNG). Quality gate validation surfacing sharpness scores and format/resolution warnings. Side-by-side display of uploaded image and ranked probability distribution. Inconclusive alert banner for low-confidence predictions. Independent high-risk escalation banners for `mel`, `bcc`, and `akiec` regardless of rank order. Opt-in consent checkbox for case saving.

- [x] **Task 7.3: Metrics, Model Card & History Views**
  - **Files:** `src/skin_lesion/app/pages/metrics.py`, `src/skin_lesion/app/pages/model_card.py`, `src/skin_lesion/app/pages/history.py`
  - **Status:** Complete
  - **Acceptance:**
    - **Metrics Tab:** Interactive Plotly confusion matrix (raw counts / normalized percentages toggle), per-class clinical metrics table with high-risk priority ordering, ROC and PR curves, ECE calibration curve, and false-negative melanoma gallery.
    - **Model Card Tab:** Dynamically renders `model_card.md` with explicit clinical disclaimers, training hyperparameters, and validation metrics.
    - **History Tab:** Paginated audit log of saved cases with date/class filters, thumbnail previews, confidence indicators, and individual deletion action.

- [x] **Task 7.4: End-to-End Usability Verification Milestone**
  - **Files:** `tests/test_e2e_workflow.py`, `tests/test_app_artifact_loading.py`, `tests/test_app_context.py`, `tests/test_app_metrics_matrix.py`, `docs/usability_evaluation.md`, `docs/quality_gate_calibration.md`
  - **Status:** Complete (17 tests passing across suite)
  - **Acceptance:** Verified complete upload $\to$ quality gate $\to$ prediction $\to$ independent risk flags $\to$ opt-in consent save $\to$ retrieval $\to$ deletion cycle. Documented protocol for 3 external clinical reviewers and multi-resolution layout evaluations.

---

### Phase 8: Post-MVP Advanced Modeling & Ensembling

- [x] **Task 8.1: Parameter-Efficient Fine-Tuning (DINOv2-LoRA)**
  - **Files:** `configs/config_lora.yaml`, `artifacts/lora/bundles/model_bundle.pth`, `artifacts/lora/reports/oof_evaluation.json`
  - **Status:** Complete
  - **Acceptance:** LoRA adaptation ($r=8, \alpha=16$) on attention QKV layers of top 4 transformer blocks (51,847 trainable parameters, 0.23% of total). Achieves **70.02% Top-1 Accuracy**, **0.5786 Macro-F1**, and **69.19% High-Risk Sensitivity** at 90% specificity (+9.72% over baseline).

- [x] **Task 8.2: ConvNeXt Modern Convolutional Architecture**
  - **Files:** `src/skin_lesion/model/classifier.py` (`ConvNeXtClassifier`), `configs/config_convnext.yaml`, `artifacts/convnext/bundles/model_bundle.pth`, `artifacts/convnext/reports/oof_evaluation.json`
  - **Status:** Complete
  - **Acceptance:** Full 5-fold cross-validation with ConvNeXt-Tiny (frozen backbone + Stage 3 fine-tuned + 7-class linear head). Achieves **69.28% Top-1 Accuracy** and drops Melanoma-Nevus confusion to **12.89%**.

- [x] **Task 8.3: ViT + CNN Late Fusion Ensemble**
  - **Files:** `scripts/ensemble.py`, `configs/config_ensemble.yaml`, `artifacts/ensemble/reports/oof_evaluation.json`
  - **Status:** Complete
  - **Acceptance:** Late fusion soft voting combining DINOv2-LoRA and ConvNeXt-Tiny across all 10,015 OOF samples. Establishes project state-of-the-art: **73.30% Top-1 Accuracy** (+7.78% vs baseline), **72.38% Balanced Accuracy** (+7.73%), **88.88% Top-2 Accuracy**, **0.6145 Macro-F1** (+21.4% relative), and **88.52% BCC Recall**.

- [x] **Task 8.4: Visual Telemetry Dashboards**
  - **Files:** `src/skin_lesion/visualization/training_visualizer.py`, `artifacts/ensemble/reports/visuals/`, `artifacts/convnext/reports/visuals/`, `artifacts/lora/reports/visuals/`
  - **Status:** Complete
  - **Acceptance:** Generated high-contrast confusion matrices, multi-class ROC & PR curves, 4-panel training progression curves, clinical operating frontier, and ensemble blend weight sweep ($w_{\text{ViT}}$ vs $w_{\text{CNN}}$).

---

### Phase 9: Dual Personas, Authentication & Role-Scoped Case History / Audit

> Design details, DDL, findings (F1–F10), permission matrix, and open decisions (D1–D6) live in `implementation-plan.md` → Phase 9. Recommended order: 9.0 → 9.1 → 9.2 → 9.3 → 9.4 → 9.5 → 9.6 → (9.7 ∥ 9.8 ∥ 9.9) → 9.10 → 9.11. Tests are written alongside each task, with 9.10 as the consolidation gate.

- [x] **Task 9.0: Sign Off Open Decisions (D1–D6)**
  - **Files:** `.docs.local/implementation-plan.md`
  - **Status:** Complete
  - **Acceptance:** Signed off: **D1** (anyone may self-register as `ml_reviewer`, configurable), **D2** (fresh DB; purge any pre-v2 unowned prediction rows during v1→v2 migration), **D3** (reviewers can save own cases, cannot delete doctor cases), **D4** (ML review verdicts hidden from doctors), **D5** (`ON DELETE CASCADE` preserved), and **D6** (cookie-backed session persistence via `derma_session` cookie + `user_sessions` table).

- [x] **Task 9.1: Schema v2 & Idempotent Versioned Migration**
  - **Files:** `docs/schema.sql`, `src/skin_lesion/persistence/migrations.py`, `src/skin_lesion/persistence/connection.py`, `tests/fixtures/schema_v1.sql`, `tests/test_schema_migration.py`, `tests/test_foreign_keys_v2.py`
  - **Status:** Complete (17 tests passing across `test_persistence_connection`, `test_schema_migration`, `test_foreign_keys_v2`)
  - **Subtasks:**
    - [x] Add `users` (`user_id`, unique `COLLATE NOCASE` `username`, salted `password_hash`, `role CHECK IN ('doctor','ml_reviewer')`, `display_name`, `is_demo`, `created_at`, `last_login_at`).
    - [x] Add `user_sessions` (`session_token_hash` PK, `user_id` FK `ON DELETE CASCADE`, `created_at`, `expires_at`, `revoked_at`).
    - [x] Add `predictions.user_id REFERENCES users`, plus telemetry `blur_score`, `config_hash`, `latency_ms`.
    - [x] Rebuild `audit_events` with `actor_user_id` (FK) / `actor_role` (`doctor|ml_reviewer|system`) and event types `note_added`, `review_submitted`.
    - [x] Add append-only `case_reviews` (doctor `clinical_notes`; reviewer `review_status`, `reviewer_label`, `failure_mode_tags_json`, `failure_mode_notes`) with kind/role `CHECK` and `ON DELETE CASCADE`.
    - [x] Add `auth_events` (`registered|login|demo_login|login_failed|logout`).
    - [x] Add indexes on `predictions(user_id, created_at)`, `audit_events(actor_user_id, event_at)`, `case_reviews(prediction_id, review_kind, review_id)`, `auth_events(username, event_at)`, `user_sessions(user_id, expires_at)`.
    - [x] `initialize_schema()` runs `migrations.migrate_if_needed()` **before** replaying `schema.sql`; tracks `PRAGMA user_version = 2`.
    - [x] Legacy v1 upgrade path: `foreign_keys=OFF` → `BEGIN IMMEDIATE` → re-check version → purge any pre-v2 unowned prediction rows (per D2, keeping `model_versions`) → guarded `ALTER`s/rebuild → `foreign_key_check` → commit; `finally` restores and re-asserts `foreign_keys=ON`.
  - **Acceptance:** Fresh DB and migrated legacy DB yield equivalent v2 schemas; startup on an existing v1 DB succeeds, preserves `model_versions`, purges unowned pre-v2 predictions, and sets `user_version = 2`; re-running is a no-op; a failed migration rolls back cleanly.

- [x] **Task 9.2: Password Hashing, Cookie Sessions & `UserRepository`**
  - **Files:** `src/skin_lesion/persistence/security.py`, `src/skin_lesion/persistence/users.py`, `src/skin_lesion/dataclasses.py` (`Role`, `UserRecord`, `CaseReview`), `src/skin_lesion/exceptions.py` (`AuthenticationError`, `AuthorizationError`, `DuplicateUserError`), `tests/test_security.py`, `tests/test_user_repository.py`
  - **Status:** Complete (20 tests passing across `test_security` and `test_user_repository`)
  - **Subtasks:**
    - [x] `hash_password` / `verify_password` / `needs_rehash` (PBKDF2-HMAC-SHA256, 16-byte salt, `hmac.compare_digest`, `'!'` = unusable); username/password validators (password 8–128 chars).
    - [x] `register`, `authenticate` (dummy hash for unknown users, `last_login_at`, opportunistic rehash), `get_by_id`, `get_by_username`, `is_locked_out`, `ensure_demo_users`, `login_demo`, `record_auth_event`.
    - [x] Cookie session token management: `create_session(user_id, ttl_days)` (32-byte `secrets.token_urlsafe`, stores SHA-256 hash in `user_sessions`), `resolve_session(raw_token)`, `revoke_session(raw_token)`, `purge_expired_sessions()`.
  - **Acceptance:** `UserRecord` never exposes the password hash; duplicate usernames rejected case-insensitively; demo accounts cannot be entered through the password form; session tokens resolve valid users and reject expired/revoked tokens; every auth action writes an `auth_events` row.

- [x] **Task 9.3: Actor-Aware Repository & Role-Scoped `HistoryManager`**
  - **Files:** `src/skin_lesion/persistence/repository.py`, `src/skin_lesion/persistence/history.py`, `src/skin_lesion/persistence/__init__.py`, `tests/test_role_scoped_history.py`
  - **Status:** Complete (4 tests in `test_role_scoped_history` + 26 existing repository/history tests passing)
  - **Subtasks:**
    - [x] `insert_prediction(..., actor, clinical_note)` atomically writes prediction + probabilities + `saved` audit + optional note + `note_added` audit.
    - [x] New filters: `user_id`, `model_version`, `risk_flag` (`json_each`), `review_status` (incl. `unreviewed`), `owner_username`, `quality_warning`; `p.`-qualified columns; remove duplicate `max_confidence` clause.
    - [x] `LEFT JOIN` latest `ml_review` + owner username in list/count; `summary_counts`, `distinct_model_versions`, `insert_review`, `list_reviews`, actor-joined `list_audit_events`, `review_analytics`.
    - [x] `HistoryManager` methods take `actor`: `save_prediction`, `list_history`, `count_history`, `summary_counts`, `get_case`, `record_view`, `delete_record`, `add_clinical_note`, `submit_review`, `list_reviews`, `list_audit_events`; raise `AuthorizationError` on role/ownership violations.
    - [x] Extend `HistoryRecord` with optional `user_id`, `owner_username`, `blur_score`, `config_hash`, `latency_ms`, `review_status`, `reviewer_label`, `clinical_note_preview` (default `None`).
  - **Acceptance:** Doctors can only read/modify their own cases (non-owned IDs behave as not found); ML Reviewers see all saved cases across users; every audit row written in Phase 9 carries actor ID and role.

- [x] **Task 9.4: Persistence Wiring & Auth Configuration**
  - **Files:** `src/skin_lesion/persistence/history.py` (`build_persistence`), `src/skin_lesion/app/services.py`, `configs/config.yaml`, `src/skin_lesion/config/manager.py`, `tests/test_history_manager.py`, `tests/test_user_repository.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] `build_persistence()` returns `PersistenceServices(db, history, users)` on one shared connection manager; keep `build_history_manager()` wrapper.
    - [x] `get_persistence()` / `get_user_repository()` / `get_auth_config()` cached resources; optional `DERMAAI_DB_PATH` override.
    - [x] Optional `auth` config section (demo toggle, self-registration roles, password policy, PBKDF2 iterations, lockout, `cookie_name`, `cookie_ttl_days`) validated only when present.
  - **Acceptance:** Existing configs (`config_lora.yaml`, `config_convnext.yaml`) still load; app starts with and without the `auth` section.

- [x] **Task 9.5: Authentication Gate, Cookie Persistence & Session State**
  - **Files:** `src/skin_lesion/app/auth.py`, `src/skin_lesion/app/streamlit_app.py`, `src/skin_lesion/app/context.py`, `src/skin_lesion/app/styles/theme.css`, `tests/test_app_auth.py`, `tests/test_app_context.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Login + Register tabs via `st.form` (`type="password"`, generic error, lockout notice) and **Demo Doctor** / **Demo ML Reviewer** buttons.
    - [x] Cookie persistence: `current_user()` restores session from `st.context.cookies` (via `users_repo.resolve_session(token)`) when `st.session_state` is empty (e.g. after browser refresh).
    - [x] `sign_in()` clears all session state, issues a DB session + sets the `derma_session` browser cookie, and stores `derma_auth_user`; `sign_out()` logs `logout`, revokes the DB session, expires the cookie, calls `st.session_state.clear()`, and reruns.
    - [x] `require_role()` guard; gate runs before the model bundle loads and `st.stop()`s for anonymous visitors.
    - [x] Owner-stamp `derma_analysis`; `current_context()` ignores contexts owned by another user; `analysis_view()` reads persisted telemetry.
  - **Acceptance:** No page, nav, or model loading is reachable while signed out; valid cookie keeps user signed in across page refresh; after sign-out, the DB session is revoked and no `derma_analysis`, `derma_prediction`, consent, history, or nav keys remain.

- [x] **Task 9.6: Persona-Aware Sidebar & Navigation**
  - **Files:** `src/skin_lesion/app/streamlit_app.py`, `src/skin_lesion/app/components.py`, `src/skin_lesion/app/styles/theme.css`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Page registry by stable ID (`triage`, `cases`, `evidence`, `model_card`) with per-role labels; nav key `derma_navigation_<role>`.
    - [x] Sidebar user card (display name, `@username`, role badge, demo tag, Sign out); header shows persona.
  - **Acceptance:** Doctor sees *Upload & Triage · My Case History · Model Evidence · Model Card*; ML Reviewer sees *Inference Lab · Review Queue · Metrics & Audit · Model Card*.

- [x] **Task 9.7: Upload & Triage Persona Views**
  - **Files:** `src/skin_lesion/app/pages/upload.py`, `src/skin_lesion/app/components.py`, `src/skin_lesion/inference/decision_policy.py` (`explain()`), `tests/test_app_auth.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Doctor: class / inconclusive state, confidence, `risk_flags`, QualityGate pass/borderline, top-3, template `plain_language_takeaway()`, optional clinical note on save (persists telemetry + note atomically).
    - [x] Reviewer: blur score vs. thresholds, `DecisionPolicy.explain()` trace (τ_global, per-class τ_c, triggers), full probability table/chart, bundle panel (backbone, LoRA, temperature, `config_hash`, version), ensemble "N/A — single-backbone bundle", latency/device.
    - [x] Reviewer-only "View as Doctor" preview toggle.
  - **Acceptance:** Doctor view contains no raw telemetry; reviewer trace matches `apply_decision_logic()` output for every prediction.

- [x] **Task 9.8: My Case History & Review Queue**
  - **Files:** `src/skin_lesion/app/pages/history.py`, `tests/test_app_auth.py`, `tests/test_role_scoped_history.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Replace raw unscoped SQL with `summary_counts(actor)`.
    - [x] Doctor: own-case KPIs (incl. expiring ≤ 14 days), table with retention expiry + note snippet, note timeline + "Add note", own audit trail, delete own case.
    - [x] Reviewer: filters (`inconclusive`, `risk_flags`, `model_version`, `review_status`, owner, dates, QG warning), "needs attention" sort, telemetry columns, review form (status, `reviewer_label`, failure-mode tags/notes), actor-attributed audit trail, CSV export (`records_to_csv`).
    - [x] Role-namespaced pagination/filter session keys.
  - **Acceptance:** A doctor never sees another user's case, counts, or class distribution; reviewer submissions append `case_reviews` rows and `review_submitted` audit events without touching `predictions`.

- [x] **Task 9.9: Metrics & Audit Gating**
  - **Files:** `src/skin_lesion/app/pages/metrics.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Doctor "Model Evidence": headline pooled metrics with CIs, deployed bundle identity, limitations; technical plots hidden.
    - [x] Reviewer: existing full audit page + Review Analytics (status mix, label agreement, per-version counts, failure-mode tags; labelled as non-ground-truth) + Access Log (`auth_events`).
    - [x] Case audit section switched to scoped `HistoryManager` calls.
  - **Acceptance:** Confusion matrix / ROC / calibration / FN gallery render only for `ml_reviewer`.

- [x] **Task 9.10: Tests & Verification**
  - **Files:** `tests/test_security.py`, `tests/test_user_repository.py`, `tests/test_schema_migration.py`, `tests/test_foreign_keys_v2.py`, `tests/test_role_scoped_history.py`, `tests/test_app_auth.py`; updates to `test_persistence_connection.py`, `test_repository.py`, `test_history_manager.py`, `test_e2e_workflow.py`, `test_app_context.py`
  - **Status:** Complete (93 tests passing across persistence, security, migration, role-scoping, auth, and E2E suites)
  - **Subtasks:**
    - [x] Password hashing (format, salts, wrong/tampered/unusable hashes, length bounds, rehash).
    - [x] User creation/auth & cookie sessions (duplicates, invalid role at repo + DB `CHECK`, demo login restrictions, lockout, auth events, `create_session` / `resolve_session` / expiry / `revoke_session`).
    - [x] Foreign keys (unknown `user_id`, unknown review prediction/author, cascade of `case_reviews` + `audit_events` + `user_sessions`).
    - [x] Role-scoped filtering (doctor isolation, reviewer cross-user filters, scoped counts, cross-role write denial, atomic save-with-note).
    - [x] Migration of a v1 DB without `user_id` (purges unowned pre-v2 prediction rows per D2, preserves `model_versions`, sets `user_version = 2`, passes FK check, idempotent re-run, rollback on injected failure, fresh ≡ migrated schema).
    - [x] Auth flows (gate, demo personas, cookie auto-restore across fresh session, logout revokes cookie + clears state, nav isolation); `DecisionPolicy.explain()` parity; takeaway templates; CSV export.
    - [x] Verified migration against a copy of `data/skin_classifier.db` with both demo personas provisioned.
  - **Acceptance:** Full suite passes (existing + new); hashing tests use reduced iterations for speed.

- [x] **Task 9.11: Documentation**
  - **Files:** `README.md`, `docs/auth_and_roles.md`, `docs/usability_evaluation.md`, `docs/schema.sql` header
  - **Status:** Complete
  - **Acceptance:** Permission matrix, demo sign-in, hashing parameters, cookie session lifecycle, migration procedure, and known limitations (shared demo accounts, no external IdP) documented.

---

### Phase 10: Visual RAG Atlas & Persona-Tailored Nearest-Neighbor Retrieval

- [x] **Task 10.1: Visual RAG Engine & Lesion-Deduplicated Cosine Index**
  - **Files:** `src/skin_lesion/inference/visual_rag.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Define `RAGNeighbor` and `RAGQueryResult` dataclasses (cosine similarity, L2 distance, `image_id`, `lesion_id`, `dx`, `dx_type`, `age`, `sex`, `localization`, `oof_predicted_class`, `oof_confidence`, `oof_fold`, `oof_correct`).
    - [x] Implement `VisualRAGIndex` with `.save()` / `.load()` (`.npz`), L2 normalization, exact inner-product search, strict **`lesion_id` deduplication**, self-match exclusion, counterfactual neighbor lookup (nearest neighbor from top competing/high-risk class), neighborhood vote distribution, and OOD low-density warning.
    - [x] Resolve HAM10000 image paths across `data/HAM10000/images_part1` and `images_part2`.
  - **Acceptance:** Queries return strictly distinct `lesion_id` neighbors ranked by descending cosine similarity in <5 ms, plus a valid counterfactual neighbor from a competing class.

- [x] **Task 10.2: HAM10000 RAG Index Builder CLI & Precomputed Artifact**
  - **Files:** `scripts/build_rag_index.py`, `artifacts/rag/ham10000_rag_index.npz`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Build CLI joining `data/HAM10000/HAM10000_metadata.csv` with `artifacts/lora/reports/oof_predictions.parquet` and extracting 384-d `DINOv2-LoRA` embeddings.
    - [x] Support `--per-class` stratified sampling and `--full` indexing.
    - [x] Generate and persist `artifacts/rag/ham10000_rag_index.npz`.
  - **Acceptance:** Index artifact builds cleanly, covers all 7 HAM10000 classes with OOF metadata attached, and loads via cached `get_visual_rag_index()` in `services.py`.

- [x] **Task 10.3: Live 384-d Feature Capture in `PredictionService` & `EnsemblePredictionService`**
  - **Files:** `src/skin_lesion/inference/prediction_service.py`, `src/skin_lesion/app/services.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] Capture the pre-head 384-d DINOv2 embedding (`last_embedding`) during `PredictionService.predict()` (and from `vit_service.last_embedding` in `EnsemblePredictionService.predict()`), with an on-demand DINOv2-LoRA embedding helper when `ConvNeXt-Tiny` is run standalone.
  - **Acceptance:** Every inference call populates a 384-d L2-normalizable query vector without running a duplicate DINOv2 forward pass.

- [x] **Task 10.4: Persona-Differentiated Visual RAG UI in `upload.py`**
  - **Files:** `src/skin_lesion/app/pages/upload.py`
  - **Status:** Complete
  - **Subtasks:**
    - [x] **Doctor View (*"Similar Reference Cases · HAM10000 Clinical Atlas"*):** Top-3 distinct reference lesions with dermoscopic thumbnails, confirmed diagnosis, confirmation method (`Histopathology`, `Follow-up`, `Consensus`), patient age/sex/anatomical site, qualitative similarity match badge, and an Atlas Consensus / High-Risk Divergence callout.
    - [x] **ML Reviewer View (*"Visual RAG · Embedding Neighborhood & Counterfactual Inspector"*):** Configurable $K \in \{3, 5, 8\}$, class filter, cosine similarity & L2 distance telemetry, ground-truth `dx` vs. held-out `oof_predicted_class` (`oof_correct` error correlation), neighborhood class vote distribution, OOD density indicator, and a **Contrastive / Counterfactual Neighbor** comparison card.
  - **Acceptance:** Doctor sees clinical atlas cards without OOF/embedding jargon; ML Reviewer sees full embedding distances, OOF error correlation, and counterfactual boundary cases.

- [x] **Task 10.5: Visual RAG Unit, Integration & AppTest Verification**
  - **Files:** `tests/test_visual_rag.py`, `tests/test_app_auth.py`
  - **Status:** Complete
  - **Acceptance:** All unit tests for `VisualRAGIndex` (L2 normalization, `lesion_id` deduplication, counterfactual search, consensus & OOD metrics) and full `AppTest` walkthrough pass.

---

## Acceptance Criteria & Definition of Done for MVP

1. **Safety-First High-Risk Detection:**
   - Melanoma and Basal Cell Carcinoma recall evaluated and reported at $\ge 0.80$ class-specific specificity.
   - Independent high-risk warnings trigger whenever $p_c \ge \tau_c$, even if ranked below benign classes.
   - Low-confidence predictions trigger an explicit `inconclusive` referral flag rather than forcing a top-1 guess.
2. **Leakage-Free Validation:**
   - Zero `lesion_id` overlap between training, validation, and test sets.
   - Outer-fold test sets used strictly for evaluation, never for checkpoint selection or calibration.
3. **Calibrated Confidence:**
   - Multi-class Expected Calibration Error (ECE) evaluated across 15 equal-width bins with post-scaling audit.
4. **Reproducibility & Integrity:**
   - Every inference result stamps `model_version` and configuration SHA-256 hash.
   - Deterministic transforms between evaluation and runtime inference.
5. **Patient Privacy & Fail-Safe Persistence:**
   - Strict opt-in consent: no data saved without explicit user action.
   - EXIF data stripped from all stored images; private UUID image store outside web root.
   - Automated 90-day retention cleanup.
   - Database unavailability does not block prediction display.
6. **Regulatory & Clinical Transparency:**
   - Persistent non-diagnostic disclaimer and dermoscopic-only limitation on all views.
   - Model card clearly separates aggregate CV procedure results from the single served bundle.

## Definition of Done for Phase 9 (Dual Personas & Role-Scoped Audit)

7. **Authentication, Cookie Persistence & Session Hygiene:**
   - No workspace page or model loading reachable without sign-in; demo sign-in is one click.
   - Passwords stored only as salted PBKDF2-SHA256 hashes; generic login errors; failed-attempt throttling.
   - Opaque browser cookie (`derma_session`) backed by hashed tokens in `user_sessions` keeps users signed in across browser refreshes and is revoked on sign-out.
   - Sign-in and sign-out fully reset `st.session_state` (no cross-user `derma_analysis` leakage).
8. **Role-Scoped Data Access:**
   - Ownership and role checks enforced in `HistoryManager`, verified by tests independent of the UI.
   - Doctors see only their own cases and counts; ML Reviewers see all saved cases across users.
9. **Non-Destructive Annotations & Attributed Audit:**
   - Clinical notes and ML reviews are append-only `case_reviews` rows; prediction rows are never modified.
   - Every Phase 9 case event records `actor_user_id` + `actor_role`; auth events recorded in `auth_events`.
10. **Safe Upgrade Path:**
    - Existing v1 SQLite databases migrate automatically and idempotently to v2, purging any pre-v2 unowned prediction rows while preserving `model_versions`, with full rollback on failure.
