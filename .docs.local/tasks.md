# Skin Lesion Classifier (DINOv2) — Implementation Task Tracker (`tasks.md`)

**Document Version:** 1.1.0  
**Audit Date:** 2026-11-17  
**Repository Git Revision:** `a978955`  
**Standardized Backbone:** Pretrained DINOv2 Vision Transformer (`dinov2_vits14`, 384-dim, 14×14 patch size) + 7-class linear head  
**Dataset:** HAM10000 (10,015 dermatoscopic images, 7 classes)  
**Intended Use:** Research prototype for dermoscopy triage screening support. **Not a certified diagnostic device.**

---

## Requirements Precedence & Approved Design Decisions

To resolve conflicts between the PRD and the Software Design Document (SDD), the following binding decisions govern the implementation:

1. **Backbone Architecture (Design §1.6 & §3.5 takes precedence):**
   - Standardize on `dinov2_vits14` with a frozen backbone and trained 7-class linear head for the MVP baseline. (CNN backbones and ViT fine-tuning deferred to Phase 1.5).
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

---

## Progress Dashboard

```
Total MVP Tasks: 36
[x] Completed:   31
[ ] Pending:     5
Progress:        [██████████████████████████░░░░] 86.1%
```

| Phase | Milestone | Total Tasks | Completed | Status |
|:---:|---|:---:|:---:|:---:|
| **0** | Environment, Scaffolding & Configuration | 4 | 4 | ✅ Complete |
| **1** | Dataset Ingestion, Leakage-Safe Splits & Tests | 5 | 5 | ✅ Complete |
| **2** | Preprocessing, Augmentation & Quality Gate | 4 | 4 | ✅ Complete |
| **3** | DINOv2 Model, Calibration & Checkpoint Selection | 7 | 7 | ✅ Complete |
| **4** | Cross-Validation Training & OOF Artifact Pipeline | 4 | 3 | In Progress |
| **5** | Evaluation Metrics, OOF Analysis & Model Card | 4 | 4 | ✅ Complete |
| **6** | Persistence DAL, Audit Logging & Retention Policy | 4 | 4 | ✅ Complete |
| **7** | Streamlit UI Dashboard & Usability Milestone | 4 | 0 | Pending |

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
  - **Acceptance:** Validates magic bytes (JPEG/PNG), decodability, minimum dimensions ($224\times 224$), EXIF metadata removal, and OpenCV Laplacian variance blur rejection ($< 100.0$).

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
  - **Acceptance:** Fits scalar $T > 0$ by minimizing negative log-likelihood via L-BFGS-B; applies scaling and softmax to logits (supporting both Torch and NumPy); computes 15-bin Expected Calibration Error (ECE).

- [x] **Task 3.3: Threshold Optimizer with Specificity Constraints**
  - **Files:** `src/skin_lesion/training/thresholds.py`, `tests/test_thresholds.py`
  - **Status:** Complete (5 tests passing)
  - **Acceptance:** Optimizes individual thresholds for high-risk classes subject to a hard constraint of specificity $\ge 0.80$; flags infeasible targets; calibrates global confidence cutoff $\tau_{\text{global}}$ to flag low-confidence predictions as inconclusive.

- [x] **Task 3.4: Checkpoint Selection Engine**
  - **Files:** `src/skin_lesion/training/checkpoint.py`, `tests/test_checkpoint.py`
  - **Status:** Complete (6 tests passing)
  - **Acceptance:** Selects optimal inner-validation checkpoint maximizing mean high-risk recall subject to mean high-risk specificity $\ge 0.80$; breaks ties with macro-F1; falls back safely to highest macro-F1 with warning if constraint is unsatisfied.

- [x] **Task 3.5: Decision Policy Engine**
  - **Files:** `src/skin_lesion/inference/decision_policy.py`, `tests/test_decision_policy.py`
  - **Status:** Complete (7 tests passing)
  - **Acceptance:** Ranks predictions by probability, evaluates global confidence gating (`confidence < global_thresh`), and applies independent risk escalation for `mel`, `bcc`, and `akiec` regardless of rank order. Returns typed `PredictionResult`.

- [x] **Task 3.6: Model Bundle Specification, Serialization & Loader**
  - **Files:** `src/skin_lesion/model/bundle.py`, `tests/test_model_bundle.py`
  - **Status:** Complete (6 tests passing)
  - **Acceptance:** Defines self-contained `ModelBundle` with weights, calibration temperature $T$, decision thresholds, preprocessor config, semver, and SHA-256 config hash. Enforces strict schema validation, round-trip serialization via `save_bundle()` / `load_bundle()`, hash verification (`ConfigError`), preprocessing parity, and corrupted bundle detection.

- [x] **Task 3.7: Prediction Service (End-to-End Inference Coordinator)**
  - **Files:** `src/skin_lesion/inference/prediction_service.py`, `tests/test_prediction_service.py`
  - **Status:** Complete (9 tests passing)
  - **Acceptance:** Coordinates the complete runtime inference chain: `QualityGate` $\to$ `DINOv2Preprocessor` $\to$ `DINOv2Classifier` $\to$ `TemperatureScaler` $\to$ `DecisionPolicy`. Enforces non-finite guards, rejects unreadable/blurry/low-res inputs with `QualityGateError`, supports raw bytes, PIL images, and file paths, and satisfies latency constraints (< 3.0s CPU).

---

### Phase 4: Cross-Validation Training & OOF Artifact Pipeline

- [x] **Task 4.1: DINOv2 Trainer & Loss Functions**
  - **Files:** `src/skin_lesion/training/trainer.py`, `tests/test_trainer.py`
  - **Status:** Complete (15 tests passing)
  - **Acceptance:** Implemented `compute_class_weights()` with inverse-frequency weighting, `log_class_distribution()` with minority threshold warnings, `create_oversampling_sampler()`, and `DINOv2Trainer` with AdamW optimizer, validation gating with `CheckpointSelector`, early stopping, and `run_imbalance_ablation()` comparing `plain_ce`, `weighted_ce`, and `weighted_ce_oversample`. Hardened in commit `cd75fa2` (F-03) with fail-fast validation for `train_df['dx']`, `WeightedRandomSampler` enforcement for `weighted_ce_oversample`, and zero distribution shift on validation/test sets.

- [x] **Task 4.2: Full 5-Fold Cross-Validation & Checkpoint Export Pipeline**
  - **Files:** `scripts/train.py`, `tests/test_train_pipeline.py`
  - **Status:** Complete (2 tests passing)
  - **Acceptance:** Implemented complete 5-fold cross-validation pipeline in `scripts/train.py`. Handles lesion-grouped inner/outer splits with zero leakage, class distribution logging, per-fold linear head training, post-hoc temperature scaling ($T>0$), threshold optimization, held-out outer fold test prediction, inner-validation-based deployment bundle selection, and artifact exports (`model_bundle.pth`, fold checkpoints, `cv_summary.json`). Includes CLI support and `--ablation` runner. Hardened in commit `a978955` with leakage-safe inner-validation high-risk policy tracking and exact coverage validation.

- [x] **Task 4.3: Out-of-Fold (OOF) Predictions Artifact Serialization**
  - **Files:** `src/skin_lesion/training/oof_recorder.py`, `scripts/train.py`, `tests/test_oof_recorder.py`
  - **Status:** Complete (10 tests passing)
  - **Acceptance:** Implemented `OOFRecorder` validating 100% schema compliance (`image_id`, `lesion_id`, `dx`, `fold_idx`, `logits_*`, `prob_*`, `predicted_class`, `model_version`, `temperature`, `high_risk_threshold`, validation metrics). Enforces zero duplicate image IDs, probability sum constraints, argmax class match, exact coverage verification against source dataset, and probability calibration consistency ($P = \text{softmax}(z / T)$). Serializes to both `oof_predictions.parquet` and `.csv` companion. Fully integrated into `scripts/train.py`.

- [x] **Task 4.4: Training Pipeline End-to-End Smoke Test**
  - **Files:** `tests/test_training_pipeline_smoke.py`
  - **Status:** Complete (2 tests passing)
  - **Dependencies:** Task 4.2, 4.3
  - **Details:**
    - Lightweight smoke test using synthetic/mini dataset (2 folds, 2 epochs) asserting that training, calibration, checkpoint selection, and OOF artifact generation complete without errors. Verified both end-to-end multi-fold execution and checkpoint `--resume` without retraining.

---

### Phase 5: Evaluation Metrics, OOF Analysis & Model Card

- [x] **Task 5.1: Comprehensive Metrics Calculator**
  - **Files:** `src/skin_lesion/evaluation/oof.py`, `tests/test_oof_evaluation.py`
  - **Status:** Complete (17 tests passing)
  - **Acceptance:** Implemented in `OOFEvaluator.compute_metrics()` supporting:
    - Per-class precision, recall, specificity, F1-score, and support counts.
    - High-risk recall composite: Mean recall for `mel`, `bcc`, `akiec`.
    - Macro-averaged and weighted F1.
    - $7\times 7$ confusion matrix (raw counts + row-normalized sensitivity view).
    - Specific clinical error rate: **`mel`-vs-`nv` confusion rate** (directional and aggregate rates for melanomas misclassified as nevi and vice-versa).
    - One-vs-Rest ROC-AUC and Precision-Recall AUC per class.
    - ECE before and after temperature scaling (15 equal-width bins).
    - Leakage-safe high-risk sensitivity at 90% specificity operating point (inner-validation fitted threshold evaluated out-of-fold).

- [x] **Task 5.2: OOF Evaluator with Lesion-Grouped Bootstrap Confidence Intervals**
  - **Files:** `src/skin_lesion/evaluation/oof.py`, `tests/test_oof_evaluation.py`
  - **Status:** Complete
  - **Acceptance:** Ingests validated `oof_predictions.parquet`. Computes 95% bootstrap confidence intervals (1,000 iterations) **resampled strictly by `lesion_id` groups** to prevent optimistic bias from multi-image lesions. Handles rare class sample omissions robustly.

- [x] **Task 5.3: Offline Evaluation CLI Script**
  - **Files:** `scripts/evaluate.py`, `tests/test_oof_evaluation.py`
  - **Status:** Complete
  - **Acceptance:** CLI entry point (`scripts/evaluate.py`) reading schema-validated OOF artifact, executing `OOFEvaluator`, computing lesion-clustered bootstrap CIs, and exporting comprehensive JSON report to `artifacts/reports/oof_evaluation.json`.

- [x] **Task 5.4: Automated Model Card Generator**
  - **Files:** `src/skin_lesion/evaluation/model_card.py`, `scripts/generate_model_card.py`, `tests/test_model_card.py`
  - **Status:** Complete (10 tests passing)
  - **Dependencies:** Task 5.2, 5.3
  - **Details:**
    - Programmatically generate `artifacts/model_cards/model_card.md` using `oof_evaluation.json` and config metadata.
    - Mandatory sections:
      1. Model Details & Versioning (architecture, config SHA-256, deployment fold)
      2. Intended Use & Triage Screening Positioning (**Not a diagnostic device**)
      3. Out-of-Scope Use (Clinical photographs, smartphone photos, non-dermoscopic images)
      4. Training Data Breakdown & Known Skin-Tone / Demographic Representation Gaps
      5. Pooled 5-Fold Evaluation Results (per-class recall with 95% bootstrap CIs, confusion matrix)
      6. Calibration Performance (temperature scalar $T$, ECE before/after)
      7. Known Biases & Label Noise Disclosures (HAM10000 consensus vs. pathology ground truth)
      8. Clear separation between **pooled CV performance** and **deployed single-fold checkpoint**.

---

### Phase 6: Persistence DAL, Audit Logging & Retention Policy

- [x] **Task 6.1: SQLite Connection Manager with Strict Foreign Keys**
  - **Files:** `src/skin_lesion/persistence/connection.py`, `tests/test_persistence_connection.py`
  - **Status:** Complete (8 tests passing)
  - **Dependencies:** Task 0.1
  - **Details:**
    - Manage SQLite connection pool with WAL mode (`PRAGMA journal_mode = WAL;`).
    - **Critical Security/Integrity:** Execute `PRAGMA foreign_keys = ON;` on **every connection creation**.
    - Auto-initialize tables, constraints, and indexes using `docs/schema.sql`.
    - Provide atomic `transaction()` context manager.

- [x] **Task 6.2: Private EXIF-Sanitized Image Store**
  - **Files:** `src/skin_lesion/persistence/image_store.py`, `tests/test_image_store.py`
  - **Status:** Complete (11 tests passing)
  - **Dependencies:** Task 0.2
  - **Details:**
    - Store images as EXIF-stripped RGB PNGs in `data/sanitized_images/`.
    - Generate non-predictable UUID storage keys (`f"{uuid.uuid4().hex}.png"`).
    - Provide atomic file writing and safe deletion.

- [x] **Task 6.3: Prediction Repository for All Entities**
  - **Files:** `src/skin_lesion/persistence/repository.py`, `tests/test_repository.py`
  - **Status:** Complete (11 tests passing)
  - **Dependencies:** Task 6.1
  - **Details:**
    - `register_model_version(version_record)`: Insert/ignore model version in `model_versions`.
    - `insert_prediction(record)`: Atomic transaction inserting into `predictions` AND batch-inserting probabilities into `prediction_probabilities`.
    - `record_audit_event(prediction_id, event_type, details_json)`: Insert into `audit_events`.
    - `list_predictions(filters, limit, offset)`: Paginated querying with filtering on date, class, confidence, inconclusive status.
    - `delete_prediction(prediction_id)`: Cascade delete from `predictions`, `prediction_probabilities`, and `audit_events`.
    - Unit tests: Foreign key violation handling, transaction rollback on failure, cascade deletion.

- [x] **Task 6.4: History Manager with Opt-In Consent & Automated Retention**
  - **Files:** `src/skin_lesion/persistence/history.py`, `tests/test_history_manager.py`
  - **Status:** Complete (15 tests passing). Startup hook `run_startup_retention_cleanup()` provided; wiring into the app/CLI lands with Task 7.1.
  - **Dependencies:** Task 6.2, 6.3
  - **Details:**
    - `save_prediction(result, image, consent_given)`: **No-op if `consent_given == False`**. If true, write image to `ImageStore`, insert prediction and probabilities via `PredictionRepository`, and log `'saved'` audit event.
    - `cleanup_expired_records(retention_days=90)`: Query records where `datetime('now') >= retention_expires_at`, delete associated image files, delete DB records, log reconciliation count.
    - Lifecycle hook: Wire retention cleanup to run automatically on app launch and CLI invocation.
    - Fail-soft handling: If persistence fails during inference, return error status without crashing the prediction view.
    - Unit tests: Assert zero filesystem/DB writes without consent; verify expired record purge; test orphan file reconciliation.

---

### Phase 7: Streamlit UI Dashboard & Usability Milestone

- [ ] **Task 7.1: Main Streamlit Application Shell & Navigation**
  - **Files:** `src/skin_lesion/app/streamlit_app.py`, `scripts/run_app.py`
  - **Dependencies:** Task 3.6, 6.4
  - **Details:**
    - Configure layout (`st.set_page_config(layout="wide")`).
    - Persistent top warning banner on all tabs: *"Research Prototype — Not a Certified Diagnostic Device. Dermoscopic images only."*
    - Tab navigation: **Upload & Triage**, **Metrics & Audit**, **Model Card**, **Case History**.
    - Run automated 90-day retention cleanup on startup.

- [ ] **Task 7.2: Upload & Triage View**
  - **Files:** `src/skin_lesion/app/pages/upload.py`
  - **Dependencies:** Task 2.3, 3.7, 6.4
  - **Details:**
    - Drag-and-drop file uploader (JPEG, PNG).
    - Run `QualityGate`: Surface clear warning on blur, small resolution, or invalid format.
    - Display uploaded image side-by-side with results.
    - Result card: Top predicted class with confidence gauge.
    - **Inconclusive Alert:** Banner indicating *"Inconclusive result — human clinician review required"* if below threshold.
    - **Independent High-Risk Warnings:** Prominent warning banners if `mel`, `bcc`, or `akiec` probability crosses threshold, regardless of class rank.
    - Ranked probability distribution chart (horizontal bar chart).
    - Opt-in checkbox: *"Consent to save case to audit history"* (default: unchecked) with "Save Case" action.

- [ ] **Task 7.3: Metrics, Model Card & History Views**
  - **Files:** `src/skin_lesion/app/pages/metrics.py`, `src/skin_lesion/app/pages/model_card.py`, `src/skin_lesion/app/pages/history.py`
  - **Dependencies:** Task 5.2, 5.4, 6.3
  - **Details:**
    - **Metrics Tab:** Interactive confusion matrix (toggle raw/normalized), per-class precision/recall/F1 table (high-risk first), ROC and PR curves, ECE calibration curve, false-negative melanoma gallery.
    - **Model Card Tab:** Render `model_card.md` with explicit disclaimer and training/evaluation metadata.
    - **History Tab:** Paginated audit log of saved cases with date/class filters, thumbnail preview, confidence details, and individual deletion action.

- [ ] **Task 7.4: End-to-End Usability Verification Milestone**
  - **Files:** `tests/test_e2e_workflow.py`, `docs/usability_evaluation.md`
  - **Dependencies:** Task 7.1, 7.2, 7.3
  - **Details:**
    - Scripted end-to-end integration test simulating:
      1. Image upload $\to$ Quality Gate pass $\to$ Calibrated prediction $\to$ Independent risk flag check.
      2. Inconclusive threshold triggering on low-confidence synthetic input.
      3. Opt-in consent save $\to$ SQLite retrieval $\to$ Deletion.
    - Protocol documentation for 3 external clinical reviewer usability evaluation tasks per PRD §9.

---

## Recommended Execution Sequence (Critical Path)

```mermaid
flowchart TD
    subgraph P0_P2["Phase 0 & 2: Scaffolding & Preprocessing"]
        T04["Task 0.4: ConfigManager & Reproducibility"]
        T23["Task 2.3: QualityGate (Blur & EXIF)"]
        T24["Task 2.4: Preprocessing Flags"]
        T04 --> T23
        T04 --> T24
    end

    subgraph P3["Phase 3: Core Model & Calibration"]
        T31["Task 3.1: DINOv2Classifier"]
        T32["Task 3.2: TemperatureScaler"]
        T33["Task 3.3: ThresholdOptimizer (with Spec >= 0.80)"]
        T34["Task 3.4: CheckpointSelector"]
        T35["Task 3.5: DecisionPolicy"]
        T36["Task 3.6: ModelBundle"]
        T37["Task 3.7: PredictionService"]
        T31 --> T36
        T32 --> T36
        T33 --> T36
        T34 --> T36
        T23 --> T37
        T35 --> T37
        T36 --> T37
    end

    subgraph P4["Phase 4: Training & OOF Generation"]
        T41["Task 4.1: DINOv2Trainer"]
        T42["Task 4.2: 5-Fold Training Pipeline"]
        T43["Task 4.3: OOF Artifact Serialization"]
        T44["Task 4.4: Training Smoke Test"]
        T41 --> T42
        T34 --> T42
        T32 --> T42
        T33 --> T42
        T42 --> T43
        T43 --> T44
    end

    subgraph P5["Phase 5: Evaluation & Model Card"]
        T51["Task 5.1: MetricsCalculator (mel-vs-nv)"]
        T52["Task 5.2: OOFEvaluator (Bootstrap CIs)"]
        T53["Task 5.3: Offline Eval CLI"]
        T54["Task 5.4: ModelCardGenerator"]
        T43 --> T51
        T51 --> T52
        T52 --> T53
        T52 --> T54
    end

    subgraph P6["Phase 6: Persistence & Privacy DAL"]
        T61["Task 6.1: SQLiteConnectionManager (FK=ON)"]
        T62["Task 6.2: ImageStore"]
        T63["Task 6.3: PredictionRepository"]
        T64["Task 6.4: HistoryManager (Opt-In & Retention)"]
        T61 --> T63
        T62 --> T64
        T63 --> T64
    end

    subgraph P7["Phase 7: Streamlit Dashboard"]
        T71["Task 7.1: Streamlit Shell & Retention Hook"]
        T72["Task 7.2: Upload & Triage View"]
        T73["Task 7.3: Metrics, Card & History Views"]
        T74["Task 7.4: Usability & E2E Milestone"]
        T37 --> T72
        T64 --> T72
        T54 --> T73
        T63 --> T73
        T71 --> T72
        T71 --> T73
        T72 --> T74
        T73 --> T74
    end

    P0_P2 --> P3
    P3 --> P4
    P4 --> P5
    P0_P2 --> P6
    P3 --> P7
    P5 --> P7
    P6 --> P7
```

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

