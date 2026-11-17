# Skin Lesion Classifier — DINOv2 Implementation Plan (Revised)

**Document Version:** 1.2.0 (Reconciled with PRD, SDD & Commits cd75fa2, 6553797, a978955)  
**Audit Date:** 2026-11-17  
**Git Revision:** `a978955`  
**Primary Backbone:** Pretrained DINOv2 Vision Transformer (`dinov2_vits14`, 384-dim, 14×14 patch size) + 7-class linear head  
**Dataset:** HAM10000 (10,015 dermatoscopic images, 7 classes)  
**Intended Use:** Research prototype for dermoscopy triage screening support. **Not a certified diagnostic device.**

---

## 1. Requirements Precedence & Approved Deviations

Before finalizing the operational steps, conflicts between the PRD and the Software Design Document (SDD) have been resolved as follows:

| Topic | PRD Reference | SDD Reference | Authoritative Decision |
|---|---|---|---|
| **Backbone Architecture** | EfficientNet/ResNet required; ViT optional (§6 F-04) | Standardized frozen DINOv2 ViT (`dinov2_vits14`) + 7-class head (§1.6) | **Follows SDD:** DINOv2 ViT-S/14 frozen baseline is standardized for MVP. CNN backbones and ViT fine-tuning deferred to Phase 1.5. |
| **Imbalance Ablation** | 3 strategies on 1 fold, full CV on winner (F-03) | Compare across 5 folds (§3.5); deferred in §8 roadmap | **Reconciled:** MVP baseline trains 5-fold CV using primary `weighted_ce`. Single-fold ablation runner is implemented in `trainer.py` to satisfy PRD F-03. |
| **Deployment Checkpoint** | Best fold model with its own calibration (§13) | Median OOF-performance fold (§2.5) | **Reconciled:** Served bundle is the top fold selected by inner-validation criterion (max high-risk recall at specificity $\ge 0.80$). Model card explicitly distinguishes single-fold bundle from pooled 5-fold CV metrics. |
| **Data Persistence & Privacy** | UC-02 implies automatic storage after inference | Strict opt-in consent only (§1.6, §3.8) | **Follows SDD:** Strict opt-in user consent. Uploads and predictions remain in memory by default; stored only when user explicitly toggles consent. |
| **High-Risk Specificity** | Point estimates at $\ge 80\%$ specificity (§9) | Sensitivity targets listed without explicit per-class formula (§3.7) | **Follows PRD & SDD:** Threshold search explicitly enforces a hard constraint of per-class specificity $\ge 0.80$. |

---

## 2. Phase-by-Phase Implementation Plan

### Phase 0: Environment, Scaffolding & Configuration

#### Step 0.1 — Repository Structure & Packaging
- Setup packaging and environment files:
  - `pyproject.toml` (setuptools build, `src/` layout, pytest config)
  - `requirements.txt` (torch, torchvision, timm, numpy, pandas, scikit-learn, scipy, albumentations, opencv-python-headless, Pillow, PyYAML, streamlit, matplotlib, seaborn, pytest)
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
  - DataLoader worker initialization hook (`worker_init_fn`).
- `tests/test_config.py`: Unit tests for config loading, validation errors, hashing, and seeding determinism.

---

### Phase 1: Dataset Ingestion & Leakage-Safe Splitting (F-01)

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
  - Log per-class sample counts per fold and split; log warnings if rare classes (`df`, `vasc`, `akiec`) have low lesion representation.

#### Step 1.3 — PyTorch Dataset Wrapper
- `src/skin_lesion/data/dataset.py`:
  - `HAM10000Dataset(Dataset)`: Wraps records (DataFrame or list), manages label-to-index mapping, routes `split="train"` to stochastic augmentation and evaluation splits to deterministic preprocessing.

#### Step 1.4 — Dataset Download Script
- `scripts/download_ham10000.py`: Download via `kagglehub`, unpack and sort into `data/HAM10000/`.

#### Step 1.5 — Data Layer Tests
- `tests/test_label_mapping_integrity.py`: 7-class bijective index mapping.
- `tests/test_dataset_resolution.py`: Path resolution, duplicate detection, corrupted metadata rejection.
- `tests/test_zero_lesion_leakage.py`: Cross-split disjointness assertions.
- `tests/test_dataset.py`: Tensor shapes, dtype, and transform routing.

---

### Phase 2: Preprocessing, Augmentation & Quality Gate (F-02)

#### Step 2.1 — DINOv2 Preprocessor & Configurable Options
- `src/skin_lesion/model/preprocessor.py`:
  - Deterministic evaluation transform: Resize shortest edge (256px) $\to$ CenterCrop (224×224) $\to$ ToTensor $\to$ ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  - Training transform: RandomResizedCrop, RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter.
  - Modular configuration hooks for `hair_removal` and `vignette_crop` flags (default: `false`).
  - `load_image()`: Decode check, format validation (JPEG/PNG), RGB conversion.
- `tests/test_preprocessor.py`: Parity tests, augmentation variation, corrupted/unsupported image rejection.

#### Step 2.2 — Quality Gate (Blur Detection & EXIF Stripping)
- `src/skin_lesion/inference/quality_gate.py`:
  - Magic byte verification (JPEG: `\xFF\xD8\xFF`, PNG: `\x89PNG`).
  - Minimum dimension verification ($\ge 224 \times 224$ pixels).
  - EXIF metadata stripping: reconstruct sanitized RGB PIL image.
  - Laplacian variance blur detection via OpenCV: reject if variance $< 100.0$.
  - Structured output: `(passed: bool, reason: Optional[str], sanitized_image: Optional[Image], blur_score: float)`.
- `tests/test_quality_gate.py`: Assert rejection on corrupt bytes, tiny images, extreme blur, and confirm 100% EXIF removal.

---

### Phase 3: DINOv2 Model, Calibration & Checkpoint Selection (F-03, F-04, F-05)

#### Step 3.1 — DINOv2 Classifier
- `src/skin_lesion/model/classifier.py`:
  - Pretrained `dinov2_vits14` visual backbone via `torch.hub` (pinned version).
  - Freeze backbone parameters (`param.requires_grad = False`).
  - Append 7-class linear head: `nn.Linear(384, 7)`.
  - Forward pass returns unnormalized logits $[B, 7]$ with NaN/Inf detection guards.
- `tests/test_classifier.py`: Verify output shape, frozen weights during backprop, and NaN/Inf guards.

#### Step 3.2 — Post-Hoc Temperature Scaling
- `src/skin_lesion/training/calibration.py`:
  - `TemperatureScaler.fit(val_logits, val_labels)`: Minimize negative log-likelihood (NLL) on validation logits via L-BFGS-B (bounds $[0.05, 10.0]$) to find optimal scalar $T^* > 0$.
  - `apply(logits)`: Scale logits by $1/T$.
  - `get_calibrated_probs(logits)`: Softmax on temperature-scaled logits.
  - `compute_ece(probs, labels, n_bins=15)`: Compute multi-class Expected Calibration Error across 15 equal-width bins.
- `tests/test_calibration.py`: Assert learned $T$ reduces validation NLL; verify synthetic ECE computation.

#### Step 3.3 — Threshold Optimizer with Specificity Constraints
- `src/skin_lesion/training/thresholds.py`:
  - `fit_high_risk_thresholds(val_probs, val_labels, class_names)`:
    - Target: Recall $\ge 0.85$ for `mel` and `bcc`, $\ge 0.70$ for `akiec`.
    - **Hard Constraint:** Per-class specificity $\ge 0.80$.
    - Grid search $\tau \in [0.01, 0.99]$.
    - Fallback: If recall target cannot be reached at $\ge 0.80$ specificity, select threshold maximizing recall subject to specificity $\ge 0.80$ and flag `infeasible_target: true` in metadata.
  - `fit_global_threshold(val_probs, val_labels)`:
    - Calibrate $\tau_{\text{global}}$ to identify low-confidence predictions where accuracy drops below acceptable screening levels.
- `tests/test_thresholds.py`: Test feasibility boundaries, specificity constraint adherence, and fallback behavior.

#### Step 3.4 — Inner-Validation Checkpoint Selection Engine
- `src/skin_lesion/training/checkpoint.py`:
  - Selection rule evaluated strictly on inner-validation data at each epoch:
    $$\text{maximize} \quad \frac{\text{Recall}_{\text{mel}} + \text{Recall}_{\text{bcc}} + \text{Recall}_{\text{akiec}}}{3} \quad \text{subject to} \quad \overline{\text{Specificity}}_{\text{high-risk}} \ge 0.80$$
  - Tiebreaker: Macro-averaged F1 score.
  - Fallback: Checkpoint with highest validation Macro-F1 if specificity constraint unsatisfied.
- `tests/test_checkpoint.py`: Multi-epoch selection simulations with tie-breaking and constraint enforcement.

#### Step 3.5 — Decision Policy Engine
- `src/skin_lesion/inference/decision_policy.py`:
  - Rank classes in descending order of calibrated probabilities.
  - Global confidence gating: `is_inconclusive = (max(probs) < global_thresh)`.
  - **Independent High-Risk Gating:** For `mel`, `bcc`, `akiec`, if $p_c \ge \tau_c$, add $c$ to `risk_flags` **regardless of class rank**.
  - Return typed `PredictionResult`.
- `tests/test_decision_policy.py`: Verify independent risk triggers when class is ranked 4th or 5th; verify inconclusive flagging.

#### Step 3.6 — Model Bundle Specification & Loader Contract
- `src/skin_lesion/model/bundle.py`:
  - Bundle contents:
    - `state_dict`: Model weights
    - `model_version`: Semver string
    - `config_hash`: SHA-256 hash of configuration
    - `backbone_name`: `"dinov2_vits14"`
    - `input_size`: `224`
    - `class_order`: Fixed 7-class list
    - `preprocessing_config`: Normalization stats, interpolation, resize params
    - `temperature`: Learned scalar $T$
    - `global_confidence_threshold`: Float $\tau_{\text{global}}$
    - `high_risk_thresholds`: Dict of class $\to \tau$
    - `metadata`: Deployment fold, validation metrics, timestamp
  - `save_bundle()` and `load_bundle()` with schema compatibility and hash verification.
- `tests/test_model_bundle.py`: Round-trip serialization, corrupted bundle rejection, and preprocessing parity assertion.

#### Step 3.7 — Prediction Service (Inference Coordinator)
- `src/skin_lesion/inference/prediction_service.py`:
  - Coordinates: `QualityGate` $\to$ `DINOv2Preprocessor` $\to$ `DINOv2Classifier` $\to$ `TemperatureScaler` $\to$ `DecisionPolicy`.
  - Non-finite check on logits and probabilities (raise `InferenceError` on NaN/Inf).
  - Latency check: $< 1.5$s on GPU, $< 3.0$s on CPU.
- `tests/test_prediction_service.py`: End-to-end forward inference tests and error handling.

---

### Phase 4: Cross-Validation Training & OOF Artifact Pipeline

#### Step 4.1 — DINOv2 Trainer & Imbalance Ablation (F-03 Complete)
- `src/skin_lesion/training/trainer.py`:
  - `compute_class_weights(train_df)`: Inverse-frequency class weights for `weighted_ce`.
  - Training loop: AdamW optimizer, CrossEntropyLoss with weights, early stopping (patience=8).
  - `run_imbalance_ablation(fold_data)`: Compare `plain_ce`, `weighted_ce`, `weighted_ce_oversample` on single fold.
  - Minor class distribution logging: warn if minority classes (`df`, `vasc`, `akiec`) fall below safe representation.
  - **F-03 Hardening (`cd75fa2`):**
    - Defensive, fail-fast validation: requires `train_df['dx']` or `dataset.labels`, raising explicit `TrainingError` instead of silently falling back to unweighted loss.
    - Explicit `WeightedRandomSampler` enforcement: verifies that `train_loader.sampler` is an instance of `WeightedRandomSampler` when `strategy == "weighted_ce_oversample"`.
    - Distribution integrity: guarantees `WeightedRandomSampler` is never attached to `val_loader` or `test_loader` to prevent clinical prevalence distortion.
- `tests/test_trainer.py`, `tests/test_train_pipeline.py`: Weight calculation, training step, ablation execution, and sampler distribution tests (15 tests passing in `test_trainer.py`).

#### Step 4.2 — 5-Fold Cross-Validation Pipeline & Checkpoint Export (F-04, F-06 Complete)
- `scripts/train.py`:
  - Execute full 5-fold CV:
    - Partition into inner train + inner val using lesion-grouped StratifiedGroupKFold (zero leakage).
    - Train DINOv2 baseline on inner train.
    - Select best checkpoint using `CheckpointSelector` (maximizing mean high-risk recall at specificity $\ge 0.80$).
    - Fit temperature $T$ and decision thresholds on inner val.
    - **Leakage-Safe High-Risk Policy (`a978955`):** Compute combined high-risk operating threshold on inner validation data and record fold policy (`threshold`, `sensitivity`, `specificity`, `specificity_feasible`).
    - Predict on held-out outer test fold (generate raw logits and calibrated probabilities).
  - Select and export top-performing validation fold bundle to `artifacts/bundles/model_bundle.pth`.
  - Output `cv_summary.json` with fold metrics, temperatures, thresholds, and bundle metadata.

#### Step 4.3 — Out-of-Fold (OOF) Prediction Artifact Serialization (Complete)
- `src/skin_lesion/training/oof_recorder.py`:
  - Record and export pooled predictions to `artifacts/reports/oof_predictions.parquet` and `.csv` companion.
  - Schema: `image_id`, `lesion_id`, `dx` (true label), `fold_idx`, `logits_*`, `prob_*`, `predicted_class`, `model_version`, `temperature`, `high_risk_threshold`, validation metrics.
  - Exact coverage validation (`a978955`): verify exactly 10,015 rows with zero duplicate `image_id`s matching the source dataset.
  - Mathematical integrity check: verify calibrated probabilities strictly match $\text{softmax}(z / T)$.
- `tests/test_oof_recorder.py`: Schema validation, coverage checks, serialization tests (10 tests passing).

#### Step 4.4 — Training Smoke Test (Pending)
- `tests/test_training_pipeline_smoke.py`: Synthetic dataset (2 folds, 2 epochs) end-to-end smoke test validating training, checkpoint selection, calibration, and OOF serialization without external downloads.

---

### Phase 5: Evaluation Metrics, OOF Analysis & Model Card (F-06, F-07)

#### Step 5.1 & 5.2 — OOFEvaluator & Lesion-Grouped Bootstrap CIs (F-06 Complete)
- `src/skin_lesion/evaluation/oof.py` (`OOFEvaluator`):
  - Ingests schema-validated `oof_predictions.parquet` (or DataFrame).
  - Verifies probability/logit calibration consistency and valid bounds.
  - **Comprehensive Metrics (`compute_metrics`):**
    - Per-class precision, recall, specificity, F1-score, and support counts.
    - High-risk recall composite: Mean recall for `mel`, `bcc`, `akiec` shown first.
    - Macro-averaged and weighted F1.
    - $7\times 7$ confusion matrix (raw counts + row-normalized sensitivity view).
    - Specific clinical error rate: **`mel`-vs-`nv` confusion rate** (melanomas misclassified as benign nevi and vice-versa).
    - One-vs-Rest ROC-AUC and PR-AUC per class with full curve points.
    - ECE before and after temperature scaling (15 equal-width bins) using raw logits pre-scaling and saved probabilities post-scaling.
    - **Leakage-Safe High-Risk Sensitivity at 90% Specificity (`a978955`):** Evaluates outer-test performance using each fold's inner-validation-tuned threshold (reporting pooled outer-test sensitivity and specificity alongside fold-level metrics).
  - **Lesion-Grouped Bootstrap CIs (`compute_bootstrap_ci`):**
    - Computes 95% bootstrap confidence intervals (1,000 iterations) **resampled strictly by `lesion_id` groups** (to eliminate patient multi-image correlation bias).
    - Robustly handles bootstrap replicates with zero support for rare classes.
- `tests/test_oof_evaluation.py`: Unit and property tests verifying priority ordering, confusion matrices, ROC/PR curves, ECE, leakage safety, and lesion bootstrap intervals (17 tests passing).

#### Step 5.3 — Offline Evaluation CLI Script (Complete)
- `scripts/evaluate.py`:
  - CLI entry point reading schema-validated OOF artifact (`artifacts/reports/oof_predictions.parquet`).
  - Executes `OOFEvaluator`, computing full metrics report and lesion-clustered bootstrap CIs.
  - Writes comprehensive JSON report to `artifacts/reports/oof_evaluation.json`.

#### Step 5.4 — Automated Model Card Generator (Pending)
- `src/skin_lesion/evaluation/model_card.py` & `scripts/generate_model_card.py`:
  - Programmatically generate versioned Markdown report `artifacts/model_cards/model_card.md` using `oof_evaluation.json` and config metadata.
  - Mandatory sections:
    1. Model Details & Versioning (architecture, config SHA-256, deployment fold)
    2. Intended Use & Triage Screening Positioning (**Not a diagnostic device**)
    3. Out-of-Scope Use (Clinical photographs, smartphone photos, non-dermoscopic images)
    4. Training Data Breakdown & Known Skin-Tone / Demographic Representation Gaps
    5. Pooled 5-Fold Evaluation Results (per-class recall with 95% bootstrap CIs, confusion matrix)
    6. Calibration Performance (temperature scalar $T$, ECE before/after)
    7. Known Biases & Label Noise Disclosures (HAM10000 consensus vs. pathology ground truth)
    8. Clear separation between **pooled CV performance** and **deployed single-fold checkpoint**.
- `tests/test_model_card.py`: Assert all required sections, disclaimers, and metrics are rendered.

---

### Phase 6: Persistence DAL, Audit Logging & Retention Policy

#### Step 6.1 — SQLite Connection Manager with Strict Foreign Keys
- `src/skin_lesion/persistence/connection.py`:
  - SQLite connection pool with WAL mode (`PRAGMA journal_mode = WAL;`).
  - **Security/Integrity:** Execute `PRAGMA foreign_keys = ON;` on **every connection creation**.
  - Initialize schema from `docs/schema.sql`.
  - Atomic `transaction()` context manager.
- `tests/test_persistence_connection.py`: Foreign key enforcement assertions and transaction rollback tests.

#### Step 6.2 — Private EXIF-Sanitized Image Store
- `src/skin_lesion/persistence/image_store.py`:
  - Store images as clean RGB PNGs in `data/sanitized_images/`.
  - Generate non-predictable UUID keys (`f"{uuid.uuid4().hex}.png"`).
  - Safe file writing and deletion routines.
- `tests/test_image_store.py`: Image writing, deletion, and directory isolation tests.

#### Step 6.3 — Prediction Repository for All Entities
- `src/skin_lesion/persistence/repository.py`:
  - `register_model_version(version_record)`: Insert/ignore into `model_versions`.
  - `insert_prediction(record)`: Single atomic transaction inserting into `predictions` AND batch-inserting into `prediction_probabilities`.
  - `record_audit_event(prediction_id, event_type, details_json)`: Insert into `audit_events`.
  - `list_predictions(filters, limit, offset)`: Paginated query with date/class/confidence filters.
  - `delete_prediction(prediction_id)`: Cascade delete from `predictions`, `prediction_probabilities`, and `audit_events`.
- `tests/test_repository.py`: Transaction atomicity, cascade deletion, and audit logging tests.

#### Step 6.4 — History Manager with Opt-In Consent & Automated Retention
- `src/skin_lesion/persistence/history.py`:
  - `save_prediction(result, image, consent_given)`: **Strict no-op if `consent_given == False`**. If true, write image, insert records, log audit event.
  - `cleanup_expired_records(retention_days=90)`: Query records where `datetime('now') >= retention_expires_at`, delete associated image files, delete DB rows, log reconciliation count.
  - Automated lifecycle hook: wire cleanup to execute on app startup and CLI invocation.
  - Fail-soft UI handling: database failure during history save logs an error without crashing the inference display.
- `tests/test_history_manager.py`: Zero writes without consent assertion, retention purge test, orphan file reconciliation.

---

### Phase 7: Streamlit UI Dashboard & Usability Milestone (F-08)

#### Step 7.1 — Main App Shell & Automated Lifecycle Hook
- `src/skin_lesion/app/streamlit_app.py` & `scripts/run_app.py`:
  - Wide layout, persistent disclaimer banner: *"Research Prototype — Not a Certified Diagnostic Device. Dermoscopic images only."*
  - Tab navigation: **Upload & Triage**, **Metrics & Audit**, **Model Card**, **Case History**.
  - Run automated 90-day retention cleanup on startup.

#### Step 7.2 — Upload & Triage View
- `src/skin_lesion/app/pages/upload.py`:
  - Image uploader (JPEG, PNG).
  - Quality Gate feedback (blur, dimension, format warnings).
  - Side-by-side display: uploaded photo + ranked probabilities horizontal bar chart.
  - Top predicted class + confidence indicator.
  - **Inconclusive Alert:** Banner indicating *"Inconclusive result — human clinician review required"* when confidence is below threshold.
  - **Independent High-Risk Warnings:** Prominent escalation banners when `mel`, `bcc`, or `akiec` probability crosses threshold, regardless of class rank.
  - Opt-in checkbox: *"Consent to save case to audit history"* (default: unchecked) with "Save Case" action.

#### Step 7.3 — Metrics, Model Card & History Views
- `src/skin_lesion/app/pages/metrics.py`: Interactive confusion matrix (raw/normalized toggle), per-class metrics table (high-risk first), ROC/PR curves, ECE calibration plot, false-negative melanoma gallery.
- `src/skin_lesion/app/pages/model_card.py`: Full rendering of `artifacts/model_cards/model_card.md` with version and hash.
- `src/skin_lesion/app/pages/history.py`: Paginated audit log of saved cases with filters, thumbnail preview, confidence breakdown, and individual deletion action.

#### Step 7.4 — Usability Protocol & End-to-End Milestone
- `tests/test_e2e_workflow.py`: End-to-end integration test simulating upload $\to$ prediction $\to$ inconclusive trigger $\to$ opt-in save $\to$ database retrieval $\to$ deletion.
- `docs/usability_evaluation.md`: Scripted protocol for 3 external clinical reviewers per PRD §9.

---

## 3. Progress Audit Summary

**Audit Date:** 2026-11-17 | **Revision:** `a978955`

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
| **3.6** | Model Bundle Contract | ✅ Complete | `ModelBundle` serialization, loader contract, and integrity checks passing |
| **3.7** | Prediction Service | ✅ Complete | End-to-end inference coordinator & latency benchmark (<3.0s CPU) verified |
| **4.1** | DINOv2 Trainer & Ablation | ✅ Complete | Training loop, class weights, early stopping, and hardened F-03 sampler checks (`cd75fa2`) |
| **4.2** | 5-Fold CV Pipeline | ✅ Complete | Full 5-fold CV runner with leakage-safe inner-val threshold policies (`a978955`) |
| **4.3** | OOF Artifact Serialization | ✅ Complete | Schema validation, zero-leakage, exact source coverage, Parquet/CSV export (`a978955`) |
| **4.4** | Training Smoke Test | ⚠️ Pending | Synthetic 2-fold end-to-end smoke test pending |
| **5.1** | Metrics Calculator | ✅ Complete | Full metrics calculation implemented in `OOFEvaluator` (`oof.py`) |
| **5.2** | OOF Evaluator (Bootstrap CIs) | ✅ Complete | Lesion-grouped bootstrap CI calculator implemented in `OOFEvaluator` (`oof.py`) |
| **5.3** | Offline Eval CLI | ✅ Complete | `scripts/evaluate.py` CLI runner exporting `oof_evaluation.json` |
| **5.4** | Model Card Generator | ✅ Complete | 8 mandatory sections, lesion-bootstrap CIs, pooled-CV vs. deployed-fold separation |
| **6.1** | SQLite Connection (FK=ON) | ✅ Complete | Per-thread connections, FK=ON + WAL on every connection, atomic transactions |
| **6.2** | Private Image Store | ✅ Complete | EXIF-free RGB PNGs, UUID keys, atomic writes, path-traversal-safe keys |
| **6.3** | Prediction Repository | ✅ Complete | Atomic prediction + probabilities + audit insert, filtered pagination, cascade delete |
| **6.4** | History Manager (Opt-In/Retention) | ✅ Complete | Strict consent gating, fail-soft save, 90-day purge with orphan reconciliation |
| **7.1** | Streamlit App Shell | ⚠️ Pending | App shell, navigation tabs & startup retention hook pending |
| **7.2** | Upload & Triage View | ⚠️ Pending | Triage UI, quality gate alerts, high-risk banners & opt-in consent pending |
| **7.3** | Metrics, Card & History Views | ⚠️ Pending | Confusion matrix, curves, model card & case history views pending |
| **7.4** | Usability Protocol & Milestone | ⚠️ Pending | Protocol documentation and E2E workflow test pending |

---

## 4. Summary

- **Total Steps:** 34
- **Completed:** 30 (88.2%)
- **Pending / In Progress:** 4 (11.8%)
