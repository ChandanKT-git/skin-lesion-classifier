# Skin Lesion Classifier — DINOv2 Implementation Plan (Revised)

**Document Version:** 1.3.0 (Reconciled with PRD, SDD, Phase 7 Dashboard & ViT+CNN Ensemble)  
**Audit Date:** 2026-11-24  
**Git Revision:** `49e0c35` (`main`)  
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

---

## 2. Phase-by-Phase Implementation Plan

### Phase 0: Environment, Scaffolding & Configuration (Complete)

#### Step 0.1 — Repository Structure & Packaging
- Setup packaging and environment files:
  - `pyproject.toml` (setuptools build, `src/` layout, pytest config)
  - `requirements.txt` (torch, torchvision, timm, numpy, pandas, scikit-learn, scipy, albumentations, opencv-python-headless, Pillow, PyYAML, streamlit, plotly, matplotlib, seaborn, pytest)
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

## 3. Progress Audit Summary

**Audit Date:** 2026-11-24 | **Revision:** `49e0c35` (`main`)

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
| **8.3** | ViT+CNN Ensemble Pipeline | ✅ Complete | 73.30% Top-1 Acc (+7.78%), 72.38% Bal Acc, 88.88% Top-2 Acc, 0.6145 Macro-F1 |
| **8.4** | Visual Telemetry Dashboards | ✅ Complete | ROC/PR curves, confusion matrices, weight sweeps, training curves |

---

## 4. Summary

- **Total Steps:** 38
- **Completed:** 38 (100.0%)
- **Pending / In Progress:** 0 (0.0%)
