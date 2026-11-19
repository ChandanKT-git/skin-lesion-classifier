# Skin Lesion Classifier — Software Design Document

**Document type:** Software Design Document (SDD)  
**Coverage:** High-Level Design (HLD), Low-Level Design (LLD), UML/C4 diagrams, data design, model lifecycle, deployment, safety, and Technical Appendix  
**Status:** Implementation design draft (Reconciled with Kiro specifications & PRD)  
**Primary model:** Pretrained DINOv2 Vision Transformer (`dinov2_vits14`) + 7-class classification head  
**Dataset:** HAM10000 (10,015 dermatoscopic images)  
**Classes:** `akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`  

> **Intended use:** Research prototype for dermoscopy-based screening support and model-behaviour evaluation. It is **not a diagnostic device** and must not replace assessment by a qualified clinician.

---

## 1. Introduction

### 1.1 Purpose

This document defines the software and machine-learning design for a research prototype that classifies dermoscopic skin-lesion images into seven HAM10000 categories using a pretrained DINOv2 visual encoder and a task-specific classification head. It describes the architecture, component responsibilities, data handling, training and evaluation workflow, inference interfaces, operational controls, persistence layer, and clinical limitations.

### 1.2 Scope

The system includes offline dataset preparation, lesion-aware data splitting, model training and checkpoint selection, probability calibration, decision-policy evaluation, metrics reporting, model-card generation, and an interactive Streamlit interface for single-image inference. It is designed for experimentation and clinical review, not autonomous diagnosis.

**Included in the MVP (Core Baseline):**
- Standardized vision backbone: **Pretrained DINOv2 Vision Transformer** (`dinov2_vits14`, 14×14 patch size, linear 7-class head).
- HAM10000 metadata and image integrity validation.
- Five-fold lesion-grouped outer cross-validation (`StratifiedGroupKFold`) with disjoint inner validation data.
- Validation-only checkpoint selection (maximizing mean high-risk recall at $\ge 0.80$ specificity).
- Post-hoc temperature scaling fitted via Negative Log-Likelihood (NLL) minimization on validation logits.
- Out-of-fold (OOF) pooled evaluation, per-class metrics, lesion-resampled 95% bootstrap confidence intervals, and automated model-card generation.
- Quality Gate image validation: format validation, dimensions, decodability, EXIF stripping, and OpenCV Laplacian variance blur detection.
- Single-image upload, ranked calibrated probabilities, global confidence gating (`inconclusive`), and independent high-risk flags (`mel`, `bcc`, `akiec`).
- Local SQLite database persistence for prediction history and model metadata with strict opt-in user consent and 90-day automated retention cleanup.

**Excluded from the MVP (Planned for Phase 1.5 / Post-MVP):**
- **Test-Time Augmentation (TTA):** Excluded from the MVP. The MVP uses a single deterministic forward pass. TTA (with logit averaging and matching calibration) is scheduled for Phase 1.5.
- **Grad-CAM / Visual Explainability:** Excluded from the MVP. Attention rollout and ViT-adapted Grad-CAM are scheduled for Phase 1.5.
- **Clinical/Regulatory Diagnosis:** Treatment recommendations, automated lesion segmentation, external BCN20000 validation, and out-of-distribution (OOD) non-dermoscopic detection are strictly out of scope for the prototype.

### 1.3 Intended Users and Stakeholders

| Stakeholder | Responsibilities / Needs |
|---|---|
| **ML Engineer / Data Scientist** | Prepare data, train DINOv2 models, run imbalance ablations, ensure reproducibility, inspect metrics |
| **Domain Expert / Clinical Reviewer** | Review per-class recall, inspect confusion matrix, upload test dermoscopic images, evaluate risk flags |
| **Business Stakeholder** | Review model cards, evaluate safety disclosures, assess feasibility before clinical investment |
| **Maintainer** | Version model bundles, track configuration hashes, manage SQLite migrations, run retention cleanup |

### 1.4 Terminology

| Term | Meaning |
|---|---|
| **HAM10000** | Dataset of 10,015 dermatoscopic images across seven diagnostic lesion categories |
| **`lesion_id`** | Unique physical lesion identifier used to group multiple images of the same lesion |
| **DINOv2** | Self-supervised Vision Transformer foundation model by Meta producing visual feature representations |
| **Outer fold** | Held-out partition used strictly for unbiased cross-validation evaluation |
| **Inner validation** | Subset of training fold (~15%) used for checkpoint selection, temperature scaling, and threshold tuning |
| **OOF** | Out-of-fold predictions, where each sample is scored by a model that never trained on its outer fold |
| **Logits** | Raw, unnormalized class scores produced by the classification head prior to softmax |
| **Temperature scaling** | Post-hoc calibration dividing logits by scalar temperature $T$ before softmax |
| **ECE** | Expected Calibration Error (computed across 15 equal-width bins) reported as an evaluation metric |
| **Model bundle** | Self-contained package containing model weights, preprocessor parameters, $T$, thresholds, and hashes |

### 1.5 Dataset Classes

The class ordering is fixed in configuration and must remain consistent across training, evaluation, and runtime inference:

| Index | Label | Common Clinical Description | Risk Tier |
|:---:|---|---|:---:|
| 0 | `akiec` | Actinic keratoses and intraepithelial carcinoma / Bowen's disease | High-Risk (Pre-malignant) |
| 1 | `bcc` | Basal cell carcinoma | High-Risk (Malignant) |
| 2 | `bkl` | Benign keratosis-like lesions (solar lentigines, seborrheic keratoses) | Benign |
| 3 | `df` | Dermatofibroma | Benign (Minority) |
| 4 | `mel` | Melanoma | High-Risk (Malignant) |
| 5 | `nv` | Melanocytic nevi | Benign (Majority ~67%) |
| 6 | `vasc` | Vascular lesions (angiomas, pyogenic granulomas, hemorrhage) | Benign (Minority) |

### 1.6 Design Principles and Constraints

1. **Safety-first evaluation:** High-risk recall (`mel`, `bcc`, `akiec`) takes strict precedence over aggregate accuracy.
2. **Leakage prevention:** Images sharing a `lesion_id` must never cross train, validation, and test partitions.
3. **No test-driven tuning:** Outer-fold test data is strictly held out; it is never used for checkpoint selection, temperature calibration, or threshold optimization.
4. **Calibrated output:** Fit temperature $T$ on validation logits by minimizing NLL; report ECE as an audit metric rather than using it as an optimization objective.
5. **Standardized vision foundation:** Standardize on pretrained DINOv2 ViT (`dinov2_vits14`), freezing the backbone for the baseline and training a 7-class linear head.
6. **Decoupled software tests vs. clinical acceptance:** Software unit tests verify mathematical and pipeline correctness, not arbitrary clinical performance thresholds.
7. **Privacy and consent by default:** Strip EXIF metadata; do not save an upload or prediction to history unless the user gives explicit opt-in consent.
8. **Fail safely:** Low confidence yields an `inconclusive` state; technical defects trigger quality gate rejections; high-risk thresholds trigger independent flags regardless of rank.

### 1.7 Functional Requirements

| ID | Requirement |
|---|---|
| **FR-01** | Load image paths, metadata CSV, labels, and lesion identifiers; validate join integrity and check image existence. |
| **FR-02** | Create 5 stratified outer folds grouped by `lesion_id` and carve a lesion-grouped inner validation split (~15%). |
| **FR-03** | Train a DINOv2 encoder with a 7-class classification head; support cross-validated imbalance strategy ablation. |
| **FR-04** | Select checkpoints using a predeclared validation-only rule: maximize mean recall (`mel`, `bcc`, `akiec`) at specificity $\ge 0.80$. |
| **FR-05** | Fit temperature scalar $T$ and decision thresholds exclusively on inner-validation data. |
| **FR-06** | Produce pooled OOF evaluation metrics, confusion matrix, ROC/PR curves, and lesion-grouped 95% bootstrap CIs. |
| **FR-07** | Export a versioned inference model bundle, experiment tracking logs, and a standardized Markdown model card. |
| **FR-08** | Enforce Quality Gate validation: file signature (JPEG/PNG), dimensions ($\ge 224\times 224$), decodability, EXIF stripping, and blur detection via Laplacian variance. |
| **FR-09** | Return ranked class probabilities, confidence, independent high-risk flags, and an inconclusive flag when confidence is below threshold. |
| **FR-10** | Display persistent intended-use, non-diagnostic disclaimers and "Dermoscopic images only" warnings on all UI views. |
| **FR-11** | Save prediction records and sanitized images only upon explicit user consent. |
| **FR-12** | Browse and filter saved history by date, predicted class, and confidence; view past cases and audit metadata. |
| **FR-13** | Delete individual history records and associated sanitized images; enforce automated 90-day retention cleanup. |
| **FR-14** | Persist prediction probabilities, model version, timestamp, and quality-gate status in a normalized SQLite database. |

### 1.8 Non-Functional Requirements

- **Correctness:** Preprocessing transforms, DINOv2 normalization stats, class mappings, and calibration $T$ must be byte-for-byte identical between evaluation and runtime inference.
- **Reproducibility:** Training runs must be fully deterministic with fixed random seeds, configuration hashing, and environment logging.
- **Maintainability:** Training, inference, calibration, decision policy, persistence, and UI logic are decoupled into separate, testable modules.
- **Robustness:** Image corruption, out-of-bounds dimensions, or database unavailability return actionable, structured error states without crashing.
- **Privacy & Security:** History storage is opt-in; uploaded images are sanitized (EXIF stripped) and saved outside web root; no image bytes are sent over the network.
- **Auditability:** Every prediction is stamped with a model version, configuration hash, and timestamp.

---

## 2. High-Level Design (HLD)

### 2.1 System Context and Data Flow

```mermaid
flowchart LR
    U[ML Engineer / Clinical Reviewer] --> UI[Streamlit Dashboard]
    UI --> API[Prediction Service]
    API --> QG[Quality Gate\nFormat + Dimensions + Blur + EXIF Strip]
    QG --> P[Preprocessor\nResize + DINOv2 Normalization]
    P --> M[DINOv2 Backbone\nLinear 7-Class Head]
    M --> C[Temperature Scaling\nSoftmax with learned T]
    C --> D[Decision Policy\nConfidence Gating + High-Risk Flags]
    D --> UI
    
    T[HAM10000 Dataset] --> V[Dataset Integrity Checks\nLesion Grouping]
    V --> S[5-Fold Grouped CV\n+ Inner Validation Split]
    S --> TR[Train DINOv2 Classifier\nImbalance Ablation]
    TR --> CK[Checkpoint Selection\nMax High-Risk Recall]
    CK --> CAL[Fit Temperature T & Thresholds\nInner Validation Only]
    CAL --> ART[Versioned Model Bundle]
    ART --> API
    
    S --> E[OOF Evaluation Engine\nPer-Class Metrics + Bootstrap CIs]
    E --> MC[Model Card Generator]
    MC --> UI
```

### 2.2 Use-Case Diagram

```mermaid
flowchart LR
    Engineer[ML Engineer] --> UC1([Validate HAM10000 Dataset])
    Engineer --> UC2([Train DINOv2 Baseline & Run Ablation])
    Engineer --> UC3([Generate Metrics & Model Card])
    
    Reviewer[Clinical Reviewer] --> UC4([Upload Dermoscopic Image])
    Reviewer --> UC5([Inspect Calibrated Probabilities & Risk Flags])
    Reviewer --> UC6([Audit Model Behavior & Confusion Matrix])
    Reviewer --> UC7([Opt-in Save Case to History])
    Reviewer --> UC8([Filter / Review Past Saved Cases])
```

### 2.3 Main Components Diagram

```mermaid
flowchart TB
    subgraph Presentation[Presentation Layer]
      Dashboard[Streamlit UI Dashboard]
      UploadPage[Inference & Upload Page]
      MetricsPage[Metrics & Confusion Matrix]
      CardPage[Model Card Viewer]
      HistoryPage[Prediction History]
    end

    subgraph Runtime[Runtime Inference Layer]
      PredictionService[PredictionService]
      QualityGate[QualityGate / ImageValidator]
      Preprocessor[DINOv2 Preprocessor]
      Backbone[DINOv2 Vision Transformer]
      Head[7-Class Linear Classification Head]
      Calibrator[TemperatureScaler]
      Policy[DecisionPolicy]
    end

    subgraph ML[Training & Evaluation Layer]
      Loader[HAM10000Loader]
      Splitter[GroupedSplitGenerator]
      Trainer[DINOv2Trainer]
      Selector[CheckpointSelector]
      Evaluator[OOFEvaluator & MetricsCalculator]
      ModelCard[ModelCardGenerator]
    end

    subgraph ConfigAndOps[Config & Experiment Tracking]
      ConfigManager[ConfigManager]
      CheckpointManager[CheckpointManager]
      ExperimentLogger[ExperimentLogger]
    end

    subgraph Persistence[Data Access & Storage Layer]
      HistoryManager[HistoryManager]
      Repo[PredictionRepository]
      ConnMgr[SQLiteConnectionManager]
      ImageStore[Private Sanitized Image Store]
      DB[(SQLite Database)]
    end

    subgraph Artifacts[Versioned Artifacts]
      Bundle[Model Bundle .pth/.json]
      Reports[Evaluation Reports & Model Card]
    end

    Dashboard --> UploadPage & MetricsPage & CardPage & HistoryPage
    UploadPage --> PredictionService
    PredictionService --> QualityGate --> Preprocessor --> Backbone --> Head --> Calibrator --> Policy
    Policy --> PredictionService
    PredictionService --> Bundle

    Loader --> Splitter --> Trainer --> Selector --> Evaluator --> Reports
    Evaluator --> ModelCard
    Trainer --> Bundle
    ConfigManager --> Trainer & PredictionService
    CheckpointManager --> Trainer & PredictionService
    ExperimentLogger --> Trainer

    UploadPage --> HistoryManager
    HistoryPage --> HistoryManager
    HistoryManager --> Repo --> ConnMgr --> DB
    HistoryManager --> ImageStore
    MetricsPage --> Reports
    CardPage --> Reports
```

### 2.4 Component Responsibilities

| Component | Responsibility | Inputs | Outputs |
|---|---|---|---|
| **Streamlit Dashboard** | Orchestrates user interactions across Upload, Metrics, Model Card, and History tabs | User actions, image files | Rendered views and charts |
| **Prediction Service** | Coordinates quality check, preprocessing, DINOv2 inference, calibration, and decision policy | Image bytes, model bundle | Typed `PredictionResult` |
| **Quality Gate** | Validates format (JPEG/PNG), dimensions ($\ge 224$), decodability, strips EXIF, and checks blur score | Raw upload bytes | Validated PIL RGB image or error |
| **DINOv2 Preprocessor** | Applies bicubic interpolation resize ($224\times 224$ or $518\times 518$) and DINOv2 ImageNet normalization | PIL RGB image | Normalized PyTorch Tensor $[3, H, W]$ |
| **DINOv2 Backbone & Head** | Extracts self-supervised ViT patch/CLS tokens and projects to 7 unnormalized class logits | Normalized image tensor | Unnormalized logits $[7]$ |
| **Temperature Scaler** | Divides logits by scalar $T$ and applies softmax to produce calibrated probabilities | Logits $[7]$, scalar $T$ | Calibrated probabilities $[7]$ |
| **Decision Policy** | Evaluates global confidence threshold (`inconclusive`) and independent high-risk flags | Probabilities $[7]$, thresholds | Formatted prediction output |
| **Dataset Loader** | Parses metadata CSV, verifies existence of all 10,015 images, checks 7 classes | File paths, metadata CSV | Validated dataset DataFrame |
| **Grouped Split Generator** | Generates 5 outer folds and inner validation splits grouped strictly by `lesion_id` | Validated records | Leakage-free fold splits |
| **DINOv2 Trainer** | Trains linear head (and runs imbalance strategy ablations) on training folds | Augmented data, config | Model checkpoints, training logs |
| **Checkpoint Selector** | Selects checkpoint maximizing mean recall for `mel`, `bcc`, `akiec` at $\ge 0.80$ specificity | Validation outputs | Optimal fold checkpoint |
| **Evaluation Engine** | Computes pooled OOF metrics, confusion matrix, ROC/PR curves, and 95% bootstrap CIs | OOF predictions, labels | Complete `MetricsReport` |
| **Model Card Generator** | Generates standardized Markdown model card documenting performance, biases, and caveats | Metrics report, metadata | Versioned `model_card.md` |
| **Config / Checkpoint Mgr** | Validates YAML configuration, computes SHA256 config hash, manages checkpoint metadata | Configuration files | Verified configuration & checkpoints |
| **History Manager** | Enforces opt-in consent, stores sanitized PNGs, queries past cases, runs 90-day retention cleanup | `PredictionResult`, consent | Saved audit record |
| **Prediction Repository** | Executes parameterized SQLite statements for model versions, predictions, and audit events | Typed database entities | Persisted/retrieved records |
| **Private Image Store** | Stores EXIF-sanitized PNG images with opaque UUID filenames outside public web root | Sanitized RGB image | Opaque relative storage key |

### 2.5 Deployment Topology

The MVP prototype is packaged as a single local application process.
- **Offline ML Pipeline:** A Python batch script execution environment that reads HAM10000, performs grouped cross-validation, trains DINOv2 checkpoints, fits calibration parameters, computes OOF metrics, and exports a self-contained `model_bundle.pth` (or `.tar.gz`) along with `model_card.md`.
- **Online Inference Application:** A Streamlit server loading the read-only versioned model bundle into memory, connected to a local SQLite database file (`skin_classifier.db`) and a private directory (`data/sanitized_images/`).
- **Deployment Strategy (Option A):** For MVP deployment, the fold checkpoint demonstrating median out-of-fold performance is loaded. The model card explicitly discloses that reported metrics reflect the cross-validation procedure across all folds.

### 2.6 Domain Exception Hierarchy

```python
class SkinClassifierError(Exception):
    """Base exception for all Skin Lesion Classifier errors."""

class DataLoadError(SkinClassifierError):
    """Raised when HAM10000 dataset loading, parsing, or path resolution fails."""

class SplitIntegrityError(SkinClassifierError):
    """Raised when lesion_id leakage is detected between train, val, or test splits."""

class TrainingError(SkinClassifierError):
    """Raised when model training, convergence, or checkpoint saving fails."""

class InferenceError(SkinClassifierError):
    """Raised when forward inference, tensor processing, or scoring fails."""

class QualityGateError(InferenceError):
    """Raised when an uploaded image fails quality, blur, dimension, or format validation."""

class PersistenceError(SkinClassifierError):
    """Raised when SQLite operations or image file-system storage fails."""

class ConfigError(SkinClassifierError):
    """Raised when configuration validation or hash verification fails."""
```

### 2.7 High-Level Error Handling Strategy

| Failure Scenario | Component Detecting | Handling & User Feedback |
|---|---|---|
| Unsupported format / invalid magic bytes | Quality Gate | Reject immediately; prompt user for valid JPEG or PNG image |
| Image resolution $< 224\times 224$ pixels | Quality Gate | Reject upload; explain minimum required resolution |
| Excessive blur (Laplacian variance $< 100.0$) | Quality Gate | Reject upload with quality warning; prompt for sharper dermoscopic photo |
| Corrupt image / decode failure | Quality Gate | Return `QualityGateError`; do not invoke DINOv2 model |
| Missing or incompatible model bundle | Prediction Service | Halt inference safely; display model bundle availability error in UI |
| Non-finite (NaN/Inf) logits or probabilities | Prediction Service | Halt inference; log operational error; do not present scores to user |
| Maximum probability $<$ global threshold | Decision Policy | Flag output as **Inconclusive — clinical review required** |
| High-risk class probability $\ge$ threshold | Decision Policy | Surface independent risk flag regardless of whether class is top-ranked |
| SQLite database locked or unavailable | History Manager | Complete inference display; show warning: *"History storage unavailable"* |

---

## 3. Low-Level Design (LLD)

### 3.1 Training and Evaluation Sequence

```mermaid
sequenceDiagram
    participant Engineer as ML Engineer
    participant Loader as HAM10000Loader
    participant Splitter as GroupedSplitGenerator
    participant Trainer as DINOv2Trainer
    participant Selector as CheckpointSelector
    participant Calibrator as TemperatureScaler
    participant Evaluator as OOFEvaluator
    participant ModelCard as ModelCardGenerator

    Engineer->>Loader: Load metadata CSV and image directories
    Loader->>Loader: Validate 10,015 files, checksums, and 7 classes
    Loader-->>Splitter: Validated DataFrame records
    Splitter->>Splitter: Generate 5 lesion-grouped outer folds + inner validation splits
    Splitter->>Splitter: Assert zero lesion_id overlap across partitions

    loop For each of 5 Outer Folds
        Splitter-->>Trainer: Fold training & inner-validation splits
        Trainer->>Trainer: Train DINOv2 encoder + 7-class linear head
        Trainer->>Selector: Submit epoch checkpoints & inner-val predictions
        Selector-->>Trainer: Return best checkpoint (max high-risk recall @ spec >= 0.80)
        Trainer->>Calibrator: Submit inner-val logits and true labels
        Calibrator->>Calibrator: Fit scalar temperature T via NLL minimization
        Calibrator->>Calibrator: Determine global confidence & risk thresholds
        Trainer->>Evaluator: Generate outer-fold predictions with selected checkpoint
        Calibrator-->>Evaluator: Apply learned T to outer-fold logits
    end

    Evaluator->>Evaluator: Pool 5-fold OOF predictions & compute per-class metrics
    Evaluator->>Evaluator: Compute 95% bootstrap CIs via lesion_id resampling (1000 iterations)
    Evaluator->>ModelCard: Submit metrics report, confusion matrix, and config hash
    ModelCard-->>Engineer: Versioned model_bundle.pth and model_card.md
```

### 3.2 Single-Image Inference Sequence

```mermaid
sequenceDiagram
    actor User as Clinical Reviewer
    participant UI as Streamlit Dashboard
    participant Gate as QualityGate
    participant Prep as DINOv2 Preprocessor
    participant Model as DINOv2 Classifier
    participant Cal as TemperatureScaler
    participant Policy as DecisionPolicy

    User->>UI: Upload dermatoscopic image
    UI->>Gate: Validate upload (magic bytes, dimensions, blur score, strip EXIF)
    alt Image fails Quality Gate
        Gate-->>UI: Return QualityGateError (e.g., Blur detected / Corrupt file)
        UI-->>User: Display actionable rejection banner
    else Image passes Quality Gate
        Gate-->>Prep: Sanitized RGB PIL Image
        Prep->>Model: Normalized Tensor [1, 3, 224, 224]
        Model-->>Cal: Raw unnormalized logits [7]
        Cal->>Cal: scaled_logits = logits / T
        Cal->>Cal: probs = softmax(scaled_logits)
        Cal-->>Policy: Calibrated probabilities [7]
        Policy->>Policy: Rank classes, check confidence gating, evaluate risk thresholds
        Policy-->>UI: Return PredictionResult (ranked scores, flags, inconclusive)
        UI-->>User: Render ranked probabilities, risk alerts, and mandatory disclaimers
    end
```

### 3.3 Core Classes (UML Class Diagram)

```mermaid
classDiagram
    class HAM10000Loader {
      +load_dataset(metadata_path, image_dirs) DataFrame
      +validate_image_paths() List~Path~
      +get_class_distribution() Dict~str, int~
    }
    class GroupedSplitGenerator {
      +generate_outer_folds(df, n_splits=5) List~Tuple~
      +generate_inner_validation(train_df, val_fraction=0.15) Tuple
      +validate_split_integrity(train_df, val_df, test_df) bool
    }
    class DINOv2Trainer {
      +initialize_model(backbone_name, num_classes=7) nn.Module
      +train_fold(train_loader, val_loader, fold_idx) Tuple
      +compute_class_weights(train_df) Tensor
      +run_imbalance_ablation(fold_data) Dict~str, float~
    }
    class QualityGate {
      +validate(image_bytes) Tuple~bool, Optional~str~~
      +compute_blur_score(image_array) float
      +strip_exif(pil_image) Image
    }
    class TemperatureScaler {
      +fit(val_logits, val_labels) float
      +apply(logits) Tensor
      +get_calibrated_probs(logits) Tensor
      +compute_ece(probs, labels, n_bins=15) float
    }
    class ThresholdOptimizer {
      +fit_global_threshold(probs, labels) float
      +fit_high_risk_thresholds(probs, labels) Dict~str, float~
    }
    class DecisionPolicy {
      +apply_decision_logic(probs, global_thresh, risk_thresh) PredictionResult
    }
    class PredictionService {
      +predict(image_bytes, model_bundle) PredictionResult
    }
    class OOFEvaluator {
      +compute_metrics(labels, probs) MetricsReport
      +compute_bootstrap_ci(df, metric_func, n_iter=1000) Dict
    }
    class HistoryManager {
      +save_prediction(result, image, consent) HistoryRecord
      +list_history(filters, limit, offset) List~HistoryRecord~
      +delete_record(prediction_id) bool
      +cleanup_expired_records(retention_days=90) int
    }
    class PredictionRepository {
      +insert_prediction(record) str
      +insert_probabilities(prediction_id, probs) void
      +list_predictions(filters, limit, offset) List~HistoryRecord~
      +delete_prediction(prediction_id) bool
    }
    class SQLiteConnectionManager {
      +get_connection() Connection
      +initialize_schema() void
      +transaction() ContextManager
    }

    HAM10000Loader --> GroupedSplitGenerator
    GroupedSplitGenerator --> DINOv2Trainer
    DINOv2Trainer --> TemperatureScaler
    DINOv2Trainer --> ThresholdOptimizer
    DINOv2Trainer --> OOFEvaluator
    PredictionService --> QualityGate
    PredictionService --> TemperatureScaler
    PredictionService --> DecisionPolicy
    PredictionService --> HistoryManager : opt-in save
    HistoryManager --> PredictionRepository
    PredictionRepository --> SQLiteConnectionManager
```

### 3.4 Dataset Loading and Grouped Leakage Controls

- **Loader Integrity:** The loader joins `HAM10000_metadata.csv` to image directories, verifying that all 10,015 records resolve to readable files. Duplicate file paths and missing values are flagged.
- **Lesion-Aware Splitting:** Images with the same `lesion_id` are grouped using scikit-learn's `StratifiedGroupKFold`. 
- **Strict Disjointness:** Before training commences, the split generator explicitly asserts:
  $$\text{lesions}(\text{train}) \cap \text{lesions}(\text{val}) = \emptyset \quad \text{and} \quad \text{lesions}(\text{train}) \cap \text{lesions}(\text{test}) = \emptyset$$
- **Minority Stratification:** When rare classes (`df`, `vasc`) have low lesion counts, fold distributions are logged and documented in the model card rather than artificially grouping distinct lesions.

### 3.5 Model Construction and Training

- **Backbone Selection:** Pretrained **DINOv2** (`dinov2_vits14`), providing 384-dimensional visual representations via a 14×14 patch Vision Transformer.
- **Baseline Head:** A single linear layer mapping 384 features to 7 logits in fixed class order. The DINOv2 visual backbone is frozen in the MVP baseline to ensure fast, reproducible convergence and prevent overfitting on small classes.
- **Class Imbalance Handling:**
  - Evaluates three strategies: (1) `plain_ce` (unweighted cross-entropy), (2) `weighted_ce` (inverse-frequency loss weights), and (3) `weighted_ce_oversample` (minority class oversampling with albumentations transforms).
  - **Ablation Protocol:** All imbalance strategies must be compared across the **exact same 5 folds** using the **exact same validation protocol**, selecting the strategy that maximizes cross-validated mean high-risk recall.

### 3.6 Checkpoint Selection Rule

Checkpoint selection evaluates only inner-validation data at each epoch:
$$\text{maximize} \quad \overline{\text{Recall}}_{\text{high-risk}} = \frac{\text{Recall}_{\text{mel}} + \text{Recall}_{\text{bcc}} + \text{Recall}_{\text{akiec}}}{3}$$
$$\text{subject to} \quad \overline{\text{Specificity}}_{\text{high-risk}} \ge 0.80$$
Ties are broken by validation `macro-F1`. If no checkpoint satisfies the specificity constraint, the fallback rule chooses the checkpoint with the highest validation `macro-F1` and logs the constraint violation.

### 3.7 Post-Hoc Calibration and Threshold Optimization

- **Temperature Fitting:** The optimal scalar $T > 0$ is fitted on validation logits by minimizing negative log-likelihood (NLL) via L-BFGS-B:
  $$T^* = \arg\min_T \left( - \frac{1}{N} \sum_{i=1}^N \log \left[ \text{softmax}\left(\frac{\mathbf{z}_i}{T}\right)_{y_i} \right] \right)$$
- **Expected Calibration Error (ECE):** Evaluated post-calibration across 15 equal-width confidence bins:
  $$\text{ECE} = \sum_{m=1}^{15} \frac{|B_m|}{N} \left| \text{acc}(B_m) - \text{conf}(B_m) \right|$$
- **Threshold Optimization:**
  - **Global Confidence Threshold ($\tau_{\text{global}}$):** Selected on inner-validation data to identify low-confidence predictions that warrant an `inconclusive` status.
  - **Class-Specific Risk Thresholds ($\tau_{\text{mel}}, \tau_{\text{bcc}}, \tau_{\text{akiec}}$):** Tuned on validation data to achieve $\ge 85\%$ sensitivity for melanoma and basal cell carcinoma, and $\ge 70\%$ sensitivity for actinic keratoses.

### 3.8 Database Design (SQLite Persistence & Privacy)

The system utilizes a local, durable **SQLite** database (`skin_classifier.db`) managed via a dedicated Data Access Layer (DAL). It enforces foreign-key constraints, parameterized queries, and transactional integrity.

#### Entity-Relationship Diagram

```mermaid
erDiagram
    MODEL_VERSIONS ||--o{ PREDICTIONS : used_for
    PREDICTIONS ||--|{ PREDICTION_PROBABILITIES : contains
    PREDICTIONS ||--o{ AUDIT_EVENTS : records

    MODEL_VERSIONS {
        string model_version PK
        string backbone_id
        string config_hash
        string bundle_path
        float temperature
        string created_at
    }
    PREDICTIONS {
        string prediction_id PK
        string model_version FK
        string created_at
        string predicted_class
        float confidence
        boolean inconclusive
        string risk_flags_json
        boolean quality_gate_passed
        string image_storage_key
        string retention_expires_at
    }
    PREDICTION_PROBABILITIES {
        string prediction_id PK, FK
        string class_label PK
        float probability
    }
    AUDIT_EVENTS {
        integer event_id PK
        string prediction_id FK
        string event_type
        string event_at
        string details_json
    }
```

#### Reference SQL Schema (DDL)

```sql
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
    predicted_class TEXT NOT NULL CHECK (predicted_class IN ('akiec','bcc','bkl','df','mel','nv','vasc')),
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
    class_label TEXT NOT NULL CHECK (class_label IN ('akiec','bcc','bkl','df','mel','nv','vasc')),
    probability REAL NOT NULL CHECK (probability >= 0.0 AND probability <= 1.0),
    PRIMARY KEY (prediction_id, class_label),
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN ('saved','viewed','deleted','expired')),
    event_at TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_class_created ON predictions(predicted_class, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_inconclusive ON predictions(inconclusive, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_model_version ON predictions(model_version);
```

#### Privacy, Image Sanitization, and Retention

1. **Opt-In Consent:** Images and inference results are transient in memory by default. They are persisted to SQLite and disk **only** when the user explicitly clicks "Save Case to History".
2. **Private Image Store:** When saved, images are re-encoded as EXIF-stripped RGB PNGs, stored in `data/sanitized_images/` with a non-predictable UUID filename, outside the public web root.
3. **Automated 90-Day Retention Cleanup:** A background/startup cleanup routine identifies records where `datetime('now') >= retention_expires_at`, deletes the cascaded database rows, removes the associated image file, and logs reconciliation metrics.

---

## 4. Model and Decision Logic

### 4.1 Decision Policy Table

| Condition | System Action | UI / Clinical Status |
|---|---|---|
| Image format unsupported or byte decode fails | Quality Gate rejects image | Error message; inference aborted |
| Image dimensions $< 224\times 224$ pixels | Quality Gate rejects image | Error message; prompt for higher resolution |
| Laplacian variance blur score $< 100.0$ | Quality Gate rejects image | Warning: *Image excessively blurry; retake photograph* |
| Calibrated confidence $\max(\mathbf{p}) < \tau_{\text{global}}$ | Set `is_inconclusive = True` | Banner: **Inconclusive result — human clinician review required** |
| Probability $p_{\text{mel}} \ge \tau_{\text{mel}}$ | Trigger `mel` risk flag | Independent Warning: **High-Risk Melanoma Escalation** |
| Probability $p_{\text{bcc}} \ge \tau_{\text{bcc}}$ | Trigger `bcc` risk flag | Independent Warning: **High-Risk Basal Cell Carcinoma Escalation** |
| Probability $p_{\text{akiec}} \ge \tau_{\text{akiec}}$ | Trigger `akiec` risk flag | Independent Warning: **Pre-Malignant Actinic Keratoses Escalation** |
| Confidence sufficient and no risk thresholds crossed | Present ranked class scores | Ranked distribution with persistent non-diagnostic notice |

*Note on Independent High-Risk Escalation:* High-risk flags are evaluated **independently of class rank**. If melanoma probability exceeds $\tau_{\text{mel}}$, the risk alert triggers even if melanoma is ranked 4th or 5th behind benign classes.

### 4.2 Inference Logic (Pseudocode)

```text
function predict(image_bytes, model_bundle):
    # Step 1: Quality Gate validation
    quality_passed, reason, sanitized_image = quality_gate.validate(image_bytes)
    if not quality_passed:
        raise QualityGateError(reason)
    
    # Step 2: DINOv2 Preprocessing
    tensor = preprocess_dinov2(sanitized_image, model_bundle.preprocessing_config)
    
    # Step 3: DINOv2 Forward Pass (Deterministic single pass, no TTA in MVP)
    with torch.no_grad():
        logits = model_bundle.model(tensor)
    assert logits.shape == [1, 7] and not has_nan_or_inf(logits)
    
    # Step 4: Temperature Scaling Calibration
    scaled_logits = logits / model_bundle.temperature
    probabilities = softmax(scaled_logits)
    assert sum(probabilities) ~= 1.0
    
    # Step 5: Decision Policy Evaluation
    ranked_classes = sort_descending(probabilities)
    confidence = maximum(probabilities)
    is_inconclusive = confidence < model_bundle.global_confidence_threshold
    
    risk_flags = []
    for class_name in ['mel', 'bcc', 'akiec']:
        if probabilities[class_name] >= model_bundle.high_risk_thresholds[class_name]:
            risk_flags.append(class_name)
            
    return PredictionResult(
        predicted_class=ranked_classes[0].name,
        confidence=confidence,
        class_probabilities=probabilities,
        is_inconclusive=is_inconclusive,
        risk_flags=risk_flags,
        model_version=model_bundle.model_version,
        config_hash=model_bundle.config_hash
    )
```

---

## 5. Evaluation and Verification Policy

- **Primary Metrics:**
  - High-risk recall: $\text{Recall}_{\text{mel}}$, $\text{Recall}_{\text{bcc}}$, $\text{Recall}_{\text{akiec}}$ reported individually and as a composite mean.
  - Per-class precision, recall, specificity, F1-score, and support for all 7 classes.
  - Overall Macro-averaged F1 score.
  - Multi-class Expected Calibration Error (ECE) with 15 bins and Brier score.
  - Full $7\times 7$ confusion matrix (raw counts and row-normalized recall view).
  - One-vs-Rest ROC-AUC and PR-AUC curves per class.
- **Uncertainty Quantification:** 95% bootstrap confidence intervals generated by resampling `lesion_id` groups across 1,000 iterations.
- **Reporting vs. Testing Boundary:** Software tests verify pipeline execution and mathematical correctness. Model quality metrics are **evaluated and reported**, never hardcoded as assertions in automated pytest suites.

---

## 6. Minimal Interfaces and Artifacts

| Artifact / Interface | Required Contents |
|---|---|
| `config.yaml` | DINOv2 backbone name (`dinov2_vits14`), input size (224), frozen layers, seed, learning rate, batch size, folds (5), quality gate thresholds, retention days |
| `model_bundle.pth` | Model weights, DINOv2 normalization stats, class names list, learned temperature $T$, global & risk thresholds, model version, config hash |
| `PredictionResult` | Ranked class probabilities dictionary, predicted top class, confidence, `is_inconclusive`, risk flags list, model version, config hash |
| `schema.sql` | Complete SQLite DDL statements, PRAGMA foreign keys, and indexes |
| `PredictionRepository` | Parameterized SQLite CRUD methods returning typed dataclasses |
| `HistoryManager` | Opt-in consent enforcement, query pagination, record deletion, and retention cleanup |
| `ImageStore` | Private EXIF-sanitized PNG file storage and safe deletion routines |
| `QualityGate` | Format validation, dimension verification, decodability checks, and Laplacian blur score calculation |
| `MetricsReport` | Per-class metrics, support counts, confusion matrix, ROC/PR data, calibration scores, and bootstrap CIs |
| `model_card.md` | Model architecture, HAM10000 training distribution, skin-tone representation gaps, OOF metrics with CIs, known biases, and non-diagnostic disclaimers |

---

## 7. Testing and Acceptance Strategy

### 7.1 Unit Tests
- `test_label_mapping_integrity`: Verify 7-class name-to-index and index-to-name bijective mappings.
- `test_quality_gate_rejection`: Assert rejection of corrupt bytes, files $< 224\times 224$, non-JPEG/PNG formats, and images with Laplacian blur variance $< 100.0$.
- `test_quality_gate_exif_stripping`: Verify that images processed by Quality Gate contain zero EXIF metadata tags.
- `test_temperature_scaling_nll`: Assert that learned temperature parameter $T > 0$ strictly minimizes validation NLL.
- `test_ece_computation`: Verify that 15-bin ECE calculation accurately reflects synthetic calibration differences.
- `test_independent_risk_flags`: Verify risk flags trigger whenever a class crosses threshold, even if ranked 4th or 5th.
- `test_confidence_gating`: Verify that $\max(\mathbf{p}) < \tau_{\text{global}}$ sets `is_inconclusive = True`.

### 7.2 Data Integrity and Split Tests
- `test_dataset_resolution`: Confirm all 10,015 HAM10000 images are resolved and valid.
- `test_zero_lesion_leakage`: **Assert pairwise disjoint lesion ID sets across train, val, and test partitions:**
  `assert set(train_lesions).isdisjoint(set(val_lesions))` and `assert set(train_lesions).isdisjoint(set(test_lesions))`.
- `test_oof_coverage`: Verify that pooled out-of-fold predictions contain exactly one prediction per dataset sample.

### 7.3 Integration and Persistence Tests
- `test_end_to_end_inference`: Run a valid sample through Quality Gate $\to$ DINOv2 $\to$ Calibrator $\to$ Policy, asserting valid output.
- `test_opt_in_persistence`: Verify that without user consent, no records or images are written to SQLite or disk.
- `test_transactional_history_save`: Verify transactional atomic writes to `predictions` and `prediction_probabilities`.
- `test_cascade_deletion`: Assert that deleting a prediction record removes all child probabilities, audit events, and image files.
- `test_retention_cleanup`: Simulate expired records and assert safe cleanup of database rows and orphaned image files.

---

## 8. Phased Implementation Roadmap

```mermaid
gantt
    title Phased Development Roadmap
    dateFormat  YYYY-MM-DD
    section Phase 1 (Core MVP)
    HAM10000 Loader & Grouped Splits    :active, p1_1, 2026-11-01, 7d
    DINOv2 Frozen Baseline Training     :p1_2, after p1_1, 10d
    Calibration & Checkpoint Selection  :p1_3, after p1_2, 7d
    Quality Gate with Blur Detection    :p1_4, after p1_3, 5d
    SQLite DAL & Opt-in History         :p1_5, after p1_4, 7d
    Streamlit Dashboard & Model Card    :p1_6, after p1_5, 7d
    section Phase 1.5 (Post-MVP)
    DINOv2 Fine-Tuning & LoRA           :p2_1, after p1_6, 10d
    Imbalance Strategy Cross-Val Ablation:p2_2, after p2_1, 7d
    section Phase 2 (Advanced Post-MVP)
    Test-Time Augmentation (TTA)        :p3_1, after p2_2, 7d
    Vision Transformer Explainability   :p3_2, after p3_1, 7d
    section Phase 3 (Future)
    Out-of-Distribution (OOD) Detection :p4_1, after p3_2, 14d
    Mobile ONNX Export                  :p4_2, after p4_1, 10d
```

### Phase 1: Core MVP Baseline (Standardized DINOv2)
- **Goal:** Deliver an end-to-end, reproducible, leakage-free prototype with standardized DINOv2 backbone.
- **Key Deliverables:**
  1. HAM10000 dataset loading, integrity verification, and 5-fold `StratifiedGroupKFold` split generator.
  2. Pretrained DINOv2 encoder (`dinov2_vits14`) with a frozen backbone and 7-class linear head.
  3. Inner-validation checkpoint selection (maximizing high-risk recall at $\ge 0.80$ specificity).
  4. Post-hoc temperature scaling fitted via NLL minimization; 15-bin ECE reporting.
  5. Quality Gate with OpenCV Laplacian blur detection, resolution checks, and EXIF stripping.
  6. Decision policy with global confidence gating and independent high-risk flags.
  7. Normalized SQLite persistence with opt-in consent, parameterized queries, and 90-day retention cleanup.
  8. Multi-tab Streamlit dashboard (Upload, Metrics, Model Card, History) with mandatory disclaimers.

### Phase 1.5: DINOv2 Adaptation & Imbalance Ablation (Post-MVP)
- **Goal:** Enhance feature discrimination and compare imbalance handling.
- **Key Deliverables:**
  1. Explore DINOv2 fine-tuning (unfreezing last 2-4 transformer blocks or parameter-efficient LoRA).
  2. Cross-validated ablation of imbalance strategies (`plain_ce`, `weighted_ce`, `weighted_ce_oversample`) across identical folds.

### Phase 2: Explainability & Test-Time Augmentation (Post-MVP)
- **Goal:** Add explainability overlays and multi-view inference.
- **Key Deliverables:**
  1. **Test-Time Augmentation (TTA):** Implement `TTAHandler` averaging logits across 5 views. *Constraint:* Calibration temperature must be refit on TTA-aggregated validation logits.
  2. **ViT Explainability:** Implement Attention Rollout or attention-weighted Grad-CAM for DINOv2 transformer blocks with prominent clinical caveats.

### Phase 3: Out-of-Distribution & Mobile Optimization (Future)
- **Goal:** Strengthen clinical guardrails and deployment flexibility.
- **Key Deliverables:**
  1. Out-of-Distribution (OOD) detector to flag non-dermoscopic or non-skin photographs.
  2. External dataset validation on BCN20000 or ISIC 2019/2020.
  3. ONNX runtime export for low-latency CPU inference.

---

## 9. Safety, Privacy, and Clinical Limitations

1. **Explicit Prototype Status:** The dashboard and model card persistently display: **"Research Prototype — Not a Certified Diagnostic Device. For research and clinical triage exploration only."**
2. **Domain Boundary ("Dermoscopic Images Only"):** The model is trained exclusively on dermatoscopic images. Performance on smartphone or consumer camera photos is completely untested and expected to fail.
3. **Inconclusive Results:** Predictions with calibrated confidence below the threshold are marked **Inconclusive — human clinical assessment required**. Low confidence is never converted to "benign" or "no risk".
4. **Independent High-Risk Flagging:** Melanoma, basal cell carcinoma, and actinic keratoses flags trigger on their independent probability thresholds, ensuring that high-risk conditions are not masked by majority-class probabilities.
5. **Quality Gate Safeguards:** Images with severe motion blur, low resolution, or corruption are rejected before reaching the model. The model card explicitly documents that technical quality checks cannot detect distribution shift or clinical validity.
6. **Data Privacy & GDPR/HIPAA:** Uploaded images are sanitized and only saved upon explicit opt-in consent. Private storage keeps images outside the web root under opaque UUID filenames. Automated 90-day retention cleanup and individual record deletion ensure user control over data.
7. **Representation & Demographic Biases:** HAM10000 predominantly represents Fitzpatrick skin phototypes I–III from Austrian and Australian clinics. The model card documents known skin-tone gaps, acquisition device biases, and label noise from retrospective consensus diagnoses.

---

# 10. Technical Appendix

### 10.1 Complete Python Dataclasses

```python
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from datetime import datetime
import numpy as np

@dataclass
class ImageRecord:
    """Represents a single verified HAM10000 dataset image."""
    image_id: str
    lesion_id: str
    dx: str  # One of: 'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'
    image_path: Path
    fold_assignment: Optional[int] = None
    split: Optional[str] = None  # 'train', 'val', or 'test'

@dataclass
class PredictionResult:
    """Structured output of the inference pipeline."""
    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]  # Sorted descending
    is_inconclusive: bool
    risk_flags: List[str] = field(default_factory=list)
    model_version: str = ""
    config_hash: str = ""
    quality_gate_passed: bool = True
    blur_score: float = 0.0

@dataclass
class FoldMetrics:
    """Evaluation metrics for a single cross-validation fold or pooled OOF."""
    fold_idx: int
    per_class_precision: Dict[str, float]
    per_class_recall: Dict[str, float]
    per_class_recall_ci: Dict[str, Tuple[float, float]]  # 95% Bootstrap CI
    per_class_f1: Dict[str, float]
    macro_f1: float
    high_risk_recall_mean: float
    high_risk_specificity_mean: float
    confusion_matrix: np.ndarray
    roc_curves: Dict[str, Dict[str, np.ndarray]]
    pr_curves: Dict[str, Dict[str, np.ndarray]]
    ece_before_calibration: float
    ece_after_calibration: float

@dataclass
class CheckpointMetadata:
    """Metadata saved with each model bundle."""
    checkpoint_path: Path
    config_hash: str
    fold_idx: int
    epoch: int
    temperature: float
    global_confidence_threshold: float
    high_risk_thresholds: Dict[str, float]
    validation_metrics: Dict[str, float]
    created_at: datetime = field(default_factory=datetime.utcnow)

@dataclass
class HistoryRecord:
    """A saved patient prediction case for clinical audit."""
    prediction_id: str
    model_version: str
    created_at: datetime
    predicted_class: str
    confidence: float
    inconclusive: bool
    risk_flags: List[str]
    quality_gate_passed: bool
    probabilities: Dict[str, float]
    image_storage_key: Optional[str] = None
    retention_expires_at: Optional[datetime] = None
```

### 10.2 Complete Component Interfaces

```python
from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

class HAM10000Loader:
    def __init__(self, metadata_path: Path, image_dirs: List[Path]):
        self.metadata_path = metadata_path
        self.image_dirs = image_dirs

    def load_dataset(self) -> pd.DataFrame:
        """Loads and validates all 10,015 HAM10000 records."""
        ...

    def get_class_distribution(self) -> Dict[str, int]:
        """Returns sample counts per diagnostic class."""
        ...

    def validate_image_paths(self) -> List[Path]:
        """Verifies existence and readability of all image files."""
        ...

class GroupedSplitGenerator:
    def __init__(self, n_outer_folds: int = 5, val_fraction: float = 0.15, random_state: int = 42):
        self.n_outer_folds = n_outer_folds
        self.val_fraction = val_fraction
        self.random_state = random_state

    def generate_outer_folds(self, df: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Generates 5 outer folds using StratifiedGroupKFold on lesion_id."""
        ...

    def generate_inner_validation(self, train_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Carves a disjoint lesion-grouped inner validation split (~15%)."""
        ...

    def validate_split_integrity(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
        """Verifies that no lesion_id appears across multiple partitions."""
        ...

class QualityGate:
    def __init__(self, blur_threshold: float = 100.0, min_width: int = 224, min_height: int = 224,
                 supported_formats: Optional[List[str]] = None):
        self.blur_threshold = blur_threshold
        self.min_width = min_width
        self.min_height = min_height
        self.supported_formats = supported_formats or ['JPEG', 'PNG']

    def validate(self, image_bytes: bytes) -> Tuple[bool, Optional[str], Optional[Image.Image], float]:
        """Runs decodability, dimension, format, blur checks, and strips EXIF."""
        ...

    def compute_blur_score(self, image_array: np.ndarray) -> float:
        """Calculates the Laplacian variance of the grayscale image."""
        ...

class DINOv2Preprocessor:
    def __init__(self, input_size: int = 224):
        self.input_size = input_size
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

    def preprocess(self, pil_image: Image.Image) -> torch.Tensor:
        """Resizes (bicubic) and normalizes image for DINOv2 input."""
        ...

class DINOv2Classifier(nn.Module):
    def __init__(self, backbone_name: str = "dinov2_vits14", num_classes: int = 7, freeze_backbone: bool = True):
        super().__init__()
        self.backbone = torch.hub.load('facebookresearch/dinov2', backbone_name)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        embed_dim = self.backbone.embed_dim  # 384 for vits14
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)

class TemperatureScaler:
    def __init__(self):
        self.temperature: float = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        """Optimizes scalar T by minimizing NLL on validation logits."""
        ...

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        """Scales logits by 1/T."""
        ...

    def get_calibrated_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Applies softmax to temperature-scaled logits."""
        ...

    def compute_ece(self, probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
        """Calculates Expected Calibration Error using 15 equal-width bins."""
        ...

class ThresholdOptimizer:
    def __init__(self, high_risk_classes: Optional[List[str]] = None):
        self.high_risk_classes = high_risk_classes or ['mel', 'bcc', 'akiec']

    def fit_global_threshold(self, probs: np.ndarray, labels: np.ndarray) -> float:
        """Finds confidence threshold for inconclusive gating."""
        ...

    def fit_high_risk_thresholds(self, probs: np.ndarray, labels: np.ndarray, class_names: List[str]) -> Dict[str, float]:
        """Calculates per-class decision thresholds maximizing recall for high-risk classes."""
        ...

class PredictionService:
    def __init__(self, model_bundle: Any, quality_gate: QualityGate):
        self.model_bundle = model_bundle
        self.quality_gate = quality_gate

    def predict(self, image_bytes: bytes) -> PredictionResult:
        """Coordinates quality check, preprocessing, forward pass, calibration, and policy."""
        ...

class HistoryManager:
    def __init__(self, repository: Any, image_store: Any, retention_days: int = 90):
        self.repository = repository
        self.image_store = image_store
        self.retention_days = retention_days

    def save_prediction(self, result: PredictionResult, image: Image.Image, consent_given: bool) -> HistoryRecord:
        """Persists prediction and sanitized image if consent is explicitly granted."""
        ...

    def list_history(self, class_filter: Optional[str] = None, min_confidence: Optional[float] = None,
                     limit: int = 50, offset: int = 0) -> List[HistoryRecord]:
        """Queries past records with pagination and filters."""
        ...

    def delete_record(self, prediction_id: str) -> bool:
        """Removes a case from the database and deletes its associated image file."""
        ...

    def cleanup_expired_records(self) -> int:
        """Purges records older than retention_days."""
        ...
```

### 10.3 Reference `config.yaml` Schema

```yaml
# Configuration schema for Skin Lesion Classifier (DINOv2)
system:
  seed: 42
  device: "cuda"  # "cuda" or "cpu"

data:
  metadata_path: "data/HAM10000/HAM10000_metadata.csv"
  image_dirs:
    - "data/HAM10000/images_part1"
    - "data/HAM10000/images_part2"
  n_outer_folds: 5
  val_fraction: 0.15
  num_workers: 4

model:
  backbone_name: "dinov2_vits14"  # Pretrained DINOv2 Small ViT (384-dim, patch 14)
  input_size: 224
  num_classes: 7
  class_order: ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
  freeze_backbone: true

training:
  imbalance_strategy: "weighted_ce"  # Options: "plain_ce", "weighted_ce", "weighted_ce_oversample"
  learning_rate: 0.0005
  weight_decay: 0.01
  batch_size: 32
  epochs: 40
  early_stopping_patience: 8

checkpoint:
  selection_criterion: "max_high_risk_recall"
  min_specificity: 0.80
  tiebreaker: "macro_f1"

quality_gate:
  enabled: true
  supported_formats: ["JPEG", "PNG"]
  min_resolution: [224, 224]
  blur_threshold: 100.0  # Laplacian variance threshold

evaluation:
  high_risk_classes: ["mel", "bcc", "akiec"]
  bootstrap_iterations: 1000
  ece_bins: 15

persistence:
  database_path: "data/skin_classifier.db"
  image_storage_dir: "data/sanitized_images"
  retention_days: 90
```

### 10.4 Runnable Reference Implementations

#### Temperature Scaling (NLL Optimization)
```python
import numpy as np
from scipy.optimize import minimize

def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """
    Fits optimal scalar temperature T by minimizing negative log-likelihood (NLL).
    
    Args:
        logits: Validation pre-softmax model outputs [N, 7]
        labels: Ground-truth class indices [N]
        
    Returns:
        Optimal temperature scalar T > 0
    """
    def nll_objective(t_val):
        T = t_val[0]
        scaled = logits / T
        # Numerically stable log-softmax
        shift = scaled - np.max(scaled, axis=1, keepdims=True)
        log_probs = shift - np.log(np.sum(np.exp(shift), axis=1, keepdims=True) + 1e-12)
        nll = -np.mean(log_probs[np.arange(len(labels)), labels])
        return nll

    res = minimize(nll_objective, x0=[1.0], bounds=[(0.05, 10.0)], method='L-BFGS-B')
    return float(res.x[0])
```

#### Expected Calibration Error (ECE) Evaluation
```python
import numpy as np

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """
    Computes Expected Calibration Error (ECE) across n_bins equal-width confidence bins.
    
    Args:
        probs: Softmax probability distribution [N, 7]
        labels: Ground-truth class indices [N]
        n_bins: Number of confidence bins (default: 15)
        
    Returns:
        Scalar ECE score
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(labels)
    
    for i in range(n_bins):
        lower = bin_limits[i]
        upper = bin_limits[i + 1]
        mask = (confidences > lower) & (confidences <= upper)
        bin_count = np.sum(mask)
        
        if bin_count > 0:
            bin_acc = np.mean(accuracies[mask])
            bin_conf = np.mean(confidences[mask])
            ece += (bin_count / total_samples) * np.abs(bin_acc - bin_conf)
            
    return float(ece)
```

#### Lesion-Grouped Split Integrity Validation
```python
import pandas as pd

def validate_split_integrity(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
    """
    Validates that lesion_id groups are strictly disjoint across partitions.
    
    Raises:
        ValueError: If lesion leakage is detected.
    """
    train_lesions = set(train_df['lesion_id'].unique())
    val_lesions = set(val_df['lesion_id'].unique())
    test_lesions = set(test_df['lesion_id'].unique())
    
    train_val_overlap = train_lesions & val_lesions
    train_test_overlap = train_lesions & test_lesions
    val_test_overlap = val_lesions & test_lesions
    
    if train_val_overlap:
        raise ValueError(f"Split leakage: {len(train_val_overlap)} lesions appear in train and val")
    if train_test_overlap:
        raise ValueError(f"Split leakage: {len(train_test_overlap)} lesions appear in train and test")
    if val_test_overlap:
        raise ValueError(f"Split leakage: {len(val_test_overlap)} lesions appear in val and test")
        
    return True
```

#### Laplacian Blur Score Calculation
```python
import cv2
import numpy as np

def compute_blur_score(image: np.ndarray) -> float:
    """
    Calculates image sharpness score via variance of the Laplacian.
    
    Args:
        image: RGB or grayscale image array
        
    Returns:
        Sharpness variance score (higher = sharper, < 100.0 is typically blurry)
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())
```
