# Product Requirements Document
## Skin Lesion (Melanoma) Classifier
*Dermoscopy-Assisted Triage Support — Healthcare / Dermatology AI*

| Field | Detail |
|---|---|
| Domain | Data Science — Healthcare / Dermatology AI |
| Project | Skin Lesion (Melanoma) Classifier |
| Primary Dataset | HAM10000 (7-class dermatoscopic image dataset) |
| Stakeholders | Domain experts, data analysts, and business stakeholders in Healthcare / Dermatology AI |
| Core Tooling | Python, PyTorch or TensorFlow, EfficientNet/ResNet, scikit-learn, timm, albumentations |
| Document Type | Product Requirements Document (PRD) |
| Status | Draft v1.4 |

## 1. Product Vision & Goals
Build an end-to-end, transfer-learning image classifier for the seven HAM10000 lesion classes that can plausibly sit behind a dermoscopy-based triage workflow: it takes a dermatoscopic photo, returns a calibrated, class-ranked prediction, and is judged first on whether it catches malignant and pre-malignant lesions — not on aggregate accuracy alone. The system pairs the model with an interactive Streamlit dashboard for exploration and demonstration, and with a model card that states, in one place, what the model was trained on, how it performs per class, and where it should not be trusted.

- **Primary goal**: maximize recall on high-risk classes (melanoma, basal cell carcinoma, actinic keratoses) without hiding that trade-off behind an aggregate accuracy figure.
- **Secondary goal**: make model behaviour inspectable — confusion matrix, per-class metrics, and misclassification examples — for a non-engineering audience via the dashboard.
- **Tertiary goal**: produce a model card that documents dataset composition, known biases (skin tone representation, acquisition device, class imbalance) and stated limitations, so the tool is not presented as a diagnostic device.

Note: HAM10000 contains dermoscopic images. Performance on smartphone or clinical photographs is untested and expected to degrade; the system is positioned as dermoscopy-assisted triage support.

## 2. Problem Statement
### Current State
Dermatoscopic image classifiers are commonly trained on HAM10000 with default splits and default cross-entropy loss. The dataset is heavily imbalanced — melanocytic nevi (nv) account for roughly two-thirds of images, while dermatofibroma (df) and vascular lesions (vasc) each account for a little over one percent. A model trained naively on this distribution reports high overall accuracy while quietly under-detecting the rarer, clinically significant classes.

### Affected Stakeholders
- Domain experts (dermatologists) who would review or sanity-check model output.
- Data analysts and ML engineers building or maintaining the classifier.
- Business stakeholders evaluating whether the tool is viable to sit behind a screening product.

### Bottlenecks
- Class imbalance is severe and cannot be fixed by collecting more data within project scope.
- Aggregate accuracy is a misleading headline metric for a 7-class, imbalanced, safety-relevant task.
- Without a model card, limitations (skin-tone bias, image-quality sensitivity, no external validation) are easy to omit or forget.

### Business Impact
A classifier that reports 85%+ overall accuracy while missing a large share of actual melanoma or basal cell carcinoma cases is not a usable screening aid and would fail clinical or stakeholder review after the engineering work is already done. Surfacing per-class recall and documented limitations early avoids that late failure.

## 3. Target Personas
**Persona 1 — ML Engineer / Data Scientist (Builder)**
- Goals: Train a reliable transfer-learning classifier on HAM10000; correctly handle class imbalance; produce a defensible, reproducible evaluation.
- Pain points: Naive training collapses onto the majority class; picking the right imbalance strategy (weighted loss vs. augmentation vs. both) is non-obvious; evaluation needs to go beyond a single accuracy number.
- Tech skill: Advanced comfortable with PyTorch or TensorFlow, transfer learning, and experiment tracking.

**Persona 2 — Domain Expert / Clinical Reviewer**
- Goals: Understand where the model is strong and where it fails, per lesion class, before it is trusted near any screening workflow.
- Pain points: Cannot read code or training logs; needs a visual, class-by-class breakdown and a plain-language statement of limitations.
- Tech skill: Intermediate — comfortable with a dashboard and a written model card, not with notebooks.

**Persona 3 — Business / Product Stakeholder**
- Goals: Decide whether the classifier is mature enough to prototype into a teledermatology screening app.
- Pain points: Needs a single, honest view of performance and risk rather than a marketing-style accuracy claim.
- Tech skill: Basic — consumes the dashboard summary and the model card's limitations section.

## 4. User Journey
1. **Data preparation**: Engineer loads HAM10000, resolves images across both source directories, and builds 5 lesion-grouped, class-stratified outer folds, each with an inner validation split.
2. **Imbalance strategy selection**: Engineer runs the imbalance ablation (F-03) on one fold and selects the default strategy.
3. **Model training**: A pretrained backbone is fine-tuned per fold with the selected strategy.
4. **Evaluation**: Per-class precision/recall/F1, confusion matrix, and ROC/PR curves are computed on pooled out-of-fold predictions from 5-fold grouped CV, with high-risk class recall reported first.
5. **Model card authoring**: Dataset composition, class definitions, performance breakdown, and known limitations are compiled into a model card.
6. **Interactive review**: Domain experts and stakeholders upload sample images to the Streamlit dashboard, inspect predictions, confidence, and the confusion matrix, and read the model card.
7. **Sign-off / iteration**: Reviewers flag weak classes; engineer iterates on augmentation, loss weighting, or thresholding and re-evaluates.

### 4.1 Use Cases

**UC-01: Train and evaluate the model** — Actor: ML Engineer
- Precondition: HAM10000 downloaded; config file set.
- Main flow: build 5 lesion-grouped folds with inner validation splits → run imbalance ablation on one fold → train per fold → select checkpoint, fit temperature, thresholds, and cutoffs on inner validation → predict held-out fold → pool out-of-fold metrics → generate model card → serve the best fold model with its own calibration.
- Postcondition: versioned checkpoint, config hash, metrics, and model card.

**UC-02: Classify a single image** — Actor: Domain Expert / Clinical Reviewer
- Precondition: dashboard running; deployed model loaded.
- Main flow: upload image → EXIF stripped → preprocess → predict → show top class, ranked calibrated probabilities, and confidence, with the "not a diagnostic device" banner visible.
- Alternate A: quality gate fails (Phase 1.5) → upload rejected with reason.
- Alternate B: low confidence → "Inconclusive — refer/review", never "no concern".
- Alternate C: unsupported or corrupt file → error message.
- Alternate D: image is not dermoscopic → no automatic detection this phase; the notice and model-card limitation are the only safeguards.
- Postcondition: prediction results and sanitized image are stored for clinical review and audit history.

**UC-03: Review model performance** — Actors: Clinical Reviewer, Business Stakeholder
- Main flow: open Metrics tab → read high-risk-class recall first → inspect confusion matrix and ROC/PR → open Model Card tab → read limitations.
- Alternate: reviewer flags a weak class → feedback passed to UC-04.
- Postcondition: reviewer has the data for a go/no-go on prototyping.

**UC-04: Iterate on weak classes** — Actor: ML Engineer
- Main flow: receive flagged class → adjust augmentation, loss, or thresholds → rerun UC-01 → compare against the previous checkpoint.
- Postcondition: new checkpoint hash and updated model card.

## 5. Scope
### In Scope (MVP)
- HAM10000-based 7-class classification (akiec, bcc, bkl, df, mel, nv, vasc).
- Transfer learning on pretrained CNN backbones (EfficientNet-B0/B3, ResNet-50), with post-hoc temperature scaling, per-class thresholds, and a low-confidence "inconclusive" flag.
- Class-imbalance handling via data augmentation and class-weighted / focal loss.
- Full evaluation suite: per-class precision/recall/F1, confusion matrix, ROC-AUC, PR-AUC.
- High-risk-class recall reported and tracked as the primary success signal.
- Interactive Streamlit dashboard for single-image inference, clinical review history, and metric exploration.
- A written model card documenting data, performance, and limitations.
- [Should Have] Vision Transformer (ViT) backbone.
- [Should Have] Test-Time Augmentation (TTA).
- [Should Have] Explainable AI (Grad-CAM).
- [Should Have] Image quality gate.

### Out of Scope (this phase)
- Clinical validation, regulatory clearance, or use as an actual diagnostic device.
- Datasets beyond HAM10000; multi-modal patient metadata fusion.
- Real-time mobile/on-device inference; native mobile app.
- Longitudinal lesion tracking or change-over-time analysis.
- Out-of-Distribution (OOD) detection.

## 6. Features
**F-01: Dataset Ingestion & Leakage-Safe Split** [Must Have]
*Load HAM10000 and produce a stratified split that a downstream model can be trusted to be evaluated on fairly.*
- Parse HAM10000_metadata.csv and resolve all 10,015 images across both image directories.
- Hold out nothing as a single fixed test set. Use 5-fold StratifiedGroupKFold grouped by lesion_id as the outer evaluation loop.
- Within each outer fold, carve a lesion-grouped validation split (~15% of the training portion) for checkpoint selection, temperature scaling, and per-class thresholds.
- Headline metrics are computed on pooled out-of-fold predictions across all 5 outer folds.
- Log per-class image counts per fold and per split; flag df, vasc, and akiec as imbalance-priority classes.

**F-02: Preprocessing & Augmentation Pipeline** [Must Have / Should Have]
*Normalize inputs and apply augmentation strong enough to meaningfully expand the rarest classes.*
- Resize/crop to the backbone's expected input size; normalize with the backbone's pretrained statistics.
- [Should Have] Implement an image quality gate (blur detection via Laplacian variance, minimum resolution checks) to reject poor-quality uploads before inference.
- Implement hair removal (e.g., DullRazor) and vignette cropping as a configuration flag, no ablation. Whatever is chosen must be applied identically at inference.
- Augmentation pipeline (albumentations): flips, rotation, color jitter, zoom.
- Class-aware oversampling or heavier augmentation applied preferentially to minority classes (df, vasc, akiec, bcc).
- Augmentation parameters are configuration-driven and logged with each training run.

**F-03: Class-Imbalance Strategy** [Must Have]
*Make imbalance handling an explicit, swappable choice so its effect on high-risk recall can be measured.*
- Supported strategies: plain CE (baseline), class-weighted CE, and weighted CE + oversampling. Selectable via config.
- Ablation: run 3 strategies on one backbone (EfficientNet-B0, 224px) on a single fixed fold with identical seeds; select the default strategy by validation criterion (F-04), then run full 5-fold CV on the winner only.
- Every training run records strategy and parameters.

**F-04: Transfer-Learning Model Training** [Must Have / Should Have]
*Fine-tune a pretrained backbone rather than training from scratch, given the dataset size.*
- Backbone options: EfficientNet-B0/B3, ResNet-50 [Must Have], or Vision Transformers (e.g., DINOv2 ViT-S) [Should Have] to compare CNNs against self-supervised ViT backbones, selectable via config.
- Freeze early layers by default; fine-tune later blocks plus a new classification head.
- Default checkpoint criterion: highest mean recall over {mel, bcc, akiec} on validation subject to mean specificity ≥ 0.80 on those classes; ties broken by macro-F1. Criterion is configurable and logged.

**F-05: High-Risk-Class Recall Optimization** [Must Have / Should Have]
*Treat recall on high-risk classes as the metric that gates model acceptance.*
- Designate mel, bcc, and akiec as the priority-recall classes shown first in every report.
- Support a single recall-focused operating point for mel/bcc/akiec to trade precision for recall where it matters clinically.
- [Should Have] Utilize Test-Time Augmentation (TTA) during evaluation and dashboard inference (averaging predictions across multiple slight rotations/crops) to stabilize recall on rare, edge-case lesions.

**F-06: Evaluation & Confusion-Matrix Analysis** [Must Have]
*Give a full, per-class picture of performance rather than one aggregate score.*
- Report per-class recall with 95% bootstrap CIs (resampled by lesion_id), and high-risk-vs-benign sensitivity at 90% specificity. Report ECE before and after temperature scaling. Primary results use 5-fold StratifiedGroupKFold grouped by lesion_id.
- 7x7 confusion matrix, normalized and raw-count views, and mel-vs-nv confusion rate.
- ROC and precision-recall curves per class, with AUC reported.
- Macro and weighted F1 reported alongside — but never in place of — per-class recall.
- Apply post-hoc confidence calibration (e.g., Temperature Scaling) to ensure output probabilities align with true correctness likelihood, preventing overconfident false positives.

**F-07: Model Card** [Must Have]
*Document what the model is, what it was trained on, how it performs, and where it should not be trusted — in one place a non-engineer can read.*
- Sections: intended use and out-of-scope use, training data summary (source, class distribution, explicitly document skin-tone gap), evaluation results (per-class metrics, confusion matrix), and stated limitations.
- Limitations: No out-of-distribution detection in this phase; non-dermoscopic images can receive a confident-looking prediction.
- Label provenance: HAM10000 diagnoses combine histopathology, follow-up, and expert consensus; label noise is a stated limitation.
- Explicit statement that the tool is a research/screening-support prototype, not a diagnostic device.
- Versioned to the checkpoint and config hash that produced the reported metrics.
- Rendered both as a document artifact and as a tab inside the Streamlit dashboard.
- [Should Have] Grad-CAM/XAI overlays are indicative, not faithful explanations, and must not be read as clinical evidence (include caveat in UI and model card).

**F-08: Interactive Streamlit Dashboard** [Must Have / Should Have]
*Let a non-engineer upload an image and inspect model behaviour without touching code.*
- Dashboard shows a persistent "Dermoscopic images only" notice. Uploads are validated for file type, size, and decodability.
- Upload a dermatoscopic image; return the top prediction plus ranked class probabilities.
- Display a confidence indicator and flag low-confidence predictions as inconclusive rather than forcing a top-1 answer (cutoffs tuned on validation). For a screening tool, low confidence should flag as "inconclusive/refer", never "no concern".
- [Should Have] Integrate explainable AI (XAI) heatmaps (e.g., Grad-CAM) as an overlay alongside predictions.
- Metrics tab: confusion matrix, per-class precision/recall/F1, ROC/PR curves for the loaded checkpoint.
- Model card tab: renders the current model card in full.
- History & audit tab: browse previously analyzed cases with their stored sanitized images, predictions, and timestamps for longitudinal review.

**F-09: Experiment Reproducibility** [Should Have]
*Make every reported metric traceable back to a seed and configuration.*
- Every training run logs seed, backbone, imbalance strategy, augmentation config, and resulting checkpoint hash.
- Re-running a logged configuration reproduces reported metrics within stated tolerance (e.g., ±1 pt macro-F1, accounting for GPU nondeterminism).
- Checkpoints are named/hashed so the dashboard and model card always point at an identifiable model version.

**F-10: Batch Evaluation Export** [Could Have]
*Allow a reviewer to export results for offline sharing outside the dashboard.*
- Export confusion matrix, per-class metrics table, and model card as a single PDF or shareable report.
- Export includes the checkpoint hash and evaluation date for traceability.

## 7. Feature Priorities (MoSCoW)
| Priority | Features |
|---|---|
| Must Have (Core MVP) | F-01, F-02 (minus quality gate), F-03, F-04 (CNN only), F-05, F-06, F-07, F-08 (basic upload + low-confidence flag) |
| Should Have (Phase 1.5) | TTA (F-05), Grad-CAM (F-08), ViT backbone (F-04), Quality gate (F-02), F-09 |
| Could Have (Later) | F-10
| Won't Have (MVP) | Clinical/regulatory validation, external datasets, mobile app, on-device inference, longitudinal tracking, OOD detection |

## 8. Non-Functional Requirements
| Category | Requirement |
|---|---|
| Performance | Single-image prediction (CNN) returns in under 2 seconds on CPU/GPU. Prediction + TTA (5 crops) + XAI explanation returns in under 5 seconds on a mid-tier GPU. |
| Reproducibility | A logged training configuration (seed, backbone, strategy, augmentation) reproduces reported metrics within stated tolerance (e.g., ±1 pt macro-F1). |
| Transparency | Aggregate accuracy is never displayed without the accompanying per-class recall table. |
| Usability | Dashboard usable by a non-engineer domain expert without reading documentation. |
| Auditability | Every prediction and every reported metric traces back to a specific checkpoint hash and config. |
| Portability | Runs on a single mid-tier GPU (or CPU, with longer training time) — no distributed training requirement. |
| Privacy | Uploaded images and prediction records are stored for clinical review history with EXIF data stripped, and a persistent "not a diagnostic device" banner must be visible. |

## 9. Success Metrics
- Provisional targets (point estimate, with 95% CI reported alongside; each at ≥ 80% specificity): mel recall ≥ 0.85, bcc recall ≥ 0.85, akiec recall ≥ 0.70. Targets to be revised with domain experts.
- Expected Calibration Error (ECE) ≤ 0.05 post-temperature scaling.
- Confusion matrix and per-class F1 available for all 7 classes at every reported checkpoint.
- Model card completed and versioned alongside every checkpoint proposed for review.
- Dashboard successfully used end-to-end (upload → prediction → metrics → model card) by ≥3 reviewers outside the build team with a short usability task list.

## 10. Technology Stack
| Layer | Technology | Rationale |
|---|---|---|
| Modeling | PyTorch (or TensorFlow), timm / efficientnet-pytorch | Pretrained EfficientNet/ResNet backbones with a maintained, well-tested implementation. |
| Data & Augmentation | albumentations, pandas | Fast, dermatoscopy-relevant augmentation; pandas for metadata-driven, leakage-safe splitting. |
| Metrics | scikit-learn | Reference precision/recall/F1, confusion matrix, and ROC/PR implementations. |
| Dashboard | Streamlit | Fastest path to an interactive, non-engineer-friendly review tool for a single-model prototype. |
| Experiment Tracking | Config files + checkpoint hashing | Lightweight reproducibility without adding infrastructure for a single-developer MVP. |

## 11. System Architecture (High Level)
- **Data Layer**: HAM10000 dataset stored locally. `pandas` manages metadata for stratified, leakage-safe splits.
- **Model Training Pipeline**: PyTorch-based pipeline using `timm` for backbone initialization, `albumentations` for data augmentation, and scikit-learn for splitting and metrics.
- **Inference Engine**: Trained model wrapped in a prediction function handling preprocessing, TTA (Test-Time Augmentation), and confidence calibration logic.
- **Presentation Layer**: Streamlit dashboard acting as the user interface, facilitating image uploads, clinical history inspection, and displaying calibrated predictions, Grad-CAM overlays, and the model card.

```mermaid
flowchart TD
    subgraph DATA["Data Layer"]
        A["HAM10000 images + metadata"] --> B["Lesion-grouped 5-fold split + inner validation"]
    end

    subgraph TRAIN["Training and Evaluation Pipeline"]
        B --> C["Augmentation + imbalance strategy"]
        C --> D["Fine-tune backbone per fold"]
        D --> E["Select checkpoint on inner validation"]
        E --> F["Fit temperature, thresholds, cutoffs on inner validation"]
        F --> G["Predict held-out fold"]
        G --> H["Pooled out-of-fold metrics"]
        H --> K["Model card + metrics artifacts"]
    end

    subgraph INF["Inference Engine"]
        L["Uploaded image"] --> M["EXIF strip + preprocessing"]
        M --> N["Quality gate (Phase 1.5)"]
        N -->|fail| X["Reject with reason"]
        N -->|pass| O["Serve best fold model (+ TTA in Phase 1.5)"]
        F --> O
        O --> Q["Temperature scaling + per-class thresholds"]
        O --> S["Grad-CAM (Phase 1.5)"]
        Q --> R["Decision: class or inconclusive/refer"]
    end

    subgraph UI["Streamlit Dashboard"]
        R --> T["Prediction + calibrated probabilities"]
        S --> U["Heatmap overlay"]
        X --> W["Rejection notice"]
        K --> V["Metrics tab + Model Card tab"]
    end
```

## 12. Risks & Mitigations
| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| Model collapses onto the majority class (nv) under naive training | High | High | F-03 ablation to select optimal imbalance strategy; high-risk-class recall gated before acceptance. |
| Aggregate accuracy looks strong while high-risk classes are missed | High | High | Per-class recall reported first and always alongside aggregate accuracy, never instead of it. |
| Domain shift: real teledermatology uses smartphone photos, HAM10000 is dermoscopic | High | High | State in vision and model card; no deployment claims; external check on non-dermoscopic images before any pilot. |
| HAM10000 non-commercial license (CC BY-NC) blocks productization | High | High | Treat as research prototype; separate data licensing required before any commercial path. |
| Label noise (mixed histopathology / follow-up / consensus labels) | Medium | Medium | Documented in model card. |
| Non-dermoscopic input gets a confident wrong prediction (no OOD detector) | Medium | High | Dermoscopic-only notice, input validation, low-confidence "inconclusive/refer" flag. OOD detection deferred. |
| Per-class thresholds overfit on tiny validation counts | Medium | Medium | Fit a single recall-focused operating point per fold's validation split. |
| Dataset demographic/device bias limits generalization | Medium | High | Bias and coverage limitations stated explicitly in the model card; tool scoped as screening-support, not diagnostic. |
| Overfitting on a relatively small rare-class sample (115–327 images) | Medium | Medium | Out-of-fold evaluation, augmentation, and monitoring of train/val divergence before accepting a checkpoint. |

## 13. Assumptions & Constraints
### Assumptions
- HAM10000 metadata (lesion_id, dx) is complete and reliable for stratified splitting.
- A single pretrained backbone is sufficient. Default: 224px for ablations; 380px (B3) or native crop for the final run.

### Constraints
- Dashboard serves the best fold model with its own calibration. Reported metrics describe the training procedure; the model card states this explicitly.
- HAM10000 is the sole training and evaluation dataset for this phase.
- HAM10000's license is non-commercial (CC BY-NC); any productization path requires separate data licensing.
- Single GPU (or CPU) development environment — no distributed or multi-GPU training assumed.
- The system is explicitly a research/screening-support prototype, not a certified diagnostic device.
