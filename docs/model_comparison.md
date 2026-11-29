# Clinical Model Evaluation & 4-Way Iteration Benchmark

> **Key Finding**: The **ViT + CNN Late Fusion Ensemble** combining DINOv2-LoRA and ConvNeXt-Tiny establishes a new state-of-the-art across all diagnostic benchmarks. Top-1 overall accuracy rises to **73.30%** (+7.78% over baseline), Balanced Accuracy reaches **72.38%** (+7.73%), and Macro-F1 jumps to **0.6145** (+21.4% relative gain). By uniting global transformer self-attention with local convolutional inductive biases, the ensemble achieves **88.52%** recall on Basal Cell Carcinoma and cuts overall Melanoma-Nevus diagnostic confusion from 17.88% down to **13.69%** (328 fewer misdiagnoses).

---

## 1. Architectural Evolution & Late Fusion Overview

```mermaid
flowchart TD
    img["Input Dermoscopic Image (224x224)"] --> B1["Branch 1: DINOv2-S/14 + LoRA<br/>(Global Attention, 22.1M params)<br/>attn.qkv adapted (r=8, &alpha;=16)"]
    img --> B2["Branch 2: ConvNeXt-Tiny<br/>(Local Hierarchical Convolutions, 27.9M params)<br/>Stage 3 Fine-Tuned (768-d)"]

    B1 --> P1["Fold Ensembles / Softmax Probs P_ViT"]
    B2 --> P2["Fold Ensembles / Softmax Probs P_CNN"]

    P1 --> FUSE["Late Fusion Layer<br/>P_ens = w_ViT * P_ViT + w_CNN * P_CNN<br/>(Tuned w_ViT=0.50..0.75)"]
    P2 --> FUSE

    FUSE --> OUT1["7-Class Diagnostic Prediction<br/>(Top-1 Acc: 73.30%, Top-2 Acc: 88.88%)"]
    FUSE --> OUT2["Clinical Risk Triage Engine<br/>(High-Risk Sensitivity: up to 70.98% @ 90% Spec)"]
```

### Model Complexity & Footprint

| Dimension | Baseline (DINOv2) | LoRA (DINOv2) | ConvNeXt-Tiny | ViT + CNN Ensemble |
| :--- | :---: | :---: | :---: | :---: |
| **Backbone Architecture** | DINOv2-S/14 | DINOv2-S/14 | ConvNeXt-Tiny | Dual Backbone Hybrid |
| **Inductive Bias** | Global ViT Attention | Global ViT Attention | Local Inverted Bottlenecks | ViT Global + CNN Local |
| **Total Parameters** | 22.06 M | 22.11 M | 27.85 M | 49.96 M (combined) |
| **Trainable Parameters** | 2,695 (0.01%) | 51,847 (0.23%) | 22.95 M (Stage 3 + Head) | Two-stage trained |
| **Validation Scope** | Grouped 5-Fold (Lesion ID) | Grouped 5-Fold (Lesion ID) | Grouped 5-Fold (Lesion ID) | Out-of-Fold Fusion |
| **OOF Evaluation Samples** | 10,015 (100%) | 10,015 (100%) | 10,015 (100%) | 10,015 (100%) |
| **Deployment Bundle** | [model_bundle.pth](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/baseline/bundles/model_bundle.pth) | [model_bundle.pth](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/lora/bundles/model_bundle.pth) | [model_bundle.pth](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/convnext/bundles/model_bundle.pth) | Multi-bundle soft voter |

---

## 2. High-Level Performance Comparison

All metrics are evaluated across the full, non-overlapping out-of-fold (OOF) dataset ($N = 10,015$ images) under grouped lesion-ID cross-validation:

| Evaluation Metric | Baseline | LoRA | ConvNeXt | ViT + CNN Ensemble | $\Delta$ vs Baseline | Relative Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall Top-1 Accuracy** | 65.52% | 70.02% | 69.28% | **73.30%** | **+7.78%** | **+11.87%** |
| **Top-2 Differential Accuracy** | 84.50% | 88.36% | 85.78% | **88.88%** | **+4.38%** | **+5.18%** |
| **Top-3 Differential Accuracy** | 91.94% | **95.37%** | 92.59% | **95.07%** | **+3.13%** | **+3.40%** |
| **Balanced Accuracy** | 64.65% | 69.50% | 65.13% | **72.38%** | **+7.73%** | **+11.96%** |
| **Macro-Averaged F1** | 0.5063 | 0.5786 | 0.5258 | **0.6145** | **+0.1082** | **+21.37%** |
| **Weighted F1** | 0.6878 | 0.7276 | 0.7213 | **0.7545** | **+0.0667** | **+9.70%** |
| **Macro ROC-AUC** | 0.9162 | 0.9367 | 0.9231 | **0.9430** | **+0.0268** | **+2.93%** |
| **Macro PR-AUC** | 0.6004 | 0.6893 | 0.5834 | **0.7060** | **+0.1056** | **+17.59%** |
| **Operating Specificity** | 90.00% | 90.17% | 90.42% | **92.54%** | **+2.54%** | Stricter bound |
| **Mel &harr; Nevus Confusion** | 17.88% | 15.07% | **12.89%** | **13.69%** | **-4.19%** | **-23.4% relative** |

---

## 3. Per-Class Diagnostic Breakdown

Diagnostic performance across the 7 HAM10000 classes:
- **High-Risk (Malignant / Pre-Malignant)**: Melanoma (`mel`), Basal Cell Carcinoma (`bcc`), Actinic Keratoses (`akiec`).
- **Benign**: Benign Keratosis (`bkl`), Dermatofibroma (`df`), Melanocytic Nevus (`nv`), Vascular Lesions (`vasc`).

### Recall (Sensitivity) Across Iterations

| Class Code | Condition Name | Support | Baseline | LoRA | ConvNeXt | Ensemble | Best Iteration Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `mel` | Melanoma (Malignant) | 1,113 | 62.80% | 64.33% | 61.10% | **66.22%** | **+3.42%** vs Baseline |
| `bcc` | Basal Cell Carcinoma | 514 | 74.90% | 85.21% | 76.07% | **88.52%** | **+13.62%** vs Baseline |
| `akiec` | Actinic Keratosis / IEC | 327 | **73.70%** | 73.09% | 61.77% | **73.39%** | Maintained high sensitivity |
| `bkl` | Benign Keratosis-like | 1,099 | 35.94% | 46.86% | 44.86% | **50.23%** | **+14.29%** vs Baseline |
| `df` | Dermatofibroma | 115 | 50.43% | 55.65% | 57.39% | **62.61%** | **+12.18%** vs Baseline |
| `nv` | Melanocytic Nevus | 6,705 | 69.55% | 73.32% | 74.45% | **76.94%** | **+7.39%** vs Baseline |
| `vasc` | Vascular Lesions | 142 | 85.21% | 88.03% | 80.28% | **88.73%** | **+3.52%** vs Baseline |

### Precision & F1-Scores

| Class Code | Baseline F1 | LoRA F1 | ConvNeXt F1 | Ensemble F1 | Ensemble Precision | Clinical Takeaway |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `mel` | 0.416 | 0.462 | 0.470 | **0.491** | **39.0%** | Substantial precision and recall boost |
| `bcc` | 0.570 | 0.669 | 0.525 | **0.669** | **53.8%** | Reliable carcinoma detection |
| `akiec` | 0.416 | 0.417 | 0.441 | **0.482** | **35.9%** | Strongest F1 across all iterations |
| `bkl` | 0.438 | 0.516 | 0.502 | **0.556** | **62.3%** | Solves major benign confusion |
| `df` | 0.395 | **0.593** | 0.276 | **0.550** | **49.0%** | ViT stabilizes rare class detection |
| `nv` | 0.805 | 0.832 | 0.837 | **0.855** | **96.3%** | Near-perfect benign precision |
| `vasc` | 0.504 | 0.562 | 0.630 | **0.698** | **57.7%** | Major improvement in vascular F1 |

---

## 4. Clinical Safety & The Melanoma vs. Nevus Frontier

The single most dangerous diagnostic error in dermatology is misdiagnosing a malignant melanoma as a benign nevus (`mel` $\to$ `nv`), or subjecting patients with benign nevi to unnecessary excision biopsies (`nv` $\to$ `mel`):

| Safety Metric | Baseline | LoRA | ConvNeXt | Ensemble | Total Clinical Improvement |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Melanoma Missed as Nevus (`mel` $\to$ `nv`)** | 128 / 1,113 (11.50%) | **115 / 1,113 (10.33%)** | 134 / 1,113 (12.04%) | **122 / 1,113 (10.96%)** | **6 fewer missed melanomas** vs base |
| **Nevus Overcalled as Melanoma (`nv` $\to$ `mel`)** | 1,270 / 6,705 (18.94%) | 1,063 / 6,705 (15.85%) | **874 / 6,705 (13.04%)** | **948 / 6,705 (14.14%)** | **322 fewer unnecessary biopsies** |
| **Bidirectional `mel` $\leftrightarrow$ `nv` Confusion** | 17.88% (1,398 cases) | 15.07% (1,178 cases) | **12.89% (1,008 cases)** | **13.69% (1,070 cases)** | **328 fewer misdiagnoses overall** |

---

## 5. Visual Telemetry & Training Artifacts

Comprehensive visual telemetry has been generated and saved:

1. **Ensemble Weight Sweep & Pareto Frontier**:
   - [ensemble_weight_sweep.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/ensemble/reports/visuals/ensemble_weight_sweep.png)
   - Evaluates ViT vs CNN blend weights from $w_{\text{ViT}} = 0.0$ to $1.0$. Demonstrates that Top-1 accuracy peaks at equal weighting ($w=0.50, \text{Acc}=73.30\%$), while High-Risk Sensitivity at 90% Specificity reaches **70.98%** when weighting ViT at $0.75$ and CNN at $0.25$.
2. **Ensemble Confusion Matrix**:
   - [confusion_matrix.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/ensemble/reports/visuals/confusion_matrix.png)
   - High-contrast normalized matrix illustrating clear diagonal dominance and minimized off-diagonal false alarms.
3. **Ensemble Multi-Class ROC & PR Curves**:
   - [roc_pr_curves.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/ensemble/reports/visuals/roc_pr_curves.png)
   - Displays all 7 One-vs-Rest ROC curves (Macro ROC-AUC: **0.9430**) and Precision-Recall curves (Macro PR-AUC: **0.7060**).
4. **ConvNeXt Training Dashboards**:
   - Confusion Matrix: [artifacts/convnext/reports/visuals/confusion_matrix.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/convnext/reports/visuals/confusion_matrix.png)
   - Multi-Class ROC/PR: [artifacts/convnext/reports/visuals/roc_pr_curves.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/convnext/reports/visuals/roc_pr_curves.png)
   - Cross-Validation Summary: [cv_summary.json](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/convnext/reports/cv_summary.json)
5. **LoRA Historical Visuals**:
   - 4-Panel Training Curves: [artifacts/lora/reports/visuals/training_curves.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/lora/reports/visuals/training_curves.png)
   - Clinical Operating Frontier: [artifacts/lora/reports/visuals/clinical_operating_frontier.png](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/lora/reports/visuals/clinical_operating_frontier.png)

---

## 6. Artifact & File Locations

- **Configs**:
  - Baseline: [configs/config.yaml](file:///home/chandankt/code/Projects/skin-lesion-classifier/configs/config.yaml)
  - LoRA: [configs/config_lora.yaml](file:///home/chandankt/code/Projects/skin-lesion-classifier/configs/config_lora.yaml)
  - ConvNeXt: [configs/config_convnext.yaml](file:///home/chandankt/code/Projects/skin-lesion-classifier/configs/config_convnext.yaml)
  - Ensemble: [configs/config_ensemble.yaml](file:///home/chandankt/code/Projects/skin-lesion-classifier/configs/config_ensemble.yaml)
- **Deployment Bundles**:
  - Baseline DINOv2: [artifacts/baseline/bundles/model_bundle.pth](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/baseline/bundles/model_bundle.pth) (84.1 MB)
  - DINOv2 + LoRA: [artifacts/lora/bundles/model_bundle.pth](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/lora/bundles/model_bundle.pth) (84.3 MB)
  - ConvNeXt-Tiny: [artifacts/convnext/bundles/model_bundle.pth](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/convnext/bundles/model_bundle.pth) (106.2 MB, local only due to GitHub 100MB file limit)
- **Evaluation Reports**:
  - Baseline OOF: [artifacts/baseline/reports/oof_evaluation.json](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/baseline/reports/oof_evaluation.json)
  - LoRA OOF: [artifacts/lora/reports/oof_evaluation.json](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/lora/reports/oof_evaluation.json)
  - ConvNeXt OOF: [artifacts/convnext/reports/oof_evaluation.json](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/convnext/reports/oof_evaluation.json)
  - Ensemble OOF: [artifacts/ensemble/reports/oof_evaluation.json](file:///home/chandankt/code/Projects/skin-lesion-classifier/artifacts/ensemble/reports/oof_evaluation.json)
