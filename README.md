# DermaAI — Skin Lesion Classifier

Calibrated 7-class dermoscopy triage and model-audit workstation built on **DINOv2 (`dinov2_vits14`)**, **DINOv2-LoRA**, **ConvNeXt-Tiny**, and a **ViT + CNN Late-Fusion Ensemble**, trained with zero-leakage `lesion_id`-grouped 5-fold cross-validation on **HAM10000** (10,015 dermoscopic images).

**Live Demo:** https://dermaai.139.84.144.176.sslip.io/

> **Intended Use:** Research prototype for dermoscopy triage decision support and model interpretability. **Not a certified diagnostic device.**

---

## Interface Overview

| Landing & Research Portal | Doctor Triage Workspace |
| :---: | :---: |
| ![Landing Page](docs/screenshots/01_landing.png) | ![Doctor Workspace](docs/screenshots/03_doctor_workspace.png) |
| *Entry portal with HAM10000 scope, model card link, and quick-start handoff* | *Clinical triage summary, calibrated probabilities, and high-risk escalation* |

| Doctor Grad-CAM Explainability | ML Reviewer Inference Lab |
| :---: | :---: |
| ![Doctor Explainability](docs/screenshots/04_doctor_explainability.png) | ![ML Reviewer Lab](docs/screenshots/05_reviewer_lab.png) |
| *Consensus Grad-CAM overlay with hotspot area and differential focus* | *ViT/CNN branch decomposition, spatial cosine overlap, and QualityGate floors* |

| Metrics & Audit | Model Card |
| :---: | :---: |
| ![Metrics and Audit](docs/screenshots/07_metrics_recall.png) | ![Model Card](docs/screenshots/06_model_card.png) |
| *Pooled 5-fold OOF recall, macro-F1, ECE, and confusion matrix* | *Architecture specification, calibration protocol, and intended-use boundaries* |

---

## Architecture

DermaAI decouples its Python ML/persistence core from two supported web frontends: a **Next.js 16** production web application backed by a **FastAPI** adapter, and a standalone **Streamlit** workstation.

```mermaid
flowchart TD
    Browser["Browser (HTTPS / HTTP)"] --> Proxy["Caddy / Next.js API Proxy"]
    Proxy --> Web["Next.js 16 Web App\nfrontend/"]
    Proxy --> API["FastAPI Adapter\nsrc/skin_lesion/api/main.py"]

    subgraph Gates ["Pre-Inference Safety Gates"]
        direction LR
        QG["QualityGate\nBlur, Size, EXIF Strip"] --> OOD["OOD Domain Gate\nDINOv2-LoRA Cosine ≥ 0.45"]
    end

    API --> QG
    API --> DB[("SQLite v2 WAL\nEXIF-Free Image Store")]

    OOD --> Inf["PredictionService /\nEnsemblePredictionService"]

    subgraph Outputs ["Calibration & Explainability"]
        direction LR
        Cal["Temperature Scaling\nDecisionPolicy"]
        CAM["Multi-Backbone Grad-CAM\nLate Fusion"]
        RAG["Visual RAG\n384-d DINOv2 Index"]
    end

    Inf --> Cal
    Inf --> CAM
    Inf --> RAG
```

---

## Model Tracks & 5-Fold OOF Benchmarks

All metrics are evaluated on the full pooled out-of-fold (OOF) HAM10000 dataset ($N = 10{,}015$) with strict `lesion_id` grouping across folds (see [`docs/model_comparison.md`](docs/model_comparison.md)):

| Model Track | Architecture | Top-1 Acc | Top-2 Acc | Balanced Acc | Macro-F1 | Macro ROC-AUC | Mel–Nevus Confusion |
|---|---|---:|---:|---:|---:|---:|---:|
| **ViT + CNN Ensemble** *(default)* | 0.50 DINOv2-LoRA + 0.50 ConvNeXt-Tiny | **73.30%** | **88.88%** | **72.38%** | **0.6145** | **0.9430** | 13.69% |
| **DINOv2-LoRA** | `dinov2_vits14` + LoRA ($r=8, \alpha=16$) | 70.02% | 88.36% | 69.50% | 0.5786 | 0.9367 | 15.07% |
| **ConvNeXt-Tiny** | `convnext_tiny` (Stage 3 + Head) | 69.28% | 85.78% | 65.13% | 0.5258 | 0.9231 | **12.89%** |
| **DINOv2 Baseline** | Frozen `dinov2_vits14` + Linear Head | 65.52% | 84.50% | 64.65% | 0.5063 | 0.9162 | 17.88% |

---

## Core Capabilities

- **Pre-Inference Quality Gate (`src/skin_lesion/inference/quality_gate.py`):** Validates JPEG/PNG magic bytes, minimum resolution ($\ge 224 \times 224$), EXIF metadata stripping, and Laplacian variance sharpness (rejects $< 20.0$, warns $< 35.0$).
- **OOD Dermoscopy Domain Gate (`src/skin_lesion/inference/ood_gate.py`):** Rejects non-dermoscopic inputs (general photography, objects, animals) prior to classification by measuring top-1 cosine similarity against the 384-d DINOv2-LoRA HAM10000 manifold (`threshold = 0.45`), returning persona-specific guidance in the UI.
- **Calibrated Triage & Independent Risk Escalation (`src/skin_lesion/inference/decision_policy.py`):** Applies post-hoc temperature scaling ($T$) and independent sensitivity thresholds for high-risk classes (`mel`, `bcc`, `akiec`) regardless of top-1 rank, alongside a global inconclusive floor.
- **Multi-Backbone Grad-CAM & Ensemble Saliency (`src/skin_lesion/inference/saliency.py`):**
  - **DINOv2 (`lora` / `baseline`):** $16 \times 16$ last-block patch Grad-CAM blended with LayerNormed patch-token linear-head projection.
  - **ConvNeXt-Tiny:** $7 \times 7$ Stage-3 spatial Grad-CAM.
  - **Ensemble:** Bicubic-upsampled $224 \times 224$ late-fusion consensus heatmap with branch cosine overlap, hotspot IoU, and contrastive switching between the primary predicted class and competing high-risk or rank-#2 classes.
- **Lesion-Deduplicated Visual RAG (`src/skin_lesion/inference/visual_rag.py`):** Sub-millisecond cosine similarity search over L2-normalized 384-d DINOv2-LoRA embeddings (`artifacts/rag/ham10000_rag_index.npz`), strictly deduplicated by `lesion_id` with counterfactual boundary neighbors.
- **Dual-Persona RBAC & Consent-Scoped Persistence (`src/skin_lesion/persistence/`):**
  - Salted PBKDF2-HMAC-SHA256 authentication, revocable HttpOnly browser session cookies (`user_sessions`), and 1-click demo personas (`demo_doctor`, `demo_reviewer`).
  - **Doctor (`doctor`):** `Upload & Triage`, `My Case History` (strictly scoped to own saved cases with append-only clinical notes and 90-day retention), `Model Evidence` summary, and `Model Card`.
  - **ML Reviewer (`ml_reviewer`):** `Inference Lab` (Grad-CAM branch decomposition, `DecisionPolicy.explain()` trace, ViT/CNN divergence telemetry, 4-track live comparison, and *"View as Doctor"* preview), `Review Queue` (cross-case filtering, failure-mode tagging, and CSV export), `Metrics & Audit`, and `Model Card`.

Full role matrix and database schema: [`docs/auth_and_roles.md`](docs/auth_and_roles.md) and [`docs/schema.sql`](docs/schema.sql).

---

## Local Development

### 1. Python Environment & Demo Data
```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python scripts/seed_demo_data.py
```

### 2. Run the Next.js + FastAPI Stack (Recommended)
Start the FastAPI backend on `127.0.0.1:8000`:
```bash
.venv/bin/python scripts/run_api.py
```

In a second terminal, start the Next.js 16 frontend on `http://localhost:3000`:
```bash
cd frontend
npm ci
npm run dev
```

### 3. Run the Standalone Streamlit Dashboard (Alternative)
```bash
.venv/bin/python scripts/run_app.py
```

---

## HAM10000 Dataset Setup (Offline Training & Index Building)

Inference uses pre-trained bundles in `artifacts/*/bundles/` and does not require the full dataset at runtime. For offline 5-fold training (`scripts/train.py`), evaluation (`scripts/evaluate.py`), or rebuilding the Visual RAG index (`scripts/build_rag_index.py`), place HAM10000 in:

```text
data/HAM10000/
├── HAM10000_metadata.csv
├── images_part1/
└── images_part2/
```

Download from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) or [Kaggle HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) (10,015 images total), or run `python scripts/download_ham10000.py`. Keep filenames as `{image_id}.jpg`.

---

## Repository Structure

```text
skin-lesion-classifier/
├── artifacts/
│   ├── baseline/                    # Frozen DINOv2 bundles, reports, and model cards
│   ├── convnext/                    # ConvNeXt-Tiny bundles and OOF reports
│   ├── ensemble/                    # ViT + CNN late-fusion OOF evaluation reports
│   ├── lora/                        # DINOv2-LoRA bundles, reports, and model cards
│   └── rag/                         # ham10000_rag_index.npz (384-d cosine index)
├── configs/                         # Training, ensemble, and inference YAML configs
├── deploy/
│   ├── Caddyfile                    # HTTPS reverse proxy configuration
│   ├── systemd/                     # dermaai-api.service and dermaai-web.service
│   └── vultr_setup.sh               # Automated server bootstrap script
├── docs/
│   ├── auth_and_roles.md            # RBAC role matrix and session security model
│   ├── model_comparison.md          # Pooled 5-fold OOF benchmark comparisons
│   ├── schema.sql                   # SQLite v2 WAL database DDL
│   └── screenshots/                 # Workspace and evaluation UI captures
├── frontend/
│   ├── public/                      # Static assets and bundled Montserrat font
│   └── src/
│       ├── app/                     # Next.js 16 App Router pages and globals.css
│       └── components/              # Workspace, Grad-CAM, Visual RAG, and error UI
├── scripts/
│   ├── build_rag_index.py           # DINOv2-LoRA Visual RAG index builder
│   ├── download_ham10000.py         # Dataset download helper
│   ├── ensemble.py                  # ViT + CNN late-fusion OOF evaluation
│   ├── evaluate.py                  # OOF metrics and lesion-cluster bootstrap CIs
│   ├── export_deployment_assets.py  # Packages ConvNeXt bundle + RAG JPEGs for deploy
│   ├── generate_model_card.py       # Automated model card generator
│   ├── run_api.py                   # FastAPI + Uvicorn launcher
│   ├── run_app.py                   # Streamlit dashboard launcher
│   ├── seed_demo_data.py            # Idempotent demo case and review seeder
│   └── train.py                     # 5-fold lesion-grouped CV training pipeline
├── src/skin_lesion/
│   ├── api/                         # FastAPI REST adapter
│   ├── app/                         # Streamlit pages, auth, and service registry
│   ├── config/                      # YAML config validation and SHA-256 hashing
│   ├── data/                        # HAM10000 loader and lesion-grouped splits
│   ├── evaluation/                  # OOF evaluator and model card generator
│   ├── inference/                   # QualityGate, OOD gate, DecisionPolicy, Grad-CAM, RAG
│   ├── model/                       # DINOv2 (frozen/LoRA), ConvNeXt-Tiny, preprocessor
│   ├── persistence/                 # SQLite v2 WAL DAL, migrations, auth, case history
│   ├── training/                    # 5-fold trainer and temperature calibration
│   └── visualization/               # Saliency and calibration plotting utilities
└── tests/                           # Pytest unit, migration, API, OOD, and AppTest suites
```

---

## Verification

```bash
# Python unit, persistence, OOD gate, API, saliency, and Streamlit AppTest suites
.venv/bin/pytest

# Next.js TypeScript & ESLint verification
cd frontend && npm run lint && npx tsc --noEmit
```

---

## License

HAM10000 is licensed under **CC BY-NC**. This repository is a research prototype; any commercial or clinical deployment requires separate data licensing and regulatory clearance.
