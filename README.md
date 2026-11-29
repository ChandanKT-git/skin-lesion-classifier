# Skin Lesion Classifier

Research prototype for 7-class HAM10000 dermoscopy classification using pretrained DINOv2 (`dinov2_vits14`) plus a linear head. **Not a diagnostic device.**

The repository includes the DINOv2 training and inference pipeline, calibrated triage policy, pooled cross-validation evaluation artifacts, model card, consent-based SQLite case history, and a Streamlit research dashboard. It is **not a certified diagnostic device**.

## Launch the dashboard

From the repository root, install the dependencies from `requirements.txt` and run:

```powershell
python scripts/run_app.py
```

The dashboard loads the deployment bundle from `artifacts/baseline/bundles/`, reads evaluation artifacts from `artifacts/baseline/reports/`, and uses `configs/config.yaml` for quality-gate, authentication, and persistence settings. If the bundle or optional reports are missing, the affected workflows show an explanatory state.

## Next.js application

The Next.js App Router frontend in `frontend/` provides the public site, authentication entry, and native workspace. The Python FastAPI adapter reuses the existing authentication, inference, and SQLite persistence services. Keep both processes running in separate terminals (Node.js 20.9 or newer):

```powershell
python scripts/run_api.py
```

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:3000`. See `docs/NEXTJS_MIGRATION.md` for API configuration, feature mapping, deployment constraints, and verification commands. Streamlit remains available with `python scripts/run_app.py`.

## Dual Personas & Authentication

On launch, the dashboard presents an authentication gate supporting:
- **1-Click Demo Personas:** **Enter as Demo Doctor** (`demo_doctor`) and **Enter as Demo ML Reviewer** (`demo_reviewer`) for instant evaluation.
- **Standard Accounts:** Username/password sign-in and self-registration backed by salted PBKDF2-HMAC-SHA256 password hashes (`users` table) and revocable 7-day browser session cookies (`user_sessions` table).
- **Role-Scoped Workflows:**
  - **Doctor (`doctor`):** `Upload & Triage` (clinical summary, independent high-risk alerts, plain-language takeaway, optional clinical note on save), `My Case History` (scoped strictly to the signed-in doctor's saved cases), `Model Evidence` (high-risk sensitivity summary), and `Model Card`.
  - **ML Reviewer (`ml_reviewer`):** `Inference Lab` (Laplacian blur telemetry, `DecisionPolicy.explain()` threshold trace, full 7-class probability distribution, and a *"View as Doctor"* preview toggle), `Review Queue` (cross-case filterable audit queue, append-only ground-truth/failure-mode adjudication, and CSV export), `Metrics & Audit` (full OOF confusion matrix, ROC/PR curves, calibration, review analytics, and access log), and `Model Card`.

Full architecture, permission matrix, and migration details: `docs/auth_and_roles.md`.

## Where to put HAM10000

Load the dataset **locally** into:

```
data/HAM10000/
  HAM10000_metadata.csv
  images_part1/     ← unzip image part 1 here (~5,000 JPEGs)
  images_part2/     ← unzip image part 2 here (~5,015 JPEGs)
```

`HAM10000Loader` (`src/skin_lesion/data/loader.py`) reads those paths from `configs/config.yaml`:

- `data.metadata_path`: `data/HAM10000/HAM10000_metadata.csv`
- `data.image_dirs`: `data/HAM10000/images_part1` and `data/HAM10000/images_part2`

Download from [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) or [Kaggle HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000). You should end with **10,015** images. Keep files named `{image_id}.jpg`; do **not** reorganize into class folders — grouping uses `lesion_id` in the CSV.

Step-by-step unpack notes: `data/HAM10000/README.md`.

## Directory map (SDD layers)

```
configs/config.yaml              training / inference config
data/HAM10000/                   RAW training dataset (you download this)
data/sanitized_images/           opt-in dashboard history PNGs (not HAM10000)
data/skin_classifier.db          created at runtime (SQLite)
docs/schema.sql                  persistence DDL
src/skin_lesion/
  data/                          HAM10000Loader, GroupedSplitGenerator
  model/                         DINOv2 backbone + preprocessor
  training/                      trainer, checkpoint, temperature, thresholds
  evaluation/                    OOF metrics, model card
  inference/                     quality gate, decision policy, PredictionService
  persistence/                   SQLite DAL, history, private image store
  app/                           Streamlit (Upload, Metrics, Model Card, History)
scripts/train.py                 offline CV training entry point
scripts/evaluate.py
scripts/generate_model_card.py
scripts/run_app.py
artifacts/                       checkpoints, bundles, reports, model cards
tests/                           SDD unit / integrity tests
```

HAM10000 is used only by the **offline training pipeline** (`scripts/train.py`). The Streamlit app loads a **trained model bundle** from `artifacts/baseline/bundles/` (or other model bundles under `artifacts/`) and does not read the HAM10000 folders at inference time.

## License note

HAM10000 is **CC BY-NC**. This project is a research prototype; commercial use needs a separate data license.
