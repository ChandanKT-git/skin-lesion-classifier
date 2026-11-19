<<<<<<< HEAD
# Long-tail skin-lesion synthetic augmentation: reproduction

Current handover: Phase 1 is approved; Phase 2 is conditionally approved and closed with clinical segmentation quality unestablished. Approved Phase 3 Gate C is implemented in `ml/phase3/`: CutPaste-3Way, **EfficientNet-B4**, 1,792-dimensional pooled/per-image L2-normalized features, Gaussian density, raw square-root Mahalanobis scores and exact AID weights. **104 tests passed**; bounded real-data S0–S3 passed on eight MEL fit images with two optimizer updates. All-tail real S4 is blocked by six missing tail artifacts; no full training sweep ran. See the [Gate C evidence report](docs/PHASE3_GATE_C_REPORT.md), [independent stage runbook](docs/PHASE3_RUNBOOK.md) and [approved Gate B plan](docs/PHASE3_GATE_B_PLAN.md). This is an explicitly approved reconstruction, not an exact recovery of the unspecified target detector. Existing legacy anomaly code and Phase 1/2 artifacts remain unchanged. Phase 3 awaits human review; Phase 4 and later phases remain unauthorized.

This repo reproduces Jiang, Subedar & Tickoo, *Synthetic Data Generation for Long-Tail Medical Image Classification: A Case Study in Skin Lesions* (arXiv 2605.03221; the PDF is in this folder). The pipeline has five stages:

1. MedSAM lesion masks give white-filled backgrounds.
2. A class-conditioned 9-channel inpainting latent diffusion model is fine-tuned with Eq. 4 anomaly-weighted oversampling.
3. Balanced synthetic generation produces `max(0, |c1|-|cj|)` images per class.
4. Per-class OOD filtering keeps a fraction γ of the synthetic images.
5. A classifier is trained on real plus filtered synthetic data.

**No full research or classifier results have been produced.** Phase 3 has only the bounded two-update/eight-image operational smoke described above. Downloaded ISIC2019 source archives and CSVs are kept under `data/raw/isic2019/incoming/`; validation reports and fold manifests are written under `data/processed/isic2019/`.

## Setup
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows; use bin/activate on Linux
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
Place the six official training/test image archives and CSV files from https://challenge.isic-archive.com/data/#2019 in `data/raw/isic2019/incoming/`. Then validate the original archives and extract images into separate partitions:
```
python -m ml.data --data_root data/raw/isic2019 --report_dir data/processed/isic2019 --check_images
python -m ml.data --data_root data/raw/isic2019 --report_dir data/processed/isic2019 --extract
```
The original downloads remain untouched. Extracted images are stored in `data/raw/isic2019/train/images/` and `data/raw/isic2019/test/images/`; the official test partition is never loaded by the training-data loader. The training loader requires the paper's counts (NV 12875, MEL 4522, BCC 3323, BKL 2624, AK 867, SCC 628, VASC 253, DF 239). The validation report calls out missing metadata and lesion IDs rather than dropping their images. Five deterministic folds group images by connected components of shared non-missing lesion IDs and exact image-file SHA-256 hashes. Components are assigned intact while balancing class counts and fold sizes; images with missing lesion IDs and no duplicate relation remain singleton groups. Split seed 21 is fixed independently of model performance or test results.

## Run
```bash
# tests + lint (CPU, no downloads; includes an end-to-end smoke run on a tiny fixture)
pytest -q && ruff check ml tests && mypy ml
ISIC_ROOT=<ISIC_ROOT> pytest -q tests/test_data.py      # real-data count + lesion-overlap checks

# quick benchmark-sized run of fold 0 (caps synthetic images per class)
python -m ml.run_fold --data_root <ISIC_ROOT> --out runs --folds 0 --max_syn_per_class 200

# paper-scale fold 0, then the remaining folds
python -m ml.run_fold --data_root <ISIC_ROOT> --out runs --folds 0
python -m ml.run_fold --data_root <ISIC_ROOT> --out runs --folds 1 2 3 4
python -m ml.report --out runs                          # writes runs/report.md
```
Every `Config` field is a CLI flag (see `python -m ml.run_fold -h`). Image and mask stages use versioned content identities and verify output hashes before reuse. Source image bytes/order, consumed pixels, exact MedSAM checkpoint/config files, implementation, configuration and runtime dependencies are fingerprinted. Unverified legacy or stale outputs are moved into `cache_history/` before rebuilding; nothing is silently trusted or deleted. Checkpoint files are hashed once per preparation request and that fingerprint is shared across batches; new requests rehash content rather than trust timestamps. Dependent stage keys incorporate the upstream identities. Fine-tuning resumes from its checkpoint (saved every 500 steps), and generation resumes from the last finished batch.

Outputs per fold are written to `runs/fold{k}/`:
- `weights_*`: Eq. 4 weights.
- `diff_*`: LoRA + θ_c checkpoint, plus loss, VRAM and parameter counts.
- `gen_*`: `syn.npy` (the γ=1 set, generated once), anomaly scores, and `syn_grid.png`.
- `cls_*/results.json`: per-γ val/test predictions and metrics, the selected γ, and FID/KID.

The mask sample grid is `runs/global/masks_grid.png`; its validated binary-mask coverage summary is `runs/global/mask_validation.json`.

The original Phase 2 grid covers eight real training images. The broader follow-up audit is in `runs/phase2_audit_seed21/`: 56 images (seven per class), per-class labelled original/mask/background sheets, selected IDs, topology diagnostics, and `VISUAL_REVIEW.md`. Neither run segments the full dataset. Reproduce the bounded audit with:

```powershell
$env:HF_HUB_OFFLINE = '1'  # use the already downloaded checkpoint
.venv/Scripts/python.exe -m ml.audit_segmentation --out runs/phase2_audit_seed21 --seed 21
```

Selection uses 64 seeded candidates per class, five appearance-proxy extremes and two random examples per class; these proxies are not clinical lesion labels. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for validation evidence and the proposed preprocessing/parity investigation. No normalization, prompt, threshold or other scientific-method change was adopted. The latest handover conditionally closes Phase 2 with its scientific limitation retained; its production code/caches are preserved during the gated Phase 3 investigation.

## Layout
| file | paper |
|---|---|
| `ml/config.py` | all constants; every value the paper does not give is tagged `UNSPECIFIED IN PAPER` |
| `ml/data.py` | §3 dataset and 5-fold CV (grouped), validation split, uint8 caches, stage markers |
| `ml/segmentation.py` | §1, Figs. 1–2: MedSAM loading/inference and Otsu box prompts (prompt rule is an assumption) |
| `ml/masks.py`, `ml/background.py` | binary mask postprocessing/validation/statistics; white-filled background extraction and preview grids |
| `ml/diffusion.py` | §2.3.1 / Fig. 3 / Eq. 3 model and loss; §2.3.2 Eq. 4 sampler; fine-tuning; DDIM sampling |
| `ml/anomaly.py` | §2.3.2 / §2.2 anomaly scores, Eq. 4 weights, γ filtering; shared frozen DINOv2 features |
| `ml/generate.py` | §2.2 synthetic counts and generation |
| `ml/classifier.py` | §3 classifier (DINOv2, see deviations) |
| `ml/metrics.py` | ISIC2019 metrics, paired bootstrap, FID/KID |
| `ml/run_fold.py`, `ml/report.py` | orchestration; Tables 1–2-style output, Fig. 5-style γ ablation, bootstrap verdicts |

## Deviations from the paper
- **A. Grouped folds.** The primary split uses connected components of non-missing `lesion_id` and exact image-file SHA-256 matches, with group integrity as a hard constraint and class/fold-size balance as the assignment objective. This prevents known lesion and exact-duplicate leakage; it differs from the paper's stated equal, class-proportional folds, which do not specify grouping. Missing lesion IDs without exact duplicates remain image-specific singletons, so unknown lesion relationships cannot be ruled out.
- **B. Validation split.** A grouped, stratified ~10% validation set is carved from the 4 training folds. The diffusion model, anomaly detectors and classifier are fit only on the remaining training portion. Validation selects γ (among γ>0) and the classifier's best epoch. The test fold is never used for selection.
- **D. Noise on the background latent.** Paper-literal by default (`--noise_background`): z_d is noised at the same t, but with noise **independent** of ε. With a shared ε, z_xt − z_dt = √ᾱ(z_x − z_d) would expose the clean target. At sampling, z_d is re-noised at every step. Standard SD inpainting keeps z_d clean (`--no-noise_background`).
- **E. LoRA and resolution.** On the 4 GB GPU, the UNet is LoRA-tuned (r=16 on q/k/v/out) while θ_c is trained fully. Images are generated at 256 px. Full fine-tuning does not fit in 4 GB.
- **External pretraining.** UNet and VAE come from `stable-diffusion-v1-5/stable-diffusion-inpainting` (CreativeML OpenRAIL-M). Its `conv_in` channels are permuted once from SD's `[z, mask, masked]` order to the paper's `[z_xt, z_dt, b*]`.
- **Classifier.** DINOv2-S/14 (`facebook/dinov2-small`) + linear head, fully fine-tuned with plain cross-entropy and no augmentation, at your request. The paper uses Gessert et al.'s single EfficientNet.
- **Anomaly detector.** This is a stand-in for MedIAnomaly (Cai et al. 2025). The density stage matches their `ssl/two_stage/density.py` (`GaussianDensityTorch`): L2-normalised embeddings, then a Ledoit-Wolf Gaussian, scored by Mahalanobis distance. The embeddings come from frozen self-supervised DINOv2 rather than a per-class CutPaste-trained ResNet18. One detector is fitted per class on real training images.
- **Generation interpretation (Fig. 4).** Each synthetic image uses a same-class real training background, cycled with new seeds. The decoded image is composited back onto the background outside the mask.
- **Eq. 4 oversampling.** Implemented with `numpy` weighted sampling with replacement, which has the same semantics as `WeightedRandomSampler`, giving exactly |c1| draws per tail class per epoch. Head-class images appear once each per epoch.
- **FID/KID.** Computed on train real images vs synthetic images per tail class, at γ=1 and the selected γ. Real sample counts are small for DF and VASC, so FID is strongly biased there. KID `subset_size = min(n_real, n_fake, 1000)`.

## UNSPECIFIED IN PAPER: defaults chosen
| constant | value | why |
|---|---|---|
| base diffusion checkpoint | SD-1.5 inpainting | public, 9-channel `conv_in` (verified `in_channels == 9`) |
| `gen_res` | 256 | 4 GB VRAM; 32×32 latents |
| `sam_batch_size` | 2 | MedSAM inference batch sized for the documented 4 GB GPU |
| image resize | direct square bicubic | keeps the full field of view |
| `diff_lr` / `diff_steps` / `diff_batch` | 1e-4 / 20000 / 8 | common LoRA settings; ~3.7 h per fold measured |
| `lora_rank` | 16 | standard |
| sampler / `sample_steps` | DDIM / 50, no CFG | paper mentions no guidance |
| θ_c (`class_hidden`, `class_tokens`) | one-hot → 512 → SiLU → 1×768 | "simple fully connected" |
| b → b* | adaptive max-pool | b* covers every lesion pixel |
| MedSAM prompt | box around Otsu-dark pixels in the central crop; falls back to the crop box | [35] names MedSAM but the paper does not specify prompts; this is a recorded project assumption |
| MedIAnomaly method | two-stage Gaussian density (above) | cheapest faithful variant |
| `anomaly_norm` (Eq. 4) | scores ÷ per-class std | raw Mahalanobis scale makes `exp(-|·|)` degenerate |
| headline γ | selected per fold by validation BMA among {0.2, …, 1.0} | the paper picks γ without a validation split |
| classifier | DINOv2-S, 224 px, CE, AdamW 2e-5, cosine, 15 epochs, batch 32, best-val-BMA epoch | user-requested backbone |
| specificity / F1 averaging | macro one-vs-rest | BMA = macro sensitivity, consistent with Table 1 |

## Measured on this machine (RTX 3050 Laptop, 4 GB; random inputs)
| stage | measured | peak VRAM |
|---|---|---|
| MedSAM ViT-B (93.7M params), batch 2 | 4.28 img/s | 2.0 GB |
| VAE encode (bf16, batch 4) | 17.9 img/s | 0.83 GB |
| diffusion fine-tune, batch 8, 256 px, grad-ckpt, LoRA | 0.663 s/step | 2.19 GB |
| UNet 862.7M params; trainable LoRA 3.19M + θ_c 0.40M | | |
| DDIM-50 sampling, batch 8 / 16 | 0.892 / 0.904 img/s | 2.08 / 2.22 GB |
| VAE decode (bf16, chunks of 2) | 10.4 img/s | 2.39 GB |
| DINOv2-S classifier train (22.1M params), batch 32 | 132.8 img/s | 2.02 GB |

These ETAs are extrapolated from the measured rates. Synthetic count per fold is ~55.9k, based on train-portion counts ≈ 72% of each class.
- **Global stages** (masks + latents, once): ~2.4 h.
- **Per fold:** fine-tune ~3.7 h, generation ~19 h, classifiers for 6 γ × 15 epochs ~8.7 h, so **~31 h**.
- **All 5 folds: ~6.6 days of GPU time.**

Use `--max_syn_per_class` and/or `--sample_steps 25` for shorter runs, but those depart from paper scale.
=======
# Skin Lesion Classifier

Research prototype for 7-class HAM10000 dermoscopy classification using pretrained DINOv2 (`dinov2_vits14`) plus a linear head. **Not a diagnostic device.**

This repo currently contains the **directory scaffold** from the Software Design Document (reconciled with the PRD). Training and inference logic is still stubbed.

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

HAM10000 is used only by the **offline training pipeline** (`scripts/train.py`). The Streamlit app loads a **trained model bundle** from `artifacts/bundles/` and does not read the HAM10000 folders at inference time.

## License note

HAM10000 is **CC BY-NC**. This project is a research prototype; commercial use needs a separate data license.
>>>>>>> origin/main
