# Model Card — Skin Lesion Classifier v0.1.0

> **Research prototype — not a certified diagnostic device.** Outputs are triage-support signals for dermoscopic images only and must not be used to diagnose, rule out, or delay treatment of any skin condition. A qualified clinician must review every case.

## 1. Model Details & Versioning

| Field | Value |
|---|---|
| Model version | `0.1.0` |
| Architecture | Frozen `dinov2_vits14` (DINOv2 ViT-S/14, 384-dim CLS embedding) + 7-class linear head |
| Input | 224×224 RGB dermoscopy, bicubic resize + center crop, ImageNet normalization |
| Class imbalance strategy | `weighted_ce` |
| Config SHA-256 | `a49351ad17c812a089beccc0095108eb0e3cd78ce65e13a6734967743e1a5408` |
| Deployed bundle fold | Fold 4 |
| Cross-validation | 5 outer folds, `StratifiedGroupKFold` grouped on `lesion_id` |
| Card generated | 2026-11-22 16:41 UTC |

## 2. Intended Use

**Research prototype — not a certified diagnostic device.** Outputs are triage-support signals for dermoscopic images only and must not be used to diagnose, rule out, or delay treatment of any skin condition. A qualified clinician must review every case.

- **Purpose:** research into dermoscopy triage support — ranking 7 HAM10000 lesion classes, flagging high-risk classes (`mel`, `bcc`, `akiec`) independently of the top-1 class, and marking low-confidence cases as *inconclusive* for clinician review.
- **Users:** researchers and clinicians evaluating screening-support workflows under supervision.
- **Inputs:** a single dermoscopic image of one lesion (JPEG/PNG, at least 224×224, passing the blur gate).

## 3. Out-of-Scope Use

- Clinical (non-dermoscopic) close-up photographs and smartphone photos without a dermatoscope.
- Any non-dermoscopic, histopathology, or whole-body images.
- Lesion types outside the 7 HAM10000 classes (e.g. squamous cell carcinoma beyond Bowen's disease, Merkel cell carcinoma, mucosal or nail lesions) — the model will still force one of 7 labels.
- Paediatric populations and anatomical sites under-represented in HAM10000.
- Autonomous diagnosis, treatment decisions, or replacing biopsy.

## 4. Training Data & Representation Gaps

HAM10000 dermoscopy dataset (CC BY-NC 4.0), 10015 images evaluated out-of-fold.

| Class | Description | Images | Share |
|---|---|---:|---:|
| `mel` | Melanoma | 1113 | 11.1% |
| `bcc` | Basal cell carcinoma | 514 | 5.1% |
| `akiec` | Actinic keratosis / intraepithelial carcinoma | 327 | 3.3% |
| `bkl` | Benign keratosis-like lesion | 1099 | 11.0% |
| `df` | Dermatofibroma | 115 | 1.1% |
| `nv` | Melanocytic nevus | 6705 | 66.9% |
| `vasc` | Vascular lesion | 142 | 1.4% |

**Known representation gaps:**

- **Skin tone:** Fitzpatrick skin type is not recorded. Images come mainly from Austrian and Australian clinics and predominantly depict lightly pigmented skin; performance on darker skin tones is unknown and likely worse.
- **Class imbalance:** `nv` dominates; `df` and `vasc` have very few lesions, so their metrics have wide confidence intervals.
- **Demographics & sites:** age, sex and body site are recorded but were not used for training or stratified evaluation; subgroup performance has not been audited.
- **Multiple images per lesion:** splits are grouped by `lesion_id` to prevent leakage, but the effective sample size is the number of lesions, not images.

## 5. Pooled 5-Fold Cross-Validation Results

Metrics pool every image's prediction from the fold in which it was held out (out-of-fold). 95% CIs use a lesion-grouped percentile bootstrap.

| Class | Recall (sensitivity) | 95% CI | Precision | F1 | Support |
|---|---:|---:|---:|---:|---:|
| **`mel`** ⚠️ | 0.643 | 0.608–0.681 | 0.361 | 0.462 | 1113 |
| **`bcc`** ⚠️ | 0.852 | 0.816–0.885 | 0.550 | 0.669 | 514 |
| **`akiec`** ⚠️ | 0.731 | 0.673–0.789 | 0.292 | 0.417 | 327 |
| `bkl` | 0.469 | 0.432–0.507 | 0.575 | 0.516 | 1099 |
| `df` | 0.557 | 0.446–0.667 | 0.634 | 0.593 | 115 |
| `nv` | 0.733 | 0.720–0.747 | 0.961 | 0.832 | 6705 |
| `vasc` | 0.880 | 0.795–0.956 | 0.413 | 0.562 | 142 |

- **Mean high-risk recall** (mel, bcc, akiec): 0.742
- **Macro F1:** 0.579 · **Weighted F1:** 0.728
- **Melanoma ↔ nevus confusion:** 10.3% of melanomas predicted as nevus; 15.9% of nevi predicted as melanoma.
- **High-risk vs. benign at the inner-validation 90%-specificity threshold:** sensitivity 0.692, outer-test specificity 0.902.

**Confusion matrix** (rows = true class, columns = predicted):

| true \ pred | `mel` | `bcc` | `akiec` | `bkl` | `df` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mel` | 716 | 66 | 117 | 70 | 5 | 115 | 24 |
| `bcc` | 13 | 438 | 32 | 15 | 1 | 3 | 12 |
| `akiec` | 23 | 32 | 239 | 20 | 6 | 7 | 0 |
| `bkl` | 160 | 80 | 267 | 515 | 3 | 65 | 9 |
| `df` | 7 | 4 | 27 | 3 | 64 | 5 | 5 |
| `nv` | 1063 | 171 | 137 | 270 | 20 | 4916 | 128 |
| `vasc` | 3 | 5 | 0 | 3 | 2 | 4 | 125 |

## 6. Calibration

Post-hoc temperature scaling: a scalar *T* > 0 fitted per fold by minimizing NLL on the inner validation split (never on the outer test fold).

- **Deployed bundle temperature:** T = 1.4207
- **Per-fold temperatures:** fold 0: 1.4846, fold 1: 1.0741, fold 2: 1.2701, fold 3: 1.3559, fold 4: 1.4207
- **ECE before scaling (pooled OOF, 15 bins):** 0.0776
- **ECE after scaling (pooled OOF, 15 bins):** 0.0230

## 7. Known Biases & Label Noise

- **Ground truth is mixed:** roughly half of HAM10000 lesions are histopathology-confirmed; the rest rely on follow-up, expert consensus, or confocal microscopy. Labels for benign classes (especially `nv` and `bkl`) are noisier than pathology-confirmed malignancies.
- **Acquisition bias:** images come from a small number of clinics and dermatoscopes; colour, lighting, rulers, ink markings, and hair can act as spurious cues.
- **Prevalence shift:** HAM10000 class frequencies do not match primary-care or screening populations, so precision and predictive values will differ in deployment.
- **Closed-set assumption:** every input is assigned one of 7 classes; unfamiliar lesions are not detected as out-of-distribution beyond the low-confidence *inconclusive* flag.

## 8. Pooled CV Performance vs. Deployed Checkpoint

- **Sections 5–6 report the procedure, not the served file.** They pool out-of-fold predictions from 5 separately trained fold models.
- **The served bundle is a single fold model (fold 4).** It was chosen on inner-validation data only: maximize mean high-risk recall subject to mean high-risk specificity ≥ 0.80, ties broken by macro F1. Its own outer-test performance is part of the pooled results but is not reported separately as an unbiased estimate.
- **Deployed fold inner-validation metrics:** high_risk_recall_mean = 0.784, high_risk_specificity_mean = 0.933, macro_f1 = 0.699
- **Deployed decision thresholds:** `mel` ≥ 0.340, `bcc` ≥ 0.380, `akiec` ≥ 0.610; global inconclusive cutoff 0.305.
