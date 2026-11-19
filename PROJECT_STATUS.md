# Project status — current handover and historical validation evidence

## Gate F3-G status (2026-11-18)

**Preflight and S0–S3 PASS. S4 FAIL. Gate F3 recovery remains blocked pending human review.** The authorized outside-sandbox CUDA run verified the project CUDA 12.8 environment, strict EfficientNet-B4 initialization, one FP32 batch-one 380 × 380 inference pass and one forward/backward pass with finite gradients and unchanged model state. The cleanup assertion found 18,087,936 bytes still allocated and 44,040,192 reserved. The child and supervisor exited 1, and device-wide usage returned to its 838 MiB baseline after exit. No matching Windows Application Error or historical NVIDIA DLL fault was observed in the query window. All six protected hashes matched before and after. Defer separate F3 recovery authorization. [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md#gate-f3-g--authorized-cuda-execution-and-cleanup-failure)

## Phase 3 recovery responsibilities and current blockers

| Role | Responsibility and authority |
|---|---|
| Codex | Implement authorized changes, collect diagnostic evidence, run resource preflight, and propose remediations. |
| Human researcher | Approve methodology changes and authorize workload execution. |
| Technical reviewer | Independently review evidence and recommend **PASS**, **FAIL**, or **BLOCKED**. |

The technical reviewer’s recommendation does not replace the human researcher’s authorization. The two residual CUDA allocation owners remain **UNKNOWN**; no speculative technical owner is assigned. Gate F3-I is **BLOCKED** because the 8 GiB RAM floor was breached before inference and cleanup. The 256-update run and Phase 4 are **NOT AUTHORIZED**. See the [Gate F3-I report](docs/PHASE3_GATE_F3I_REPORT.md) and [Gate F3-G1 review](docs/PHASE3_GATE_F3G1_REPORT.md).

## Gate F3-K research orchestration engineering (2026-11-18)

**Implementation and CPU-only automated validation: PASS.** Added explicit `Config.research()` opt-in with exact approved-method validation, retained smoke defaults/guards, deterministic planning for 35 independent fold/tail configurations, selected-job-only fresh/resume dispatch, and fail-closed RAM/VRAM/disk preflight using the unchanged 8 GiB and 2 GiB floors. The full suite passed **148 tests, 5 skipped, 16 warnings** with CUDA hidden; Ruff and Mypy passed. No B4/CUDA workload, inference, feasibility run, or B4/CUDA recovery test was run. This implementation result does not establish resource feasibility or B4/CUDA process-kill recovery; those remain unverified. The 256-update run and Phase 4 remain **NOT AUTHORIZED**. See [Gate F3-K report](docs/PHASE3_GATE_F3K_REPORT.md).

Current authoritative handover (2026-11-17): **Phase 1 completed and approved; Phase 2 conditionally approved and closed**, retaining the limitation that clinical segmentation accuracy is not quantitatively established. **Phase 3 Gate B was approved and Gate C explicitly authorized. The isolated CutPaste-3Way/EfficientNet-B4 implementation and automated validation are complete; real-data S0–S3 passed for one bounded MEL detector. The separately authorized bounded fold-0 Gate D1 seven-tail smoke integration and real-data S4 AID/sampler integration passed. Phase 3 remains unapproved pending human review.** Full training/full-dataset validation were not performed. Phase 4 and later phases are not authorized or started. Historical gate notes below are superseded by this handover.

## Verified Phase 3 Gate D1 results

Detailed evidence: [PHASE3_GATE_D1_REPORT.md](docs/PHASE3_GATE_D1_REPORT.md). Exact stage commands, measurements, selected IDs, checkpoint/score hashes, and S4 outputs are recorded under `runs/phase3/verification/gate_d1/` and `runs/phase3/efficientnet_b4/seven_tail_fold0_D1/`. Reused the verified MEL bundle; processed only BCC, BKL, AKIEC, SCC, VASC, and DF, eight permitted IDs each. All six new classes passed bounded S1, S2 (2 updates / 2 attempts), and S3. S4 passed with 56 unique tail scores and 64 sampler positions (8 NV IDs once; tail classes sampled with replacement). The artifact validator reported 546 protected files unchanged. The initial transient VASC S3 RAM preflight failure did not launch a stage; the stage passed after RAM recovered above the unchanged 6 GiB threshold.

Focused tests after the run: **40 passed in 16.17 seconds, no reported warnings** (`tests/test_phase3_math.py`, `test_phase3_data.py`, `test_phase3_records.py`, `test_phase3_integration.py`). No implementation code was changed, so Ruff, Mypy, and the complete suite were not rerun. This remains an operational smoke (48 new unique images, 12 new optimizer updates), not research training or evidence of scientific/clinical validity. Phase 3 awaits human review; Phase 4 was not started.

## Verified Phase 3 Gate C results

Detailed evidence and exact commands: [PHASE3_GATE_C_REPORT.md](docs/PHASE3_GATE_C_REPORT.md). Independent stage commands and interfaces: [PHASE3_RUNBOOK.md](docs/PHASE3_RUNBOOK.md). Created twelve focused `ml/phase3/` modules and six new test files; existing Phase 1/2 functionality was not edited. Content hashes verify **515 protected files unchanged**, including the approved manifest (`959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813`); evidence is under `runs/phase3/verification/`.

Final frozen-source complete suite: **104 passed, 0 failed, 0 skipped, 16 warnings in 289.21 seconds**, including 46 Phase 3 tests, 12 existing Phase 1/data tests (real ISIC check enabled), and 33 Phase 2/cache/audit/comparison tests. Command: `.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase3/verification/final_full_unrestricted --junitxml=runs/phase3/verification/final_full.xml`, with `ISIC_ROOT`, existing isolated experiment dependencies and verified S0 paths set as recorded in the report. Ruff `check ml tests` passed; mypy `ml` passed across 30 source files; formatting checked on 18 new files. Warnings are existing TorchScript deprecations (14) and two unchanged tiny diffusion-regression warnings. A prior suite overlapped source edits and had a worker-version replay failure; it was superseded by focused replay passes and the final frozen-source suite.

Actual bounded artifacts: `runs/phase3/efficientnet_b4/smoke_fold0_MEL_scale1024/`. S0 strictly loaded official ImageNet-V1 B4 weights with full SHA-256 `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e` (zero images/updates). S1 passed one two-original/six-view fine-tuning backward with zero updates. S2 (`S2_verified`) passed exactly **two successful updates in two attempts, zero skips**, on eight permitted fold-0 MEL originals: 32 presentations/96 views, 86.96 seconds, peak GPU reserved **2.25 GiB** under the 3 GB cap. S3 produced **8×1792 FP32 features**, per-image float64 L2/full Ledoit-Wolf/Cholesky scores, eight finite values ranging **3.773847762589904–3.782946887887315**, in 10.75 seconds. Shrinkage was 0.5126939051154155. An identical second S3 invocation verified a cache hit without repeating inference. All selected IDs and full permitted class counts are recorded in `selection.json`.

The initial default-scale S1 failed its finite-loss/gradient check; an explicit, separately fingerprinted GradScaler initial scale of **1024** passed. Earlier zero-update probes were preserved and regenerated after seed/CUDA-RNG/device-identity corrections, before training. Sandbox network/temp/worker-pipe failures were retried with approved unrestricted execution; the blocked first S2 launch performed no updates. No backbone, resolution, representation, density or AID equation was changed to obtain a pass.

S4's real prerequisite guard was explicitly invoked and rejected the single-tail artifact list before sampling/training (nonzero exit; `S4_blocked/failure.json`). Seven-tail **synthetic** artifact integration, raw AID mathematics, underflow rejection, sampler counts/replacement, deterministic ordering/resume, fold exclusion and cache invalidation passed tests. Real all-class weights/sample plans were not fabricated. No additional detector was trained. This reconstruction and two-update smoke do not establish convergence, clinical anomaly quality or the target authors' exact configuration. **Implementation complete; automated validation complete; bounded real-data validation partial (S0–S3 complete, S4 blocked); full-dataset validation not performed; scientific fidelity to the unspecified target configuration remains uncertain.** Stop for human review.

## Historical Gate B and Gate A record

The following planning/investigation notes retain their original state. Their wait-for-authorization statements are superseded only by the bounded Gate C authorization and verified results above.

**Latest Gate B plan:** [PHASE3_GATE_B_PLAN.md](docs/PHASE3_GATE_B_PLAN.md), revised against the [original CutPaste Appendix A.4 and Table 3](https://ar5iv.labs.arxiv.org/html/2104.04015). Original B4 scheduling is distinguished from the unvalidated 20/80 reconstruction. The latter has heuristic provenance, not demonstrated superiority or an original-schedule reproduction claim; all training parameters are configurable. The selected feature is torchvision `features[8]` final 1792-channel tensor → global average pooling → flatten, not an asserted reproduction of the separately reported level-7 representation. Expected shapes are documented from source, not a Gate B forward run.

Research fits now use **all approved manifest rows with `test_fold != k`**, with **no inner holdout**, because the fixed final-checkpoint policy has no validation purpose. Smoke subsets remain explicitly scoped execution tests with parent fit identities. The 100×256×7×5 = **896,000 successful optimizer updates** remain a proposed research configuration, not execution permission. Five independently selected, capped stages cover checkpoint loading, a single forward/backward batch with no optimizer update, a two-update training smoke, feature/Gaussian scoring smoke, and AID/sampler integration. No automatic stage chaining, missing-model training or smoke-to-research promotion is allowed. Expanded smoke requires explicit scope: one fold, at most 64 IDs, 14 successful optimizer updates across seven tails, and 56 scored tail images. Numerical acceptance tests cover covariance SPD, Cholesky correctness, finite raw score direction, AID underflow/invalid values and raw-weight preservation. Missing/failed prerequisites stop dependent work. Exact assumptions, modules, files and artifacts are in the plan.

This Gate B turn changed documentation only. No EfficientNet model or checkpoint was loaded/downloaded, no images were scored, and no training, implementation or validation test was performed. Runtime/memory feasibility remains unmeasured. The proposed 100-epoch recipe is a target configuration for review, not authorization for full training or a 35-detector sweep. Human approval of the complete Gate B plan is required before Gate C; do not substitute another backbone or enter Phase 4.

**Latest investigation:** [Phase 3 Gate A report and conditional Gate B plan](docs/PHASE3_INVESTIGATION.md). The local eight-page target paper identifies reference [36] as Cai et al., *MedIAnomaly*, Medical Image Analysis (2025), 103500. Its accepted preprint and official code were investigated. This is a benchmark with multiple self-supervised detectors, and the target paper does not name the chosen variant, initialization, training configuration or raw score definition. No unsupported substitute has been implemented.

The paper supports original-image inputs x, per-tail-class training, class-specific median weights `exp(-abs(A-median))`, and tail repetition to the head count. The existing frozen-DINOv2/Gaussian code remains a legacy alternative; its default score/std rescaling is incompatible with the newly authoritative raw-score weighting requirement. It was documented, not changed, because Phase 2 imports and fingerprints this shared module/configuration. A future implementation must remain isolated from those closed-phase files and consume the approved outer-fold manifest directly rather than call `make_splits` to reconstruct it.

Gate A's blocker is **method ambiguity, not loss of access to reference [36]**. The publisher full text returned HTTP 403, but the accepted arXiv v4 paper and code were accessible; no separate available supplement resolved the missing selection. Options requiring human review are: obtain the authors' exact configuration; explicitly approve a named cited-code reconstruction such as CutPaste-3Way/ResNet18 plus Torch Gaussian density; or explicitly approve the existing DINOv2 approach as a deviation. No detector choice, sampling assumption or score rescaling was silently approved. The report contains the conditional module/data/config/cache/test plan.

Investigation evidence: `runs/phase3_investigation/local_paper.txt`, original PDF SHA-256 `479b2324a79370aa9d79b58a30de1d9a131ef855a2e2a53549063354c6927878`, and preservation manifests under the same directory. Changes in this turn are documentation/investigation artifacts only. Zero images were scored; no checkpoints, weights or samples were generated; no model training or later-phase work ran. No fresh test/lint/type-check result is claimed because implementation and Gate D were not entered. Phase 3 is **not ready for acceptance**. Stop for the explicit human methodological review required by Gate A.

The broader 56-image Phase 2 audit and cache-integrity work below remain the historical evidence supporting its conditional closure; segmentation-quality concerns remain documented.

## Repository inspection and changes

Inspected README.md, pyproject.toml, requirements.txt, all test modules, ml/config.py, ml/data.py, ml/segmentation.py, ml/masks.py, ml/background.py, shared preprocessing in ml/anomaly.py, and mask caching/diagnostics in ml/run_fold.py. No project AGENTS.md or previous status file was found. Git resolves to the user-profile directory, whose master branch has no commits; `git status --short -- .` reports the entire project as untracked. A historical diff or attribution of pre-existing changes is therefore unavailable. Existing work was preserved.

The current segmentation boundary already copies read-only image memmaps with `torch.tensor(batch)`. There is one authoritative segmentation implementation, one background extractor, one mask postprocessor/statistics implementation, and one shared grid saver. Model loading occurs once per mask stage, with batched inference and bounded mask-statistics scans. No silent exception handlers were found in those modules. Batch size and prompt margin are configuration fields. No broad refactoring was performed.

One concrete defect was reproduced: a rectangular image whose width already equals the model input size bypassed resizing, causing MedSAM to reject `(32,64)` input for its tiny `(64,64)` model. Changed the shared `to_input` resize condition in ml/anomaly.py to compare both spatial dimensions, and parameterized the existing deterministic segmentation test over widths 48 and 64. This only corrects preprocessing; no anomaly model, diffusion architecture, or research methodology was changed.

Added an isolated audit driver at `runs/phase2_verification/verify_real.py` and audit artifacts. Created the previously absent `runs/global/mask_validation.json` and `runs/global/masks_grid.png` from eight real training images. These are explicitly sample diagnostics, not full-dataset segmentation results. No full-dataset segmentation, research training, or synthetic-generation job was launched. The requested existing full test suite includes tiny random-model smoke tests of pre-existing later-stage code.

## Commands and observed results

Commands are PowerShell, from the project root. Use the project virtual environment; bare `python` resolves to a different CPU installation.

1. Initial environment attempt: `python -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase2_verification/pytest_tmp` stopped with three collection errors in 66.53 s because system Python lacked diffusers. No tests passed in that attempt.
2. Baseline complete suite: `.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase2_verification/venv_pytest_tmp` — **33 passed, 1 skipped, 16 warnings, 196.10 s**, before the newly discovered rectangular-input fix. The skip was `test_real_isic_counts_and_groups`, requiring ISIC_ROOT.
3. A sandboxed optional-data attempt using `tests/test_data.py` and `--basetemp runs/phase2_verification/realdata_pytest_tmp` failed with temporary-directory permission errors, including WinError 5 at pytest teardown; it is not counted as successful validation. The approved retry outside the sandbox used `$env:ISIC_ROOT = (Resolve-Path data/raw/isic2019).Path; .venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_data.py --basetemp runs/phase2_verification/realdata_unrestricted_tmp` — **12 passed, 155.86 s**, no skips or pytest warnings reported.
4. After the fix: `.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_segmentation.py tests/test_masks.py --basetemp runs/phase2_verification/affected_tmp` — **10 passed, 49.96 s**, no skips or pytest warnings reported.
5. Final complete suite after the fix, with real-data tests enabled, outside the sandbox: `$env:ISIC_ROOT = (Resolve-Path data/raw/isic2019).Path; .venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase2_verification/final_pytest_tmp` — **35 passed, 0 failed, 0 skipped, 16 warnings in 259.74 s (4:19)**.
6. After the fix: `.venv/Scripts/python.exe -m ruff check ml tests` — **All checks passed**. `.venv/Scripts/python.exe -m mypy ml` — **Success: no issues found in 13 source files**. No additional project-specific quality command is configured in pyproject.toml.
7. After the fix: `.venv/Scripts/python.exe runs/phase2_verification/verify_real.py` — **passed**, 13.10 s measured inside the driver (excluding interpreter/import startup), using Python 3.13.3, torch 2.11.0+cu128 and CUDA. HF_HUB_OFFLINE=1 was set before model loading; the actual cached `wanglab/medsam-vit-base` checkpoint loaded successfully.

## Real images, cache, and diagnostic evidence

`runs/phase2_verification/real_validation.json` records inputs, classes, source/output SHA-256 hashes, timestamps, assertions, and runtime. Images, masks, and the stage marker are isolated under that audit directory. The initial input IDs, in class order NV/MEL/BCC/BKL/AKIEC/SCC/VASC/DF, were ISIC_0000000, ISIC_0000002, ISIC_0024331, ISIC_0010491, ISIC_0024468, ISIC_0024329, ISIC_0024370, ISIC_0024318.

The eight 256×256 RGB images produced binary uint8 masks of shape `(8,256,256)`. Foreground 1/True means lesion. Zero empty and zero full masks were observed. Foreground coverage ranged from 0.03685 to 0.43034, with mean 0.16681. Existing unit tests additionally exercise and report deliberately empty/full masks, binary-value rejection, and shape/dtype validation.

Actual segmentation consumed a read-only image memmap. A mask cache was created, reopened with the production `load_cache`, and reused with the production `stage` mechanism. The second identical stage call did not invoke inference or change the cache hash or modification time. A separate repeated eight-image inference with the same loaded checkpoint/configuration returned exactly identical masks. This establishes repeatability on this machine/configuration, not across hardware or library versions.

Background assertions checked every pixel: all foreground-mask RGB values equal 255, and every non-lesion RGB value exactly equals the input. Unit tests also verify that input images are not mutated. The saved PNG was reopened and all three rows were checked pixel-for-pixel against the source images, binary masks, and expected backgrounds. Source hashes and the PNG hash matched the diagnostic JSON. The grid was also visually inspected. Both global diagnostic artifacts were generated after the final code fix; they were absent at reconnaissance. No production full-dataset cache marker was created for this sample.

## Phase 1 regression protection

The optional real-data test verifies all paper class counts, freshly computes duplicate connections for all 25,331 training images, and checks group, SHA-256, and known-lesion separation in memory. It does not write or rebuild the approved fold files. An additional read-only pandas check of the saved manifest passed: 25,331 unique image rows, five folds, and `groupby(...).test_fold.nunique().max() == 1` for group, sha256, and non-missing lesion_id. The audit driver confirmed official test CSVs contain 8,238 IDs disjoint from training; production path resolution/loaders keep test inputs separate. AK→AKIEC remains unchanged.

Protected file SHA-256 hashes were identical before and after the audit:

- fold_manifest.csv: `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813`
- validation_report.json: `ce4b6d1972dedcd8b34c2a3847aa1bc1923c47183c314f9a3e2850b25a114383`

The historical lesion-only manifest was not modified. Connected-component grouping remains the documented deviation from the paper's image-level split; missing lesion identities remain unknown, and conflicting-label duplicates remain retained and flagged.

## Limitations and scientific assumptions

- Otsu dark-pixel boxes and the central-crop fallback are project assumptions; the paper does not specify them. Resize, threshold, and batching choices remain as documented in README/configuration.
- Scientific segmentation quality is **not quantitatively established**: no reference masks, Dice/IoU assessment, or clinician adjudication were available in this check. Visual review shows fragmented masks and visible lesion portions remaining in several backgrounds. This warrants human scientific review even though polarity, binary validity, and the background formula are correct.
- Eight images provide bounded execution evidence, not full-dataset mask coverage or a performance estimate. No dataset-wide segmentation was performed.
- Production stage markers are configuration-only. They do not fingerprint dataset contents/order, checkpoint contents, or source code, and do not verify cache payload/diagnostic existence on reuse. Editing files in place, changing checkpoint/code, or deleting outputs can yield stale/missing results despite a matching marker. This audit used fresh isolated sample outputs; its extra provenance hash is an audit mechanism, not a production cache fix. Production caches must be invalidated manually after such changes. This existing limitation was documented rather than expanding verification into a general cache redesign.
- The checkpoint is configured by a mutable Hub identifier rather than a pinned revision; the model configuration did not expose a commit hash. The offline cached load is verified, but cross-machine checkpoint identity is not established by a pinned production configuration.
- Both full-suite runs reported 16 warnings: 14 torch.jit.script_method deprecations, a read-only NumPy warning in ml/diffusion.py:80, and a requires-grad-to-scalar warning in ml/diffusion.py:168. These later-stage warnings were not altered during Phase 2 verification. The eight-image segmentation run emitted no read-only-array warning; a torch distributed Windows redirection note appeared during imports.
- No external validation blocker remains for the requested bounded execution checks. Earlier system-Python and sandbox blockers were resolved by using the project environment and the approved retry.

## Acceptance and recommendation

| Criterion | Status | Evidence |
|---|---|---|
| Complete suite after latest changes | PASS | Command 5: 35 passed, no failures/skips |
| Phase 1 regressions | PASS | Commands 3 and 5; saved-manifest leakage assertions and protected hashes |
| Ruff | PASS | Command 6, ml and tests |
| Mypy | PASS | Command 6, 13 source files |
| Actual checkpoint loading | PASS | Command 7, offline cached pretrained MedSAM, CUDA |
| Real-data inference | PASS | Command 7, one real training image from every class |
| Dimensions and binary values | PASS | Command 7, `(8,256,256)` uint8 {0,1}; command 4 validates rectangular inputs |
| True/1 = lesion polarity | PASS | Positive-logit threshold test, extractor tests, inspected grid |
| Empty/full detection and reporting | PASS | Statistics unit test includes both extremes; real sample reports 0/0 |
| White-fill formula | PASS | Commands 4 and 7, all selected pixels equal 255 |
| Non-lesion preservation | PASS | Commands 4 and 7, exact pixel equality |
| Cache creation, loading, reuse | PASS | Command 7, saved/reopened memmaps; callback count, file hash, and mtime unchanged on reuse |
| Current meaningful diagnostics | PASS | Post-fix source/output hashes, saved PNG pixel checks, visual inspection; eight-image scope explicit |
| No duplicate authoritative implementations | PASS | Source audit of segmentation.py, masks.py, background.py and run_fold.py |
| Assumptions and limitations recorded | PASS | README/configuration and this report; Otsu prompts, cache risks, sample scope, scientific limits |

- **Implementation complete:** yes, within existing Phase 2 functionality and documented cache limitations.
- **Automated validation complete:** yes, including the final full suite and static checks.
- **Real-data validation complete:** yes for the requested bounded eight-class smoke check.
- **External validation blocked:** no external blocker for these execution checks.
- **Scientific quality not quantitatively established:** no reference-mask/clinical validation, and qualitative issues are visible. This is not a claim of accurate lesion segmentation.

Recommendation: **ready for human review**, with particular attention to the sample grid and cache limitations before granting Phase 2 approval. Phase 2 remains unapproved; later phases remain unauthorized. Stop here and await explicit human approval.

## Follow-up: broader visual audit and cache integrity — 2026-11-17

### Scope and files

Read this status file, README, configuration, segmentation, mask/background helpers, cache/stage functions, orchestration, and tests before editing. Git still reports the project as untracked beneath the user-profile repository; historical diffs cannot be certified. No data, approved folds, checkpoint weights, or scientific segmentation algorithms were modified. No full-dataset segmentation or research training job ran. The required full suite includes the existing tiny random-model end-to-end smoke test.

New focused modules are `ml/cache.py` (canonical SHA-256 identities, verified stage manifests and bounded array writer), `ml/mask_cache.py` (image/mask dependency orchestration and exact checkpoint resolution), `ml/audit_sampling.py`, `ml/audit_diagnostics.py`, and `ml/audit_segmentation.py`. Existing segment, threshold, prompt, background extraction and grid functions are reused. `run_fold.py` delegates its image/mask caches and shared array writer to these modules; upstream identities propagate to existing downstream cache keys without changing model algorithms. Shared global latent/feature payloads are preserved on invalidation as well. Later-stage checkpoint fingerprinting is outside this Phase 2 change.

`Config` now exposes `medsam_checkpoint` (same default Hub ID, or local directory) and `medsam_revision`. Production inference loads the exact resolved files locally, avoiding a second mutable Hub resolution after fingerprinting. Random tiny test-model initialization is seeded with `cfg.seed` inside a saved/restored CPU RNG context, making its test-checkpoint identity reproducible. Pretrained weights and scientific inference behavior are unchanged.

### A. Selection, artifacts, and observations

Reproducible command, with the existing downloaded checkpoint:

```powershell
$env:HF_HUB_OFFLINE = '1'
.venv/Scripts/python.exe -m ml.audit_segmentation --out runs/phase2_audit_seed21 --seed 21
```

From training data only, seed 21 samples 64 sorted-ID candidates without replacement per class (512 candidates total). Appearance descriptors at 96 px select five distinct extremes per class: small/large Otsu-box-area proxies, dark-pattern irregularity, darkness, and low contrast. Two seeded random remaining candidates per class complete the 56-image sample. These are selection proxies affected by illumination, borders, rulers and hair; they are not clinical lesion measurements or a statistically representative prevalence sample. Inference uses the unchanged existing method at 256 px, seven images in each of NV/MEL/BCC/BKL/AKIEC/SCC/VASC/DF.

Artifacts under `runs/phase2_audit_seed21/`:

- `candidate_images.csv`: all 512 candidate IDs/classes.
- `selected_images.csv`: all 56 selected IDs/classes, selection reasons, and proxy values.
- `NV.png`, `MEL.png`, `BCC.png`, `BKL.png`, `AKIEC.png`, `SCC.png`, `VASC.png`, `DF.png`: seven labelled original/mask/background rows per class; all eight sheets were visually inspected.
- `mask_observations.csv`: per-image coverage, 8-connected components, components with area >=16 px, largest-component fraction, empty/full flags, and actual inference prompt boxes.
- `audit_report.json`, `mask_validation.json`, `.images`, `.masks`: sample statistics, diagnostic hashes and dependency/payload provenance. Cached candidate images are separate from the selected-image cache.
- `VISUAL_REVIEW.md`: per-class qualitative observations, representative IDs, limits, references and proposed correction. The original `runs/global/` eight-image diagnostics were preserved.

Observed: **56 binary uint8 masks, zero empty and zero full**, foreground coverage 0.006302–0.385742 (mean 0.130055). **41/56** contain multiple 8-connected components of at least 16 pixels; this is a topology diagnostic, not an accuracy metric. Background checks pass exactly: lesion-mask pixels become 255; all unmasked RGB pixels are unchanged.

Representative problems include a displaced patch leaving a small dark lesion intact (NV ISIC_0013837_downsampled), peripheral skin/ring selection leaving the pigmented centre (MEL ISIC_0057252 and ISIC_0061131), apparent hair-related holes (MEL ISIC_0061078), scattered islands (AKIEC ISIC_0025953), a side strip leaving a long lesion visible (BKL ISIC_0014605_downsampled), and a patch beside the central dark focus (VASC ISIC_0033230). DF ISIC_0069469 and BCC ISIC_0067464 show broad circular-field selections with possible over-segmentation. Boundary judgments remain qualitative and uncertain without reference masks/clinical reviewers. The observed failure is broader than fragmentation: visible lesion omission and selection of adjacent structures recur across classes.

**Proposed correction, not implemented:** investigate preprocessing/conversion parity first. The current segmenter uses shared ImageNet normalization; [original MedSAM inference](https://github.com/bowang-lab/MedSAM/blob/main/MedSAM_Inference.py) uses resized-image min/max normalization to [0,1]. The [Hub model card](https://huggingface.co/wanglab/medsam-vit-base) links a Transformers demonstration using SamProcessor, so the original-code difference alone does not prove the correct preprocessing for this converted checkpoint or the cause of these failures. Verify checkpoint parity and compare a separate MedSAM-specific [0,1] preprocessing path on the same fixed images/boxes, one factor at a time, before adopting any normalization correction. Separately compare reviewer-supplied tight boxes on conspicuous failures before proposing a reviewed-box fallback. No prompt, interpolation, threshold, normalization, morphology or mask-polarity change was made. Scientific/clinical segmentation accuracy is not quantitatively established.

### B. Cache identity and legacy handling

`ml/cache.py` centralizes canonical sorted JSON identities and streaming content hashing. Versioned image/mask manifests record dependencies and SHA-256 hashes of every required output; a hit requires matching schema/identity, required output names, existence and verified output bytes. Missing/corrupt diagnostics invalidate the stage as do changed masks. Marker publication is atomic and occurs only after a successful build. Failed builds leave no valid completion marker.

Image dependencies include the ordered ID/source-byte hashes, resolution, Pillow version, and preprocessing source. Mask dependencies include the exact consumed array bytes/order/shape/dtype; exact model config and weight-file SHA-256 hashes; margin, batch size, resolution and tiny mode; source hashes for segmentation, mask/background processing, shared normalization, configuration and cache orchestration; Torch/Transformers/NumPy/Pillow versions; device/GPU, CUDA/cuDNN, deterministic settings, TF32 and matmul precision. Thus model input geometry and threshold code are covered, not merely checkpoint name or timestamps.

Actual audit checkpoint fingerprints:

- `config.json`: `930245d4ff7203cc9c10a69dba5a87c251a0be79a8b1448eea7412d4a0ef1432`
- `pytorch_model.bin`: `0ef67838fba16f16c0e308eaf7a3ae6fbf4fe8e13d7a120ca932671ed9c47db0`

Each preparation request resolves/fingerprints those files once and passes that result through all batches. New requests deliberately rehash bytes; there is no unsafe persistent size/mtime memo, so same-size edits with restored mtime invalidate. Input and output verification entails disk reads on cache hits; it avoids inference and is the deliberate integrity cost. Fingerprinting/model loading assumes stable inputs during a single-writer stage, consistent with the existing pipeline; simultaneous writers or externally mutating checkpoints during inference are not supported.

Unverified legacy text markers, malformed manifests, mismatches and damaged/missing payloads are cache misses. Existing markers and available stage outputs are moved, not deleted, into unique `cache_history/<stage>-<uuid>/` directories before rebuilding. This preserves recovery/provenance and prevents stale bytes from being silently accepted. No pre-existing production cache or data was deleted. Archives consume disk space and require a separate, explicitly authorized cleanup policy if desired. Phase 1 manifests are not cache-migration targets.

An actual second audit request ran with `ml.mask_cache.load_medsam` patched to fail if invoked: it passed, selected identical IDs, retained the same mask hash and modification time, and required no model initialization/inference. All eight diagnostic-sheet hashes were checked against the audit report. Unit tests also verify deterministic identities and invalidation for pixels, order, checkpoint/config file contents, margin, batch size, resolution and implementation identity; same-size/restored-mtime changes; source-image changes; legacy archive preservation; corruption, missing outputs, malformed markers; and failed rebuilds.

### Validation evidence and remaining status

Final complete command, with real-data checks enabled, rerun outside the sandbox after WinError 5 denied the sandbox's pytest temporary-directory access:

```powershell
$env:ISIC_ROOT = (Resolve-Path data/raw/isic2019).Path
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase2_followup_complete_unrestricted
```

**54 passed, 0 failed, 0 skipped, 16 warnings in 129.78 s.** The warnings remain the 14 Torch script-method deprecations and the two pre-existing later-stage diffusion smoke warnings described above. Phase 2 segmentation emits no read-only-memmap warning. The complete suite includes all new tests and the optional real-data Phase 1 counts/lesion/duplicate regression test.

Final focused evidence: `.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_cache.py tests/test_mask_cache.py tests/test_audit.py tests/test_segmentation.py tests/test_masks.py --basetemp runs/phase2_followup_targeted_evidence --junitxml=runs/phase2_followup_targeted.xml` — **29 passed in 18.40 s**, no skips or warnings reported.

Quality checks after code changes:

```powershell
.venv/Scripts/python.exe -m ruff check ml tests
.venv/Scripts/python.exe -m mypy ml
```

**Ruff: all checks passed. Mypy: success, 18 source files.** No new package installation was needed. SciPy's existing installed connected-component function is used only for audit topology, not mask processing.

Protected fold-manifest and validation-report SHA-256 hashes still match the values recorded in the original verification. Approved folds, duplicate/lesion leakage protections, official test separation and AK→AKIEC mapping remain intact. No Phase 1 file or dataset image was edited.

Both requested engineering objectives are complete and ready for human review. No external execution blocker remains. **Scientific quality remains unverified and qualitative failures remain visible; proposed corrections await human review. Phase 2 is not approved. Phase 3 has not been started.**

## Controlled preprocessing comparison — 2026-11-17

Completed the requested fixed-prompt comparison using the existing 56-image sample, with no production source/default/cache changes. Experimental modules are under `experiments/`. Full differences, controls, representative images, limitations and reproduction instructions are in `runs/phase2_preprocessing_comparison/REPORT.md`; `INDEX.md` links all 56 native and production-resolution paired visualizations.

**Reference inspection:** [MedSAM_Inference.py](https://github.com/bowang-lab/MedSAM/blob/main/MedSAM_Inference.py) uses cubic skimage resizing, preserved range, anti-aliasing, uint8 conversion and epsilon-protected per-image min/max normalization. Production uses bilinear antialiased float resizing and fixed ImageNet normalization. The reference actually applies sigmoid before bilinear probability resizing, unlike the task summary's stated order. Both primary arms therefore share production postprocessing to isolate input preprocessing; exact-reference postprocessing is measured separately from the same B logits, without another forward pass.

**Controls:** one loaded checkpoint/model, identical saved xyxy prompts, 1024×1024 model inputs, matching A/B output dimensions and batches, eval/no multimask, float16 CUDA autocast, common cutoff, and shared exact background extraction. Native-original comparisons use native dimensions and batch 1; both omit the pipeline's initial 256px resize. The secondary 256px comparison uses the exact prior audit pixels, batch 2, and reproduces **56/56 previous current-condition masks bit-for-bit**. Prompts are frozen from the audit, mapped proportionally to native pixels without integer rounding; no B-specific Otsu boxes are generated. `prompts.json` records audit/native/model coordinates. This isolates the reference input transform as a package, not normalization alone, and does not establish original-framework/float32 checkpoint parity.

Checkpoint hashes match the prior audit: config `930245d4ff7203cc9c10a69dba5a87c251a0be79a8b1448eea7412d4a0ef1432`; weights `0ef67838fba16f16c0e308eaf7a3ae6fbf4fe8e13d7a120ca932671ed9c47db0`. `experiment.json` records input-table/code hashes, settings, dependencies and runtime. Scikit-image 0.26.0 and lazy-loader 0.6 were installed only under the separate experimental directory; production dependencies are unchanged.

**Agreement and geometry, not accuracy:** `image_metrics.csv` contains per-image foreground pixel counts/percentages, 8-connected components (all and >=16 output pixels), largest-component proportion, IoU/Dice agreement, coverage change and empty/full flags. `audit256/image_metrics.csv` provides the matched production-resolution measurements. `class_summary.csv` contains native class means. Each native image directory contains original, both masks/backgrounds, comparison overlay and lossless mask arrays; exact-reference-postprocessing masks are also saved. Means weight images equally; comparisons are paired within resolution.

| Measurement | Native originals | 256px production replay |
|---|---:|---:|
| Mean agreement IoU / Dice | 0.5168 / 0.6356 | 0.4287 / 0.5506 |
| Mean foreground A→B | 15.429%→16.166% | 13.006%→14.131% |
| Mean changed pixels | 9.353% | 10.425% |
| Mean components >=16px, A→B | 17.09→23.93 | 4.41→5.48 |
| B fewer/same/more such components | 15/4/37 images | 13/17/26 images |
| Images with multiple such components, A→B | 52→54 | 41→43 |
| Mean largest-component proportion, A→B | 0.9033→0.8862 | 0.8501→0.8611 |
| Empty/full masks in either arm | 0/0 | 0/0 |

Exact-reference postprocessing alone changed a mean 0.01990% of native pixels (mean IoU to primary B 0.9980) and no 256px masks. This is separate from the much larger input-preprocessing changes.

**Representative visual judgments:** MEL ISIC_0061131 has improved apparent central-region coverage in B at both resolutions; NV ISIC_0025147 has greater apparent lesion omission. AKIEC ISIC_0070484 selects another off-target region, with more apparent surrounding-skin inclusion at 256px. DF ISIC_0060129 and VASC ISIC_0033844 remain relatively similar but leave visible peripheral material. MEL ISIC_0057252 retains its surrounding-ring failure in both arms. These are engineering visual observations, not clinical annotations or accuracy estimates.

Validation used isolated dependencies on PYTHONPATH:

```powershell
$env:PYTHONPATH = (Resolve-Path runs/phase2_preprocessing_comparison/dependencies).Path
$env:HF_HUB_OFFLINE = '1'
.venv/Scripts/python.exe -m experiments.compare_preprocessing
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_preprocessing_comparison.py --basetemp runs/phase2_preprocessing_comparison/focused_tests --junitxml=runs/phase2_preprocessing_comparison/focused_tests.xml
.venv/Scripts/python.exe -m ruff check ml experiments tests
.venv/Scripts/python.exe -m mypy ml experiments
```

Focused tests: **4 passed in 20.08 s**, no skips/warnings, covering agreement conventions, epsilon/constant-image handling, geometry, postprocessing-order isolation, frozen boxes, shared inference and restoration of production functions. Ruff passed; mypy passed over 23 source files. Optional reference-dependent tests skip when the isolated package is absent in ordinary production environments. Dependency installation and focused inference/tests used approved outside-sandbox execution because experimental package/pytest directories were inaccessible in the sandbox. The failed initial sandbox package lookup is not counted as validation. No full suite was required or run for this isolated experiment; the prior 54-pass Phase 2 full-suite result remains recorded separately.

`protected_before.json` and `preservation_check.json` verify **43 protected files unchanged**, covering production source, prior audit, Phase 1 and global diagnostic/cache artifacts. No approved production cache was rebuilt or invalidated, no previous audit was overwritten, and no full-dataset experiment or research training ran.

**Recommendation: no automatic production switch.** Official preprocessing did not consistently reduce fragmentation or eliminate off-target failures. No reference masks or clinical assessment exist; sample selection is deliberately balanced/extreme rather than representative of population prevalence. Retain defaults pending human review. Future work could separate interpolation/normalization factors, verify checkpoint conversion parity, and independently compare current versus reviewed tight prompts on failing cases. No prompt-quality experiment was implemented here. Phase 2 remains unapproved; no Phase 3 work is authorized or started.

## Phase 3 Gate F3 — blocked at preflight

The approved fold manifest and EfficientNet-B4 initialization SHA-256 fingerprints matched. The required `docs/PHASE3_GATE_F2_REPORT.md` was absent, so F3 stopped before CUDA model initialization. No F3 training, interruption, recovery, or numerical comparison was performed. Full-epoch feasibility remains untested. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).

## Phase 3 Gate F3 preflight remediation

The Gate F2 report was reconstructed from the original terminal output and checked against the current source and test collection. Both approved SHA-256 fingerprints matched. The RTX 3050 was visible, disk availability exceeded the checkpoint-store minimum, and the candidate fold-0 MEL stream contained 3,618 verified outer-fit images. Windows GlobalMemoryStatusEx measured 5,934,022,656 bytes of available physical RAM at 08:41:36 local, below the earlier Gate D1 6 GiB pre-stage floor. No model was initialized and no training or checkpoint operations ran. Gate F3 execution awaits explicit authorization. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md#preflight-remediation--2026-11-18).

## Phase 3 Gate F3 execution — blocked by RAM

The initial RAM and disk preflight passed. The control worker then measured 6,363,959,296 bytes (5.93 GiB) of available physical RAM immediately before the research entry point and exited below the required 6 GiB floor. No CUDA model was initialized, no checkpoint was created, and no training, external interruption, or recovery occurred. Both artifact fingerprints matched again. Gate F3 remains blocked and Gate G was not started. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md#authorized-execution--blocked-by-the-final-ram-check).

## Phase 3 Gate F3 reauthorized execution

The RAM and disk preflight passed. The approved EfficientNet-B4 initialized on the RTX 3050, and the Gate F1 store wrote and verified the 75,045,284-byte attempt-zero checkpoint. Windows denied creation of a multiprocessing pipe for the two-worker DataLoader, so the control stopped with zero completed attempts, updates or presentations. No external interruption, fresh-process restoration, continuation or equivalence comparison occurred. Gate F3 failed at control DataLoader startup; full-epoch feasibility remains untested. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).

## Phase 3 Gate F3 outside-sandbox retry

The approved outside-sandbox supervisor passed its RAM and disk snapshot and the two-worker CPU diagnostics. It exited before CUDA initialization because its expected historical log digest contained a transcription error. Independent SHA-256 checks matched the original checkpoint and logs. The harness literal was corrected and verified without relaunching. No model, training worker, new checkpoint or recovery process was started. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).

## Phase 3 Gate F3 final read-only preflight

All six artifact hashes matched, and the original checkpoint and logs remained intact. Gate F1 verified slot zero on CPU against the current static research configuration and provenance. The RAM and disk thresholds passed at the measurement. Both out-of-sandbox DataLoader workers delivered batches, but the diagnostic exited 1 before its final replay confirmation. No CUDA, model, training or recovery was initialized. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).

## Phase 3 Gate F3-D CPU probe diagnostic

The unchanged outside-sandbox CPU probe delivered eight batches from both workers and verified all 48 CutPaste views bit-for-bit, then exited with Windows access violation 0xC0000005. Windows Application Error records tie the original and diagnostic probe PIDs to the same fault offset in nvdxgdmal64.dll_unloaded. The native trigger remains unverified. The protected attempt-zero checkpoint and historical logs retained their hashes. Gate F3 remains blocked. No CUDA initialization, model loading, training or recovery ran. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).

## Phase 3 Gate F3-E CPU native-crash isolation

The unchanged CPU reference passed once. The isolated project-only ordinary iteration reproduced Windows access violation 0xC0000005 in nvdxgdmal64.dll_unloaded at offset 0x83b0. The fault-handler sample showed Python waiting for a batch, and both workers later reported clean exits. Explicit shutdown, a minimal loader, and imports alone each passed once. No underlying trigger or workaround was established. Historical evidence and protected hashes remained unchanged. Gate F3 remains blocked. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).

## Phase 3 Gate F3-F instrumented CPU lifecycle comparison

Both ordinary-iteration runs and both explicit-shutdown runs passed the unchanged two-worker CPU replay assertions and exited 0. The earlier intermittent fault was not reproduced in these four runs. Read-only metadata from three existing Windows minidumps corroborated the repeated native offset 0x83b0 in the unloaded nvdxgdmal64.dll address range. A specific trigger remains unverified, so Gate F3 stays blocked. All 23 protected artifact hashes matched. No CUDA initialization, model loading, training or recovery ran. See [Gate F3 report](docs/PHASE3_GATE_F3_REPORT.md).
