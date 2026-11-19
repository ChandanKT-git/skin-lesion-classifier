# Phase 3 Gate C implementation and bounded validation

Date: 2026-11-17. Gate B was explicitly approved and Gate C authorized. Implementation and automated validation are complete for the bounded interfaces. Real-data S0–S3 passed for **one MEL detector in outer fold 0**; all-tail real-data S4 integration is **BLOCKED**. Full-dataset validation/training was not performed. Phase 3 awaits human review; no later phase was started.

## Files and interfaces

Created twelve focused modules under `ml/phase3/`: `__init__.py`, `config.py`, `partitions.py`, `transforms.py`, `model.py`, `training.py`, `density.py`, `records.py`, `aid.py`, `sampling.py`, `stages.py`, `run.py`. Tests are consolidated into six focused files: `tests/test_phase3_math.py`, `test_phase3_data.py`, `test_phase3_training.py`, `test_phase3_model.py`, `test_phase3_records.py`, `test_phase3_integration.py`. Added this report and [PHASE3_RUNBOOK.md](PHASE3_RUNBOOK.md); updated README.md and PROJECT_STATUS.md. The approved Gate B plan was preserved.

The modules separate configuration, approved-partition validation, keyed transforms, B4/head, shuffled cycling/training/resume, Gaussian fit/raw scoring, keyed persistence/cache, AID mathematics, downstream ID sampling and stage dispatch. Reused `ml.cache` identity/content-hash/verified-cache functions, `ml.data` training-label/path discovery, and `ml.config` class mapping **without editing them**. No dependencies were installed or changed. SciPy triangular solves use the existing scikit-learn dependency environment. Existing Phase 1/2 source, tests, folds, caches and diagnostics remain intact.

## Scientific implementation

- **Initialization:** explicit torchvision `EfficientNet_B4_Weights.IMAGENET1K_V1` artifact, strictly loaded in full before replacing its ImageNet classifier. Missing, mismatched or incomplete weights fail, with no random fallback.
- **Preprocessing:** original RGB training images, direct PIL bicubic 380×380 resize, /255 and ImageNet mean/std; no masks, backgrounds, lesion crops or scoring augmentation.
- **SSL:** shared jitter and same-image original/normal/scar views with correctly aligned labels 0/1/2 and cross-entropy. Source revision `66c4bf90bf0dcf7f7f8025489138f96b61bb13d0`, source SHA-256 `c17a89a6dc178466b3cf4884289cd4d149ee3f3f492a55c2f3292b963df78bd9`; reference snapshot and metadata are in `runs/phase3/verification/reference/`. Local seeded randomness, shared jitter and valid scar destination coordinates are recorded adaptations. The cited scar code's width/height destination swap was not copied. Scar pixel ranges and nearest-neighbor expanded RGBA rotation remain explicit.
- **Features:** final `features[8]` tensor `(N,1792,12,12)` → adaptive average pooling → `(N,1792)`, before classifier/dropout/head. This is the selected final pooled representation, not a claimed level-7 reproduction. Surrogate head is 1792→512→128→3 with hidden BatchNorm/ReLU.
- **Training selection:** shuffled cycling without replacement within each pass; reshuffle on exhaustion and carry across logical epochs. Presentation keys bind one original to three views. Initialization uses `21+1000*fold+100*canonical_class_index`; order/augmentation use independent stable streams. Augmentation seeds only the CPU generator and preserves CUDA model RNG.
- **Resume:** committed optimizer-attempt boundaries only, with model/optimizer/scheduler/scaler, ordered-membership identity, permutation/cursor/pass/presentation counters, all RNG state and success/attempt/skip/microbatch counters. Incompatible configurations/partitions are rejected. AMP-skipped attempts consume their presentations without incrementing successful updates.
- **Gaussian:** FP32 unaugmented features, independently L2-normalized per image in float64 for both fit and query; full Ledoit-Wolf covariance (`assume_centered=False`, `store_precision=False`, `block_size=1000`). Persist mean, covariance, shrinkage and Cholesky. No PCA, ridge, diagonal fallback or score rescaling.
- **Raw score:** `norm(solve(L, u-mean))`, the square-root Mahalanobis distance on **normalized** features. Larger means more anomalous relative to that class, not greater clinical severity. It is not a distance on unnormalized features.
- **AID:** per-class median and exactly `exp(-abs(raw_score-class_median))`; raw weights and `weight/sum(class_weights)` probabilities are distinct. Invalid/underflowed quantities fail rather than being clipped/floored/rescaled.
- **Sampler:** permitted NV IDs once, head-count replacement draws from each tail using separate probabilities, then seeded shuffle. NV has no detector or fictional score. SSL cycling and downstream AID sampling are separate operations.

These are the human-approved reconstruction choices. Reference [36] is MedIAnomaly, as investigated in Gate A; the target authors' exact detector configuration remains unspecified. Passing software tests does not establish exact scientific fidelity or clinical anomaly validity. The proposed research 20/80 schedule is not the original CutPaste 10/64 B4 schedule. No research epoch or 35-detector sweep ran.

## Checkpoints and data protection

Official initialization URL: `https://download.pytorch.org/models/efficientnet_b4_rwightman-23ab8bcd.pth`.

Full SHA-256: **`23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`**. Downloaded once in explicit S0; subsequently reused from the Phase 3 weights directory. S0 recorded provenance and verified strict loading. Real B4 tests checked pooling/shape, freeze/unfreeze/BN behavior, dtype rejection, strict state loading and round-trip equality.

The two-update MEL checkpoint SHA-256 is **`e5cf6fa77de496291193820dd449ec9610566cc605bbfb28545924f7661e863f`**. S3 required this declared artifact and matching class/fit/configuration identities; it never trained a missing model.

Approved manifest SHA-256 remains **`959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813`**. The reader joins the manifest to training labels, verifies group/lesion/hash fold separation, retains all permitted outer-training rows, and rejects unknown/held-out IDs before image resolution. No fold assignments were rebuilt and no inner holdout was reserved.

For outer fold 0, all eligible outer-training counts are: NV 10,300; MEL 3,618; BCC 2,658; BKL 2,099; AKIEC 694; SCC 503; VASC 202; DF 191; **20,265 total**. Smoke membership is separately identified and cannot represent that full fit set. Official-test usage by Phase 3 was zero; outer-test usage for fitting/statistics/sampling was zero.

`runs/phase3/verification/protected_before.json` and `protected_after.json` verify **515 protected files, zero changes**, including approved fold manifests, validation report and Phase 1/2 code/tests/diagnostic artifacts. Git reports the project as untracked under its containing repository, so byte hashes are the preservation evidence rather than a committed-baseline diff.

## Bounded real-data stages

Current artifacts: `runs/phase3/efficientnet_b4/smoke_fold0_MEL_scale1024/`.

| Stage | Result | Actual scope | Elapsed seconds | Peak reserved GPU GiB |
|---|---|---|---:|---:|
| S0 | PASS | Strict initialization; 0 images, 0 updates | 5.71 | 0.084 |
| S1 | PASS | 2 originals, 6 views, one fine-tuning backward; 0 updates | 29.86 | 2.230 |
| S2 (`S2_verified`) | PASS | 8 unique originals; 32 presentations/96 views; 2 successful updates in 2 attempts, 0 skips | 86.96 | 2.250 |
| S3 | PASS | Same 8 originals; FP32 8×1792 features; full Gaussian; 8 scores; 0 updates | 10.75 | 0.348 |
| S4 (`S4_blocked`) | BLOCKED | Guard invoked with one existing tail artifact; rejected before training/decoding/sampling | — | — |

Hardware: RTX 3050 A Laptop GPU, 4,292,345,856 reported GPU bytes. Final S2 peak allocated GPU memory was 2,284,947,968 bytes; reserved 2,415,919,104 bytes, below the explicit 3,000,000,000-byte cap. S2 process peak CPU working set was 2,152,878,080 bytes. S3 density/scoring/publication portion took 2.91 seconds. Measurements are operational observations, not a full-schedule throughput prediction; CPU peaks include the whole process. Stage elapsed measurements exclude Python startup/prerequisite hashing where outside the stage timer.

Eight MEL IDs were selected lexicographically from permitted outer-training membership: `ISIC_0000002`, `ISIC_0000004`, `ISIC_0000013`, `ISIC_0000022_downsampled`, `ISIC_0000029_downsampled`, `ISIC_0000030_downsampled`, `ISIC_0000046_downsampled`, `ISIC_0000049_downsampled`. First two were used for S1. Selection and NV membership-only IDs are recorded in `runs/phase3/verification/selection.json` and the ID-list JSONs. This is an execution smoke, not a representative all-class scientific audit.

Across development and final real-data execution, S1 ran three zero-update probes on those same two IDs (one failed initial-scale probe, one earlier successful lower-scale probe, one final corrected-source probe): six original presentations/18 views total. S2's sandbox-blocked worker launch decoded no images; its successful run decoded 32 presentations. S3 decoded eight originals once; its verified cache-hit invocation decoded none. Thus Phase 3 model operations used **eight unique real images, 46 image-decoding/presentation events including retries, and exactly two successful optimizer updates total**. This excludes synthetic model/test fixtures and metadata/hash-only regression reads. Final scientific artifacts are one eight-row score CSV, one 8×1792 feature array, one density state, the declared trained checkpoint plus two committed-attempt snapshots, and membership/configuration/provenance reports; no real weight table or sampled epoch exists.

S3 shrinkage was **0.5126939051154155**; minimum Cholesky diagonal **0.01066915108742965**; all eight raw scores were finite, range **3.773847762589904–3.782946887887315**. Scores were persisted and reloaded with exact raw-value preservation. A repeat S3 command returned `verified_cache_hit=true`, without repeated model inference. No real AID weight table or all-class sampled epoch was published: six additional tail artifacts are absent. Synthetic seven-tail artifact integration tests generated and verified medians, raw weights, probabilities and sampler outputs; they are not real detector evidence.

## Tests and commands

Final complete suite, against frozen source:

```powershell
$env:ISIC_ROOT = (Resolve-Path data/raw/isic2019).Path
$env:PYTHONPATH = (Resolve-Path runs/phase2_preprocessing_comparison/dependencies).Path
$env:PHASE3_B4_INITIALIZATION = 'runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth'
$env:PHASE3_S0 = 'runs/phase3/efficientnet_b4/smoke_fold0_MEL_scale1024/S0'
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase3/verification/final_full_unrestricted --junitxml=runs/phase3/verification/final_full.xml
```

**104 passed, 0 failed, 0 skipped, 16 warnings, 289.21 seconds.** This includes **46 new Phase 3 tests**, 12 existing data/Phase 1 tests (including the real ISIC counts/groups test), and 33 Phase 2/cache/audit/comparison tests. The existing tiny later-workflow regression fixture ran only as an unchanged test fixture, not a production later-phase job. Evidence: `final_full.xml`, `regressions.json`, `results.json` under `runs/phase3/verification/`.

Focused commands also executed:

```powershell
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_phase3_math.py tests/test_phase3_data.py tests/test_phase3_records.py --basetemp runs/phase3/verification/pytest_focused --junitxml=runs/phase3/verification/focused.xml
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_phase3_training.py --basetemp runs/phase3/verification/training_unrestricted --junitxml=runs/phase3/verification/training.xml
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_phase3_integration.py tests/test_phase3_training.py --basetemp runs/phase3/verification/integration_unrestricted --junitxml=runs/phase3/verification/integration.xml
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_phase3_model.py --basetemp runs/phase3/verification/model_unrestricted --junitxml=runs/phase3/verification/model.xml
.venv/Scripts/python.exe -m pytest -q -ra -p no:cacheprovider tests/test_phase3_data.py::test_worker_count_independence tests/test_phase3_data.py::test_view_alignment_and_rng_isolation --basetemp runs/phase3/verification/replay_final_unrestricted --junitxml=runs/phase3/verification/replay.xml
```

Those observed results were respectively **38**, **3**, **4**, **3**, and **2** passing tests, with no skips/failures on their successful invocations. Model tests used the S0 environment above (earlier focused run pointed to the preceding verified S0 artifact). All current tests were subsequently included in the final 104-pass suite.

Quality commands:

```powershell
.venv/Scripts/python.exe -m ruff check ml tests
.venv/Scripts/python.exe -m mypy ml
.venv/Scripts/python.exe -m ruff format --check ml/phase3 tests/test_phase3_data.py tests/test_phase3_math.py tests/test_phase3_model.py tests/test_phase3_training.py tests/test_phase3_records.py tests/test_phase3_integration.py
```

Results: Ruff clean; mypy clean across **30 source files**; **18 new files** already formatted. Formatting/fixes were applied only to new Phase 3 files. No existing code was reformatted.

Exact stage command arguments are documented in the runbook. The last S3 command was repeated unchanged and verified a cache hit. The real S4 guard command was:

```powershell
.venv/Scripts/python.exe -m ml.phase3.run S4 --config runs/phase3/verification/bounded_config.json --s3 runs/phase3/efficientnet_b4/smoke_fold0_MEL_scale1024/S3 --out runs/phase3/efficientnet_b4/smoke_fold0_MEL_scale1024/S4_blocked --fold 0 --ids runs/phase3/verification/nv8.json --manifest-sha256 959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813 --device cpu --seconds 600
```

It returned exit status 1 with the explicit seven-artifact prerequisite error. The integration scope is BLOCKED, not a claimed successful real sampler run. No missing detector was created.

## Warnings, corrected failures and limitations

The 16 final-suite warnings were 14 existing TorchScript deprecations and two existing tiny diffusion-fixture warnings (read-only NumPy conversion and tensor-to-scalar conversion). Their protected source was not changed.

The first S0 network attempt and some pytest temporary-file operations were blocked by the sandbox; successful retries used approved unrestricted execution. S2's first launch was blocked creating DataLoader worker pipes, **before decoding/training/optimizer updates**; retry used the same two-worker configuration outside the sandbox and wrote `S2_verified`. Failed artifacts remain preserved.

The initial default-scale (65536) S1 failed its finite-loss/gradient check. It did not authorize training. A separately recorded config selected initial GradScaler scale **1024**; subsequent probes passed, without a backbone/resolution/batch/scientific-method change. During implementation review, class/fold seeds were aligned with the approved formula, CPU augmentation was isolated from CUDA RNG, and actual device identity was added to cache/probe validation. Final S0/S1 reports were regenerated after these corrections and before any updates. Earlier successful zero-update reports are preserved in Phase 3 cache history.

An earlier complete suite overlapped source edits and produced a worker-count replay failure because spawned workers loaded a different source revision. This was a validation sequencing mistake, not accepted evidence. The source was frozen; both focused replay checks and the final complete suite passed afterward.

No full training schedule, all-fold scoring, full-dataset score/weight coverage or real all-tail sampler integration was performed. Two updates cannot establish convergence or anomaly quality. The normalized-feature GDE, head, augmentation geometry, schedule, BatchNorm/precision policy and sampling interpretation remain documented reconstruction assumptions. Wall-time checks are cooperative between bounded operations, not asynchronous kernel preemption. No clinical accuracy, target-paper exactness or later classifier result is claimed.

## Acceptance evidence and stop

| Criterion | Status | Evidence |
|---|---|---|
| Fixed B4/380px/1792 endpoint and strict initialization | PASS | S0, real B4 tests, S1/S3 shapes |
| CutPaste alignment, stable cycling, worker/RNG isolation | PASS | New data tests, focused replay, final suite |
| Skipped-attempt consumption and committed resume | PASS | Trainer fault-injection and exact resumed-state tests |
| L2 representation, Gaussian SPD/Cholesky/raw distances | PASS | Numerical tests and real S3 1792-dimensional fit |
| Exact AID, invalid/underflow handling, raw/probability separation | PASS | Mathematical fixtures, authoritative-array/CSV tests |
| Downstream policy, class counts, replacement and alignment | PASS (synthetic) | Seven-tail artifact integration and sampler tests |
| Real all-tail AID/sampler integration | BLOCKED | Six S3 tail artifacts missing; separate authorization needed for more detectors |
| Fold isolation and protected data/artifacts | PASS | Manifest validation, forbidden-ID tests, 515 unchanged hashes |
| Cache invalidation/legacy preservation and actual reuse | PASS | Cache tests plus real S3 verified hit |
| Complete suite, regressions, Ruff/mypy/formatting | PASS | 104-pass XML and quality results above |
| Full research training/dataset validation | BLOCKED / not performed | Outside bounded authorization |
| Scientific equivalence/clinical validity | NOT ESTABLISHED | Explicit reconstruction; operational smoke only |

Recommendation: ready for **human implementation review with the S4 blocker explicitly retained**, not complete all-class Phase 3 real-data acceptance. Stop here. No Phase 4 or expanded training is authorized or started.
