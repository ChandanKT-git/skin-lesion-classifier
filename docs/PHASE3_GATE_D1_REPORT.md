# Phase 3 Gate D1: bounded fold-0 seven-tail smoke report

**Result: operational smoke integration passed; Phase 3 remains unapproved.** This was the authorized bounded test only. It does not establish research-quality anomaly scores, detector convergence, clinical validity, or fidelity to an unspecified configuration used by the target authors. Full research training, full-dataset scoring, and Phase 4 were not run.

## Scope and preflight

Reused the verified MEL fold-0 smoke bundle. Processed only BCC, BKL, AKIEC, SCC, VASC, and DF, with eight permitted outer-training IDs per class. NV was membership-only. The approved manifest was read directly and not rebuilt.

| Check | Evidence | Result |
|---|---|---|
| Available physical RAM | Initial preflight: 7,782,334,464 bytes (7.246 GiB); latest restart check: 7.470 GiB. Lowest pre-stage measurement among successful stages: 7.184 GiB. | PASS, all launched stages >=6 GiB |
| Free disk | Initial preflight: 29,160,415,232 bytes (27.16 GiB); after tests and reporting: 24.558 GiB. | PASS, >=10 GiB |
| GPU | RTX 3050 A Laptop GPU; initial free memory 4,004,511,744 bytes, final stage report 3,998,220,288 bytes free. | PASS, device present and required memory free |
| GPU allocation cap | Maximum observed S1/S2 reserved allocation: 2,415,919,104 bytes; cap 3,000,000,000 bytes. | PASS |
| Per-stage timeout / total time | All 19 successful stage invocations were below 600 seconds; elapsed time from recorded preflight to validation was 4,516.99 seconds (<4 hours). | PASS |
| Additional output disk | Final measured D1 roots: 2,572,651,610 bytes (2.396 GiB), below 3 GiB. | PASS |
| Post-validation RAM | 7.541 GiB available after artifact validation and focused tests. | Observed |
| Manifest/config/implementation | Manifest SHA-256 `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813`; config identity `2b50378db9c91dc63eeec41ebf1b53d99d94648c6696489aa37852ca491ced6c`; implementation identity `ae055efa2d359e7f38e2edd69d7e91e589e3d17d4a8646d787c1bab04385f03f`. | PASS |
| Protected files and existing MEL | Artifact validator compared 546 protected files; zero changed. MEL smoke checkpoint SHA-256 `e5cf6fa77de496291193820dd449ec9610566cc605bbfb28545924f7661e863f`. | PASS |
| Missing classes | Confirmed the six missing classes were exactly BCC, BKL, AKIEC, SCC, VASC, DF. | PASS |

An earlier VASC S3 invocation stopped at its own preflight when available RAM was 5.945 GiB. It did not initialize a model or create a stage artifact. After RAM recovered, the preflight was remeasured and VASC S3 passed. No threshold was lowered.

The official EfficientNet-B4 initialization artifact was identified by SHA-256 `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`. The approved configuration and implementation identities remained unchanged.

## Stage outcomes and resource observations

| Class | S1 | S2 | S3 | S2 attempts / successful updates |
|---|---|---|---|---:|
| MEL | Reused verified bundle | Reused verified bundle | Reused verified bundle | historical bounded bundle: 2 / 2 |
| BCC | PASS | PASS | PASS | 2 / 2 |
| BKL | PASS | PASS | PASS | 2 / 2 |
| AKIEC | PASS | PASS | PASS | 2 / 2 |
| SCC | PASS | PASS | PASS | 2 / 2 |
| VASC | PASS | PASS | PASS | 2 / 2 |
| DF | PASS | PASS | PASS | 2 / 2 |

Each new S1 used two permitted originals and six CutPaste views, with zero optimizer updates. Each new S2 used eight unique class IDs, 32 presentations and 96 augmented views; it completed exactly two updates in two attempts with zero AMP skips. Each S3 extracted eight 1,792-dimensional features and fitted/scored the bounded Gaussian smoke artifact. No stage exceeded its 600-second limit.

Across the six new classes the validated totals were **48 unique real images, 12 successful optimizer updates, 12 attempts, 252 decoded image presentations, and 612 augmented views**. S2 peak GPU allocation was 2,284,947,968 bytes allocated and 2,415,919,104 bytes reserved. Available RAM fell as low as 4.297 GiB while jobs were running; the 6 GiB requirement was a pre-stage gate, and every successful stage's preflight exceeded it. It was never weakened.

The 19 successful wrapper runtimes sum to 395.89 seconds (six classes' S1-S3 plus S4). The 4,516.99-second preflight-to-validation duration also includes time between separately invoked stages. These short smoke timings are not a basis for projecting full training throughput.

## S3 score and density checks

The validator reloaded the saved arrays and density states; it did not run another inference pass. Every class had eight unique, finite, aligned score rows at outer fold 0. Feature arrays were 8 x 1,792 FP32, finite, and independently L2-normalized for the saved Gaussian representation. Each full 1,792 x 1,792 float64 covariance passed positive-definite/Cholesky checks. Raw scores were preserved.

| Class | Raw score range | Ledoit-Wolf shrinkage | Minimum Cholesky diagonal | Checkpoint SHA-256 (prefix shown) | Score-file SHA-256 (prefix shown) |
|---|---:|---:|---:|---|---|
| MEL (reused) | 3.773848–3.782947 | 0.512694 | 0.010669 | `e5cf6fa77de49629…` | `894a6eb589e8eb5a…` |
| BCC | 4.505304–4.521991 | 0.659462 | 0.011887 | `fccbdac9c41f9468…` | `333b5cd04eda6d09…` |
| BKL | 4.337496–4.352187 | 0.632557 | 0.011930 | `644f12c5d8eb2b1b…` | `2fa1ac300c5d0239…` |
| AKIEC | 4.430076–4.447937 | 0.647835 | 0.011635 | `827090386f9cfa16…` | `c9dcfc432fd0dc52…` |
| SCC | 4.161883–4.179566 | 0.601283 | 0.011896 | `d2bd5eb2cd733399…` | `83d7a377727a532a…` |
| VASC | 4.018762–4.039569 | 0.572491 | 0.009983 | `696a92138bbeabad…` | `d6fea590a77aec78…` |
| DF | 4.195229–4.208778 | 0.606796 | 0.010025 | `e3389717ab24b158…` | `f25a87b472891304…` |

The complete hashes, fit identities, ranges, and class results are in `runs/phase3/verification/gate_d1/validated_results.json`. These scores are smoke outputs from two-update detectors; their numerical validity does not make them scientifically representative.

## S4 AID and sampler

S4 passed using the seven existing verified S3 bundles and eight permitted NV membership IDs. It decoded zero images, initialized no detector, and performed zero optimizer updates. It validated 56 unique tail score rows and published 64 sampler positions. The sampler included the eight NV IDs once each and drew eight positions per tail class with replacement, then shuffled the combined positions. The exact output is `runs/phase3/efficientnet_b4/seven_tail_fold0_D1/integration/S4/sampled_ids.csv`.

| Class | Scores | Median raw score | Raw weight range | Probability sum |
|---|---:|---:|---:|---:|
| MEL | 8 | 3.778494 | 0.995364–0.999941 | 1.000000 |
| BCC | 8 | 4.512849 | 0.990900–0.998057 | 1.000000 |
| BKL | 8 | 4.347575 | 0.989972–0.997762 | 1.000000 |
| AKIEC | 8 | 4.437266 | 0.989385–0.997353 | 1.000000 |
| SCC | 8 | 4.175145 | 0.986825–0.999112 | 1.000000 |
| VASC | 8 | 4.030875 | 0.987960–0.998552 | 1.000000 |
| DF | 8 | 4.204621 | 0.990651–0.999982 | 1.000000 |

All raw weights were finite and positive; probabilities were finite and summed to one within floating-point tolerance for each class. The raw equation-derived weights and normalized probabilities remain separate. NV received no score or AID weight.

## Reproducibility and artifact locations

- Cohort and fold/hash provenance for 56 scored IDs and 8 NV membership-only IDs: `runs/phase3/verification/gate_d1/selected_images.csv`.
- Exact per-stage commands, measurements, and statuses: `runs/phase3/verification/gate_d1/*_resources.json`; logs are alongside them in `logs/`.
- Per-class selected ID lists: `runs/phase3/verification/gate_d1/inputs/`.
- Complete artifact validation and checkpoint/score hashes: `runs/phase3/verification/gate_d1/validated_results.json`.
- S4 output file hashes are recorded in that validation JSON; sampled IDs, weights, raw weights, NV membership, class statistics, and `.complete.json` are under `runs/phase3/efficientnet_b4/seven_tail_fold0_D1/integration/S4/`.
- New class artifacts are under `runs/phase3/efficientnet_b4/seven_tail_fold0_D1/<CLASS>/`; the original MEL bundle remains untouched.

## Tests, warnings, and limitations

Focused post-integration regression command:

```powershell
.venv/Scripts/python.exe -B -m pytest -q -ra -p no:cacheprovider tests/test_phase3_math.py tests/test_phase3_data.py tests/test_phase3_records.py tests/test_phase3_integration.py --basetemp runs/phase3/verification/gate_d1/test_tmp --junitxml=runs/phase3/verification/gate_d1/focused_tests.xml
```

Result: **40 passed in 16.17 seconds**, no failures, skips, or warnings reported. The read-only artifact validator also returned `status=PASS`; it verified the saved 56-row scores, exact raw weights/probabilities, sample replay, fold membership, identities, and 546 protected-file hashes. No full suite, Ruff, or Mypy run was repeated for this task because no implementation/source code was changed. The prior frozen-source Gate C report records its separate 104-test run and 16 warnings.

The new bounded experiment did not alter Phase 1 or Phase 2 implementation, data, masks, caches, or diagnostics. No official-test or outer-test image was used for fitting or scoring; NV was not decoded. This remains an operational smoke with 48 new IDs and only 12 new updates, not research training. The target authors' exact detector configuration remains unspecified, and neither this exercise nor passing tests establishes scientific fidelity or clinical validity. **Phase 3 remains unapproved; Phase 4 was not started.**
