# Phase 0–2 Remediation Report

## A. Executive summary

Implemented the verified Phase 0, Phase 1, and Phase 2 remediation items: stricter configuration validation and hashing, runtime/optional dependency declarations, deterministic training DataLoaders, stronger HAM10000 and lesion-split integrity checks, a staged and explicitly promoted downloader, EXIF-aware shared image sanitation, and resource-bounded quality-gate validation. Added regression and synthetic downloader tests and updated dataset/install documentation.

The current local HAM10000 copy validated read-only as 10,015 records across all seven classes. Five outer lesion-grouped folds were generated with every class represented and no lesion overlap. The full test suite completed with **235 passed and one failed**. The sole failure is an existing POSIX permission-mode assertion that cannot be represented by Windows `stat` semantics; it is outside the modified Phase 0–2 behavior. No packages were installed, no dataset was downloaded or changed, and no full model training was run. Existing synthetic training integration tests were run as part of the suite.

**Readiness:** Phase 0 is substantially ready; Phase 1 is ready for the next research phase after the noted downloader crash-window limitation is understood; Phase 2 is ready for controlled integration testing, but its upload limits and blur heuristic still need evaluation against representative deployment inputs. The project is not production-ready or clinically validated.

## B. Change log

| Path | Problem addressed | Change |
|---|---|---|
| `pyproject.toml`, `requirements.txt` | Runtime requirements were not coherently declared; downloader and Parquet support had missing declarations. | Declared runtime dependencies in project metadata; added `download` and `dev` extras; made requirements install the editable project with those extras. |
| `configs/config.yaml` | Determinism, loader settings, extra-file policy, and image resource limits were missing. | Added opt-in deterministic algorithms, `pin_memory`, explicit unreferenced-image policy, and upload/dimension/pixel caps. |
| `src/skin_lesion/config/manager.py` | Weak type, finite-number, nested-structure, and cross-field validation; noncanonical effective config hashing. | Added strict schema/value validation and canonical SHA-256 hashing over effective defaults, including explicit Path and finite scalar handling. |
| `src/skin_lesion/utils/reproducibility.py` | Reproducibility helpers did not reliably seed workers or distinguish opt-in strict determinism. | Seeds Python/NumPy/PyTorch CPU/CUDA; configures cuDNN; offers opt-in deterministic algorithms; worker seeds derive from PyTorch's distinct worker seed; removed ineffective runtime `PYTHONHASHSEED` assignment. |
| `scripts/train.py` | Configured input size and DataLoader settings were not consistently propagated; seed helpers were not wired into actual loaders. | Added a centralized loader builder honoring batch size, worker count, pin memory, seeded generators, and worker initialization; passes model input size and explicit deterministic setting. |
| `src/skin_lesion/training/trainer.py` | Oversampling sampler did not receive a deterministic generator. | Added optional sampler generator and passed it from training orchestration. |
| `src/skin_lesion/data/loader.py` | Blank/duplicate identifiers, missing/extra images, duplicate stems, and inconsistent lesions were insufficiently checked. | Added strict metadata checks, full membership checks, supported/unsupported suffix checks, and duplicate-stem detection without repeated image decoding. |
| `src/skin_lesion/data/splits.py` | Split inputs and actual fold assignments lacked enough integrity checks and useful diagnostics. | Validates labels, IDs, groups, and lesion diagnosis consistency; uses `StratifiedGroupKFold`, bounded deterministic seed selection, class/group diagnostics, coverage and leakage checks, and actionable infeasibility errors. |
| `src/skin_lesion/data/dataset.py` | Invalid records/classes/paths could fail late in indexing, and transform errors were not sufficiently traceable. | Validates records at construction, rejects empty/invalid class order and duplicate IDs, makes path validation policy explicit, and allows transform errors to retain their original traceback. |
| `scripts/download_ham10000.py` | Direct, non-idempotent dataset copying could mix or overwrite dataset content. | Stages to a sibling temp directory, validates metadata and all copied images, fingerprints full content, no-ops on identical valid data, requires explicit replacement, preserves a backup, and attempts rollback on promotion failure. KaggleHub import is lazy. |
| `src/skin_lesion/model/image_safety.py` | EXIF stripping and RGB conversion were duplicated and orientation was not normalized first. | Added shared sanitation that applies EXIF transpose before RGB conversion/metadata removal, with a no-copy fast path for already sanitized in-memory RGB images. |
| `src/skin_lesion/model/preprocessor.py` | Preprocessing ignored some configured input/interpolation settings and EXIF/image-mode semantics were inconsistent. | Honors input size, interpolation, normalization, supported formats, and augmentation settings; shares sanitation and keeps evaluation transform deterministic. |
| `src/skin_lesion/inference/quality_gate.py` | Image decoding had no explicit byte/pixel caps, bomb protection, or named result. | Adds configurable byte, width, height, and pixel limits; validates signature and actual format; bounds decoding; handles Pillow bomb/corrupt-image failures as structured rejections; returns typed `QualityGateResult` with tuple-unpacking compatibility. |
| `src/skin_lesion/inference/prediction_service.py` | Quality-gate settings could not be supplied as validated configuration. | Added optional quality-gate configuration construction while preserving the explicit gate API. |
| `tests/test_config_hardening.py` | Missing regression coverage for invalid values and hash semantics. | Added invalid-type/range/nested-config and stable/effective hash tests. |
| `tests/test_phase02_hardening.py` | Missing end-to-end regression coverage for data, EXIF, resource limits, loader configuration, and worker seeding. | Added grouped split, dataset validation, EXIF pixel orientation, image modes, gate limits, config propagation, and actual worker reproducibility cases. |
| `tests/test_download_ham10000.py` | Downloader integrity and promotion failures lacked safe synthetic tests. | Added temporary synthetic cases for corruption, missing/extra/duplicate files, idempotency, replacement, copy/validation/promotion failures, cleanup, and restoration. No download is performed. |
| `tests/test_train_pipeline.py`, `tests/test_training_pipeline_smoke.py` | Existing synthetic nested-CV fixtures did not have enough independent lesion groups per class for valid inner stratification. | Expanded fixtures from four to eight lesions per class; adjusted one test to exercise configured zero workers and pin-memory behavior. |
| `README.md`, `data/HAM10000/README.md` | Installation, dataset layout, safe replacement, config, image limits, and test instructions were stale. | Documented actual supported workflows, limits, extras, read-only validation, backup behavior, and research-only limitations. |

## C. Audit finding closure table

| Finding | Status | Evidence |
|---|---|---|
| Unsafe, non-idempotent downloader | **FIXED AND VERIFIED** | `tests/test_download_ham10000.py`; identical valid destination is a no-op; corrupt/extra/missing/duplicate content is rejected; replacement is explicit and preserves a backup. No real download was run. |
| Unbounded image decoding / missing decompression-bomb handling | **FIXED AND VERIFIED** | `QualityGate.validate`, configured byte/dimension/pixel caps and local warning escalation; synthetic oversize and bomb tests pass. |
| Incomplete configuration validation | **FIXED AND VERIFIED** | `ConfigManager._validate_schema`; tests cover bool-as-int, NaN/infinity, zero std, negative dimensions, invalid probabilities/interpolation, malformed nested sections, and wrong scalar types. |
| DataLoader configuration and reproducibility not integrated | **FIXED AND VERIFIED** | `scripts.train._build_data_loader`; tests verify worker count, pin memory, repeatable seeded order and distinct worker random streams. |
| Incorrect EXIF orientation handling | **FIXED AND VERIFIED** | `sanitize_pil_image`; pixel-level EXIF orientation regression test compares oriented output, not only removed tags. |
| Repeated image conversions / unnecessary allocations | **PARTIALLY FIXED** | Shared sanitation fast path removes repeated PIL RGB copies; blur computation uses CV_32F and scalar mean/std. Timings show preprocessor speedup but the gate's safety checks increase total latency; no memory profile was available. |
| Missing dependency declarations | **FIXED BUT NOT FULLY VERIFIED** | Runtime dependencies, `kagglehub`, and `pyarrow` are declared; TOML metadata parse and project imports pass. No clean installation/build was performed to avoid changing the environment. `pip check` reports unrelated globally installed package conflicts (see tests). |
| Incomplete preprocessing / quality-gate config propagation | **FIXED AND VERIFIED** | `DINOv2Preprocessor` consumes preprocessing settings; `QualityGate.from_config`; `PredictionService` accepts gate config; training passes input size. Behavior-change tests pass. |
| Incomplete edge-case and regression coverage | **FIXED AND VERIFIED** | New configuration, image safety, split, worker, and synthetic downloader tests; full suite attempted. |
| Stale README documentation | **FIXED AND VERIFIED** | README and dataset README now describe actual layout, installation, validation, limits, replacement behavior, and research-only use. |

## D. Test results

### Full suite

Command:

```text
python -m pytest -q -p no:cacheprovider
```

Result: **236 collected; 235 passed, 1 failed, 0 skipped; 12 warnings**. Pytest reported `12103.15s (3:21:43)` for the completed run. The only failure was:

```text
tests/test_image_store.py::test_save_writes_exif_free_png_with_uuid_key
AssertionError: assert 438 == 384
stat.S_IMODE(os.stat(path).st_mode) == 0o600
```

Windows reports mode `0o666` (`438`) for this file where the existing test expects POSIX `0o600` (`384`). The test exercises Phase 6 image persistence and is outside this change scope; no persistence code or database was changed. The suite also reported expected xFormers-unavailable and CPU pin-memory warnings.

### Focused integration checks

| Command | Result |
|---|---|
| `python -m pytest -q -p no:cacheprovider tests/test_config_hardening.py tests/test_phase02_hardening.py tests/test_download_ham10000.py` | 47 passed, 0 failed, 0 skipped, 98.73s. |
| `python -m pytest -q -p no:cacheprovider tests/test_train_pipeline.py::test_run_training_pipeline_mini_cv tests/test_train_pipeline.py::test_run_training_pipeline_ablation_mode` | 2 passed, 6 warnings, 51.10s. These are synthetic offline integration runs with `pretrained=False`; no full training was launched. |
| Read-only local data check: `ConfigManager('configs/config.yaml').load()`, `HAM10000Loader(... expected_records=10015).load_dataset()`, then `GroupedSplitGenerator(...).generate_outer_folds(records)` | Passed: 10,015 records; class counts `akiec=327, bcc=514, bkl=1099, df=115, mel=1113, nv=6705, vasc=142`; 5 folds; all seven classes present in each; no lesion overlap. |
| Project import/metadata check via Python `tomllib` and imports of config, data, preprocessing, quality gate, training and downloader modules | Passed; Python `>=3.10`, 11 runtime dependencies, `dev` and `download` extras parsed. |
| `git diff --check` | Passed (exit 0); Git emitted line-ending warnings and could not inspect the pre-existing `.pytest_cache` directory due access restrictions. |
| `python -m pip check` | Failed on unrelated environment conflicts: `firebase-admin` requires `pyjwt[crypto]>=2.10.1` but environment has 2.9.0; `langchain-community` requires newer `pydantic-settings` and `requests`. No packages were installed or changed. |

No Ruff, mypy, Black, or equivalent configuration is present in `pyproject.toml`; static analysis/formatting commands were therefore not available. No package install/build was attempted. No tests downloaded HAM10000 or modified the active dataset/database.

## E. Performance results

Measured before and after on the same CPU process and a deterministic 512×512 random RGB JPEG, 30 iterations after warm-up. Gate timings include validation and blur scoring; preprocessing timings start with the sanitized PIL image returned by the gate.

| Operation | Baseline median / mean | Current median / mean |
|---|---:|---:|
| Quality gate | 5.082 / 5.639 ms | 12.059 / 12.228 ms |
| Preprocess after gate | 11.277 / 11.773 ms | 6.673 / 7.851 ms |

This fixture shows the sanitation fast path reduced preprocessing time, while the additional signature, header, resource-limit, and bomb checks increased gate latency. Combined median time rose from about 16.36 ms to 18.73 ms. This is a single-machine microbenchmark, not a representative throughput claim. Peak memory/RSS, DataLoader images/second, GPU performance, and large-image resource profiles were not measured. No performance improvement is claimed for the whole path.

## F. Security and data integrity

- Upload bytes are bounded before decoding (default 20,000,000 bytes); headers are inspected before full pixel load; dimensions are capped at 8192 per axis and 12 million total pixels. Pillow decompression-bomb warnings are escalated locally and returned as structured rejection results.
- Actual decoded format must match an allowed JPEG/PNG format; extensions do not establish format. Malformed input receives a stable rejection result; unexpected programming failures are not swallowed by a broad catch.
- EXIF orientation is applied before RGB conversion and metadata removal in the shared sanitation path.
- Downloader copies only into a unique sibling staging directory, validates metadata/image identity and decodability, and fingerprints dataset content before promotion. It never merges staged images with active content. Replacing a different active dataset requires `--replace-existing`; the previous copy is retained under a backup name and restore is attempted if promotion fails.
- On platforms where replacing a non-empty directory atomically is not supported, the downloader uses two same-parent renames: active-to-backup, then stage-to-active. This preserves the old data but has a brief absence/crash window between renames. A crash at that point can leave the active path missing while the backup remains intact; recovery is manual. The downloader does not delete backups.
- The active HAM10000 directory and SQLite database were not modified by this remediation or verification.

## G. Remaining risks

1. The downloader replacement sequence is recoverable on ordinary exceptions but is not crash-atomic for a non-empty destination directory. The retained backup makes recovery possible; operators must restore it if a process/system crash occurs in the rename gap.
2. The default 20 MB/12 MP image limits should be checked against representative upload devices and deployment constraints before being changed or deployed.
3. Blur score 100.0 is an engineering heuristic, not a clinically validated threshold. Low-texture, dark, or unusual images may be rejected; evaluate on representative images without tuning on the held-out test set.
4. The entire gate-plus-preprocessor path is slower in the measured fixture despite a faster preprocessing stage. Profile representative uploads before further optimization.
5. Reproducibility is conditional on software/hardware stack; strict deterministic algorithms are opt-in, may reduce performance, and can reject unsupported PyTorch operations.
6. Dependency metadata and imports were checked in the current environment, but a clean isolated install/build remains unverified. Existing environment-level `pip check` conflicts are unrelated to this repository's declared dependencies.
7. Full suite retains one Windows-incompatible Phase 6 permission-mode test failure. The project also has no configured formatter or static type checker.

## H. Next-phase readiness

| Phase | Decision | Basis |
|---|---|---|
| Phase 0 | **Ready with environment caveat** | Config validation/hash, declared dependencies, imports, and reproducibility integration are verified. A clean isolated installation/build is still outstanding; global `pip check` reports unrelated conflicts. |
| Phase 1 | **Ready for next research phase** | Local 10,015-row HAM10000 integrity and all five lesion-grouped folds were verified read-only. Synthetic downloader failure/replacement cases passed. Promotion has a documented crash window and backups require operator care. |
| Phase 2 | **Ready for controlled integration testing** | EXIF pixel orientation, formats, resource caps, structured errors, config propagation, deterministic eval transform, and DataLoader reproducibility are covered. Representative-device latency/memory and quality-threshold suitability remain unmeasured. |
| Overall / Phase 3 | **Proceed with controls; not production-ready** | The Phase 0–2 foundations pass the full suite except the unrelated Windows mode assertion, with strong local-data and split evidence. Complete a clean install check and representative-image resource/latency evaluation before operational deployment. |

## I. Optimization and remaining-work plan

1. Before deployment, conduct an isolated package installation/build and verify the resolved supported Python/PyTorch/torchvision versions without changing the current environment.
2. Measure gate + preprocessing latency and peak memory across realistic dermoscopy image sizes, formats, and CPU/GPU targets; retain the current security limits during measurement.
3. Evaluate the blur heuristic and upload caps on a representative development set, documenting rejection rates and failure modes; do not tune on held-out evaluation data.
4. Consider a crash-recovery marker or operator recovery instruction for the downloader rename gap; preserve the current backup-first safety property.
5. Add a supported Windows-specific expectation or platform-conditional handling for the existing image-store permission test in a separate persistence task.
6. Add and configure a formatter/type checker if desired, then run it as part of CI. No formatter or static-analysis configuration currently exists.

The source dataset, model architecture, calibration/evaluation policy, database implementation, and Streamlit application were not changed.
