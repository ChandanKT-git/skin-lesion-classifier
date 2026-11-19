# Gate F3-K — Phase 3 Research Orchestration Engineering

**Gate result: PASS for implementation and automated validation.** Explicit research configuration, deterministic 35-detector planning, selected-job-only dispatch and fail-closed resource preflight are implemented. The full suite passed with CUDA hidden. This result does not establish machine resource feasibility, full-run reliability, or real B4/CUDA recovery. No training, inference, CUDA initialization, resource experiment, or 256-update feasibility run was performed. The 256-update run and Phase 4 remain **NOT AUTHORIZED**.

## 1. Initial gaps and inspection

- `Config.__post_init__` accepted only `mode="smoke"`; the research trainer also required `Config()` and the research runner constructed it, preventing a valid explicit research configuration.
- Research training handled one fold/class at a time. There was no deterministic 5-fold × 7-tail planner or selected-job dispatcher.
- No research preflight checked physical RAM, free device VRAM, checkpoint disk capacity, worker count, or process-start method before model allocation.
- `docs/PHASE3_GATE_E_REPORT.md` does not exist. The inspected reports are Gate B, C, F, F3-J and the available F3G/F3H/F3I reports. Gate C documents the implemented method; F3-J records resource blockers and unknown real recovery evidence.
- Inspected `ml/phase3/`, `ml/phase3_research/`, their existing tests, and `PROJECT_STATUS.md` before editing.

## 2. Files created and modified

Created:

- `ml/phase3_research/policy.py` — shared RAM/VRAM floors and checkpoint capacity/retention constants.
- `ml/phase3_research/preflight.py` — torch-free preflight measurement and policy validation.
- `ml/phase3_research/orchestrator.py` — deterministic job planner, membership guard and explicit single-job dispatcher.
- `tests/test_phase3_research_config_orchestration.py` — configuration, planning, membership, preflight and routing tests.
- This report.

Modified:

- `ml/phase3/config.py` — explicit smoke/research mode distinction and `Config.research()`.
- `ml/phase3/stages.py`, `ml/phase3/run.py` — preserve S0–S4 as smoke-only, rejecting research config before stage execution.
- `ml/phase3_research/run.py`, `training.py` — use and require the explicit approved research config; validate detector membership.
- `ml/phase3_research/checkpoints.py` — consume shared policy constants without changing its on-disk format; clarify static typing around existing validation, locks and file-like writer.
- `tests/test_phase3_data.py`, `tests/test_phase3_research_training.py` — update the old mode expectation and use research config in synthetic research trainer tests.
- `PROJECT_STATUS.md` — record only the verified implementation/test status and reaffirm non-authorization.

No Phase 1 or Phase 2 implementation, dependency, model architecture, preprocessing, checkpoint artifact, dataset, or driver was modified.

## 3. Research-mode configuration

`Config()` retains smoke mode and all existing defaults. Research opt-in is explicit through `Config.research()` or `Config(mode="research")`. Research mode compares every method setting against the approved Gate B defaults (only `mode` differs), so a changed architecture/resolution, augmentation, representation, batch, accumulation, worker/prefetch, AMP, optimizer, schedule, or related setting fails with a `ValueError`. Unknown modes fail clearly.

Research trainer and single-detector runner require `Config.research()`. S0–S4 stage functions and the smoke CLI explicitly reject research mode before stage work. Smoke stage and budget limits remain unchanged. No automatic smoke-to-research transition exists.

## 4. 35-configuration orchestration and fold isolation

`plan_detectors(config=Config.research(), output_root=...)` returns an immutable tuple of 35 descriptors in fixed fold order 0–4 and `TAILS` order MEL, BCC, BKL, AKIEC, SCC, VASC, DF. Each configuration identity hashes schema, fold, class and full method settings; stable job IDs include the identity prefix. A runtime uniqueness check rejects duplicate IDs or identities. NV is absent by construction.

Each descriptor has a distinct `fold-N/CLASS/recovery` store path. `execute_selected(job_id=..., mode="fresh"|"resume", ...)` validates exactly one ID and dispatches only that configuration. It never iterates over or launches all 35. Fresh mode rejects an existing store; resume mode requires one. The underlying runner reads the approved manifest and selects only the chosen tail class from `read_partition`’s outer-fit frame. `select_membership` verifies the fold, rejects rows whose `test_fold` is the held-out fold, rejects an explicit official-test marker, and returns only the requested tail class. Existing `read_partition` validates the approved manifest and its training-label source; `training_paths` resolves images only under the training tree. Outer-test/unknown IDs are rejected by `Partition.select`.

CPU-only tests verify exact 35 cardinality, deterministic repeat output, no duplicate identities/paths, all five folds/seven tails, NV exclusion, class-specific membership and rejection of outer-test/official-test membership. No image was decoded for these tests.

## 5. Checkpoint and resume integration

The existing `RecoveryStore` format is unchanged. Shared policy constants now supply the same 256 MiB slot limit, 64 MiB reserve, two retained slots and one temporary slot. Per-detector paths prevent cross-fold/class storage reuse. Checkpoint metadata already binds fold, class, config identity, fit identity, initialization, implementation and runtime identities; recovery requires exact compatible metadata and validated state.

The existing CPU-only checkpoint and synthetic trainer tests verify atomic temp-write/checksum/replace/readback, two-slot retention, incomplete/corrupted/incompatible slot rejection, fallback to an older valid slot, disk-full failure cleanup, explicit fresh/resume behavior, committed attempt boundaries, and replay of RNG/cycle/model/optimizer/scheduler/scaler state. No checkpoint schema or serialization policy was changed. Synthetic replay is not evidence of B4/CUDA process-kill recovery; that remains **UNKNOWN / not demonstrated**.

## 6. Resource preflight

`run_preflight` lives in a separate module that imports no Torch. It measures Windows total/available physical RAM with `GlobalMemoryStatusEx`; reads free VRAM with read-only `nvidia-smi`; measures free disk in the nearest safe existing directory; reports configured worker count and multiprocessing start method; and calculates required disk from expected checkpoint bytes, two-slot/one-temp retention and reserve. Missing, malformed, zero or inconsistent values fail closed. Any RAM/VRAM floors below **8 GiB available RAM** and **2 GiB free VRAM** are rejected. The checkpoint policy cannot change the established two-slot/one-temp retention or 64 MiB reserve.

Preflight reports measured and required values in `ResourceSnapshot`. By default, expected checkpoint bytes use the existing 256 MiB slot cap, a conservative capacity bound rather than a measured checkpoint size. The planner and public single-detector runner perform preflight before importing Torch, pandas/partition code, or the model pipeline, and before manifest/image work, CUDA availability queries, worker construction, or model allocation. The selected dispatcher can inject the provider for CPU-only routing tests. Disk capacity is checked for the selected detector store; a future 35-store aggregate free-space reservation is not performed because jobs are dispatched individually. Tests inject measurement providers and cover exact-threshold success, each floor one byte below threshold, invalid measurement values, fresh/resume disk requirements, expected checkpoint size, retention, worker/start-method reporting, and unchanged minimum floors. **No live RAM/VRAM measurement was made for this gate**, so preflight implementation tests do not claim that this machine currently passes.

## 7. Automated validation

CUDA was hidden for both pytest runs using `CUDA_VISIBLE_DEVICES=''`; no CUDA context, B4 model, real inference, or GPU workload was started. Existing CPU regression coverage includes synthetic tiny-model training/replay and the synthetic data module’s two-worker replay test; these are automated CPU tests, not a separate worker resource/safety experiment or a Phase 3 research run. Phase 3 model tests requiring a verified S0 and optional experiment-dependency tests were skipped.

| Validation | Exact command | Result |
|---|---|---|
| Focused research/config/checkpoint/training regression | `$env:CUDA_VISIBLE_DEVICES=''; .venv/Scripts/python.exe -B -m pytest tests/test_phase3_research_config_orchestration.py tests/test_phase3_research_checkpoints.py tests/test_phase3_research_training.py tests/test_phase3_training.py tests/test_phase3_records.py -q -ra -p no:cacheprovider --basetemp runs/phase3/verification/gate_f3k_unrestricted_tmp` | **54 passed** |
| Full Phase 1/2/3 and project suite | `$env:CUDA_VISIBLE_DEVICES=''; $env:ISIC_ROOT=(Resolve-Path data/raw/isic2019).Path; .venv/Scripts/python.exe -B -m pytest -q -ra -p no:cacheprovider --basetemp runs/phase3/verification/gate_f3k_full_tmp` | **148 passed, 5 skipped, 16 warnings, 165.85 s** |
| Ruff | `.venv/Scripts/python.exe -B -m ruff check ml tests` | **PASS** |
| Mypy | `.venv/Scripts/python.exe -B -m mypy ml` | **PASS: no issues in 37 source files** |

The first full-suite run had one obsolete assertion that expected research mode itself to fail. It was updated to reject an invalid mode; the final full-suite run passed. Warnings were 14 existing TorchScript deprecations and two existing diffusion-smoke warnings.

## 8. Protected-file integrity

Both existing manifests below were rechecked after implementation and validation. Each manifest records six protected files; all 12 current SHA-256 values matched the recorded `before` values with zero mismatches.

| Protected file | SHA-256 |
|---|---|
| `data/processed/isic2019/fold_manifest.csv` | `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813` |
| `runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth` | `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e` |
| `runs/phase3/gate_f3_20261118_retry/control_store/slot0.pt` | `bf92cbe15a70609c926fb03effc9fcb5c84a48ecae237c7f06da6afdebe51de7` |
| `runs/phase3/gate_f3_20261118_retry/control.log` | `a2804fd17db7ee330818fa7b6772454fb059b2bb13e82d3b76688720d5b5753d` |
| `runs/phase3/gate_f3_20261118_retry/control.jsonl` | `adb77d82420439bdaf5ef134532f54dc27c8b2252812fece7ef2ad4ec8b1e2e1` |
| `runs/phase3/gate_f3_20261118_retry/supervisor.jsonl` | `19ac932e74a67465846a4e1320823e9d5152e684492479c2ef07931b4eb261a4` |

Manifests: `runs/phase3/gate_f3g_20261118/protected-hashes.json` and `runs/phase3/gate_f3g_20261118_authorized/protected-hashes.json`. No Phase 1/2 files, datasets, checkpoints or drivers were modified. `PROJECT_STATUS.md` was updated only with the verified Gate F3-K result.

## 9. Requirement decisions and remaining blockers

| Requirement | Decision | Evidence / limitation |
|---|---|---|
| Preserve approved methodology | PASS | Research configuration accepts only Gate B defaults; no architecture, preprocessing, schedule, optimizer, density, AID, membership or sampling change. |
| Explicit smoke/research modes; keep smoke guards | PASS | Config factory/mode validation plus S0–S4 function and CLI smoke-only enforcement; full tests pass. |
| Deterministic 35-job orchestration; single-job selection | PASS | Stable unique identities/paths; tests assert 35 unique jobs and exactly one selected dispatch. |
| Fold/class membership; NV/test exclusion | PASS (source and CPU fixtures) | Runner selects only approved outer-fit tail class; tests cover outer-test and official-test markers. Real manifest/image fitting was not run. |
| Independent stores and fresh/resume routing | PASS (CPU validation) | Distinct paths, existence checks and explicit mode routing; checkpoint tests cover retained committed state. |
| Checkpoint compatibility, corruption and bounded retention | PASS (CPU validation) | Existing metadata/checksum/atomic two-slot format retained; synthetic tests pass. |
| Resource preflight implementation | PASS (mocked providers) | Fail-closed RAM/VRAM/disk providers, fixed thresholds, store/worker/start-method reporting tested. |
| Current machine resource feasibility | BLOCKED / NOT MEASURED | No live preflight or workload was run in F3-K; F3-J/F3-I blockers remain applicable. |
| Real B4/CUDA process-kill recovery | BLOCKED / NOT DEMONSTRATED | CPU-only synthetic recovery is not equivalent. |
| Aggregate disk capacity for all 35 retained stores | BLOCKED / UNKNOWN | Preflight validates the selected store against current free disk; a full-sweep aggregate reservation is not performed. |
| Automated validation | PASS | 148 passed, 5 skipped; Ruff and Mypy pass. |
| Phase 1/2 isolation, dependency and architecture boundaries | PASS | No Phase 1/2 implementation or dependency changes; planning/preflight/orchestration are separated from detector training. |
| 256-update run / full research / Phase 4 authorization | NOT AUTHORIZED | Outside this gate’s authorization. |

The two residual CUDA allocations remain **UNKNOWN**; no owner is assigned. This report stops at implementation and automated validation for human review.
