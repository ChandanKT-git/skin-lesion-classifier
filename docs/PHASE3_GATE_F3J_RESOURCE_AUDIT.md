# Gate F3-J — Read-Only Research Pipeline Memory and Resource Audit

**Audit decision: BLOCKED.** The approved full workflow is not demonstrated to execute reliably on this Windows machine. This is a source/evidence readiness decision, not a finding that the methodology is invalid. The research trainer is limited to one detector per invocation, the shared configuration rejects research mode, the full five-fold orchestration is absent from the inspected implementation, and the available resource evidence shows F3-I crossed the approved 8 GiB available-RAM floor during B4 initialization. Peak full-run host RAM, duration, and actual B4/CUDA kill-and-resume behavior remain UNKNOWN. No methodology substitution is recommended.

No Python, CUDA, model, worker, training, inference, benchmark, test, or recovery process was run for this audit. No source, configuration, checkpoint, dataset, or driver was changed. Only this requested report was created. `PROJECT_STATUS.md` was not changed: its recovery matrix is already present and this audit does not change authorization status. The 256-update run and Phase 4 remain **NOT AUTHORIZED**.

## 1. Executive decision

| Area | Decision | Basis |
|---|---|---|
| Methodology identity | PASS (source-level) | `Config` fixes 380 resolution, 1,792 features, microbatch 2, accumulation 8, SGD/AMP and 20/80 epochs; research trainer checks `cfg == Config()`. Gate B specifies CutPaste-3Way and approved folds/classes. |
| Full-run executable orchestration | BLOCKED | `ml/phase3/run.py` is the bounded smoke-stage runner; `ml/phase3_research/run.py` trains one fold/class only. `Config.__post_init__` accepts only `mode="smoke"`. No 35-detector sweep driver was found in scope. |
| RAM/VRAM feasibility | BLOCKED | No full-run peak measurement exists. F3-I recorded available RAM of 8,552,411,136 bytes, 37,523,456 below the 8,589,934,592-byte floor, during initialization; monitoring stopped the process. A later final sample recovered above the floor. Inference was not reached. |
| Checkpoint recovery | PASS (design only); BLOCKED (demonstration) | Two-slot commit/recovery is bounded and checksummed in source. Actual full B4/CUDA process termination and restore is not demonstrated. |
| Full-run duration / peak RAM / checkpoint I/O | UNKNOWN | Two-update smoke timings cannot be defensibly extrapolated; no full detector or full research measurements exist. |
| Authorization | NOT AUTHORIZED | This audit neither authorizes training nor Phase 4. |

Methodology values retained from the approved defaults: EfficientNet-B4, whole-field RGB bicubic resize to 380×380, ImageNet mean/std normalization, CutPaste-3Way shared jitter 0.1, normal patch area 0.02–0.15/aspect parameter 0.3, scar width 2–16 px/height 10–25 px/rotation −45°…45°, head widths 512/128, batch 2 × accumulation 8, 2 workers/prefetch 2/pinning requested, AMP FP16 with initial scale 65,536, SGD with backbone LR 0.003/head LR 0.03, momentum 0.9, weight decay 3×10⁻⁵, Nesterov false, frozen backbone BatchNorm statistics with affine training, 20 warm-up + 80 fine-tuning epochs, 256 successful updates/epoch, no gradient clipping. The separate smoke scale 1,024 is not substituted as the full-research setting. AID remains the classwise median-distance weight `exp(-abs(score−median))`, normalized separately to sampling probabilities; NV IDs are retained once and tail classes are sampled per the existing replacement setting.

## 2. Source files and functions inspected

- `ml/phase3/config.py`: `Config`, `__post_init__`, `Budget`.
- `ml/phase3/training.py`: `ShuffledCycle`, RNG capture/restore, `resource_check`, `Trainer.state_dict`, `Trainer.attempt`, `Trainer.run`.
- `ml/phase3/transforms.py`: `Presentations`, scoring/training transforms, CutPaste-3Way view construction.
- `ml/phase3/partitions.py`: `read_partition`, `Partition.select`, `training_paths`.
- `ml/phase3/model.py`: B4 model, head, feature extraction and trainable parameter selection.
- `ml/phase3/stages.py`: `_cpu_peak_bytes`, `_device_memory`, `_start`, `_report`, S0–S4 (especially S2/S3/S4).
- `ml/phase3/density.py`: `normalize_features`, `covariance_factor`, `Gaussian.fit`, `Gaussian.score`, persistence.
- `ml/phase3/aid.py`, `sampling.py`, `records.py`, `run.py`: weights, sampler, cache/artifact and smoke orchestration.
- `ml/phase3_research/run.py`: `train_detector` setup and one-detector scope.
- `ml/phase3_research/training.py`: `ResearchBudget`, `ResearchTrainer`, `_attempt`, `run_committed`.
- `ml/phase3_research/checkpoints.py`: `validate_state`, `RecoveryStore.commit`, `recover`, slot/disk bounds.
- `runs/phase3/verification/bounded_config.json` (smoke-specific settings only).
- Evidence: `docs/PHASE3_GATE_B_PLAN.md`, Gate C/F/F3/F3R/F3G1/F3G2/F3H/F3I reports, `docs/PHASE3_RUNBOOK.md`, `PROJECT_STATUS.md`, F3-I status/monitor/stdout/snapshots, F3-G2 C/D/E artifacts, and Gate C/D1 smoke reports.

## 3. Host RAM lifetime audit

| Stage | Source behavior and retained objects | Streaming / duplication / lifetime assessment | Risk status |
|---|---|---|---|
| Dataset/metadata | `read_partition` reads manifest and source labels into pandas, validates/joins rows, creates fit subsets. `training_paths` builds image-ID→Path mapping and verifies selected file hashes. `ShuffledCycle` retains IDs, NumPy permutation, cursor/pass counters and RNG. | Metadata and maps are eager; image pixels are not. DataFrame, ID list and path dict coexist during setup. `cycle.take(16)` creates a short-lived attempt list. | Confirmed metadata retention; exact setup peak UNKNOWN. |
| Decode/preprocessing | `Presentations` opens images with PIL, converts/resizes RGB 380×380, normalizes FP32, then creates 3 associated views. | Images are streamed by batch. PIL decode buffers, view tensors, collation intermediates and worker queues may overlap. No full pixel dataset is cached. | Streaming confirmed; transient peak unmeasured. |
| Workers | Config: 2 workers, prefetch 2, batch 2; a fresh DataLoader is constructed each attempt and exhausted. No persistent workers requested. | Approximately four queued batches plus consumer batch may coexist; Windows spawn duplicates interpreter/import state and serializes dataset/path state. Normal exhaustion allows worker shutdown; exception path has no explicit `finally` iterator shutdown. | Config confirmed. Per-worker memory and abnormal shutdown UNKNOWN. F3R was CPU-only; CUDA interruption behavior unproven. |
| Batch transfer/pinning | Pinned memory requested. Batch views shape `[2,3,3,380,380]`; flattened CUDA input `[6,3,380,380]`. | One FP32 view batch is 10,396,800 bytes (9.92 MiB). Host/pinned source can coexist with device copy and prefetched batches. | Shape/size source-derived; actual pinning and overlap unmeasured. |
| CutPaste/forward/backward | Two originals yield six views per microbatch. Eight microbatches contribute loss/8 and backward. | One microbatch’s activations are retained through its backward; gradients persist across all eight. `losses` contains scalar Python floats. Batch/views/labels/loss references are replaced each loop; no explicit `del` between batches. | Confirmed source lifecycle; transient reference overlap possible. |
| Accumulation/optimizer | `zero_grad(set_to_none=True)` before attempt; GradScaler step/update then zero gradients. SGD momentum persists. | Parameters, gradients during backward, and momentum coexist. FP32 storage estimates in §7; activations/workspaces additional and unknown. AMP does not mean FP16 model parameters or optimizer state. | Persistent state confirmed; peak UNKNOWN. |
| Checkpoint/resume | State includes model, optimizer, scheduler, scaler, cycle, RNG, counters, attempt history and copied ordered IDs. Commit serializes temp, rereads/validates, then replaces slot. Resume loads CPU state then model/optimizer/etc. | Trainer state and serialization buffers/page cache may overlap. Source does not explicitly deep-copy the whole state dict; serialization RAM behavior is unmeasured. Resume may hold deserialized CPU state alongside initialized model/trainer; `del state` follows restore. | Possible transient duplication; amount UNKNOWN. |
| Feature extraction | Four images per feature batch; outputs are copied to CPU NumPy FP32 lists then concatenated. Model is deleted after concatenation. | Input images stream, extracted features are retained. At concatenation, per-batch arrays and final array may overlap. | Confirmed; upper-bound matrix arithmetic in §7. |
| Gaussian fit/scoring | Features convert to float64 and normalize; full Ledoit-Wolf covariance and Cholesky are computed. Queries are solved in chunks of 256. | FP32 source features, float64 normalized values, estimator scratch, covariance and factor can overlap. Scores are accumulated and concatenated. | CPU peak/scratch unknown; matrix shapes source-derived. |
| AID/sampling | `aid_table` computes weights/joins score tables; `sample_epoch` samples from saved weights/plan. | Pandas/NumPy tables coexist during joins; much smaller than image tensors/features. | Source behavior confirmed; exact table peak unmeasured. |

## 4. GPU VRAM lifetime audit

| Component | Source-derived shape/dtype/lifetime | Assessment |
|---|---|---|
| B4 parameters/buffers | 18,533,963 parameters; FP32 parameters occupy 74,135,852 bytes ≈70.70 MiB before buffers/allocator rounding. BatchNorm buffers are FP32 except integer counters. | Model moves to CUDA once per research detector and remains referenced through trainer completion. Prior F3 evidence includes initialization measurements; this audit ran none. |
| Head | Linear 1792→512→128→3 with BatchNorm/ReLU. | Included in detector parameter count; head activations are small relative to B4 convolution maps. |
| Input | `[6,3,380,380]` FP32 =10,396,800 bytes ≈9.92 MiB per microbatch. | Only input storage; forward activations/workspaces are the uncertain component. |
| Forward activations | Gate B source mapping gives final feature endpoint `(N,1792,12,12)` at 380 input; intermediate MBConv maps vary in channels and spatial dimensions. AMP autocast uses FP16 for eligible operations. | Saved autograd activations and convolution workspaces cannot be estimated by summing endpoint shapes. Full research peak UNKNOWN. |
| Backward/accumulation | One microbatch backward at a time; FP32 gradients remain during accumulation. | Completed graphs should be releasable after backward unless referenced; source shows no retention of eight graphs, but full runtime behavior is unmeasured. |
| SGD/AMP state | Momentum 0.9. If all parameters have momentum, FP32 momentum ≈70.70 MiB; FP32 gradients likewise ≈70.70 MiB during backward. GradScaler state is scalar metadata. | Theoretical storage only; exact optimizer tensors depend on trainable groups/steps. |
| Allocator accounting | Smoke reports max allocated/reserved; research guard checks PyTorch max reserved. | Allocated means live PyTorch blocks; reserved includes active and inactive cached blocks. `empty_cache()` can release inactive cache, not live blocks. Device-wide usage additionally includes CUDA context, non-PyTorch allocations and other processes. No difference is called a leak. |
| Deletion/process exit | S3 does `del model`, not explicit `empty_cache()`. Research runner returns and locals go out of scope; process exit determines context lifetime. | Reference deletion is not proof driver memory is immediately returned. F3-G observed 18,087,936 allocated / 44,040,192 reserved after cleanup. Residual allocation ownership remains UNKNOWN. |

## 5. Checkpoint and recovery assessment

- **Serialized objects:** model, optimizer (including momentum once initialized), scheduler, GradScaler, shuffled-cycle membership/permutation/cursor/RNG generator, Python/NumPy/Torch/CUDA RNG, counters, attempt history, configuration/provenance and ordered IDs. A commit requires `pending_accumulation=False` and happens after all eight microbatches and the optimizer outcome.
- **Bounds:** two 256 MiB slots plus one bounded 256 MiB temporary and owner metadata; `MAX_STORE_BYTES` is 805,306,406 bytes/store. Before each commit the store requires at least 320 MiB free (256 MiB slot limit + 64 MiB reserve). Actual checkpoint size is UNKNOWN. If all 35 stores reached logical max, that would be 28,185,724,210 bytes (26.25 GiB); this is a hard logical upper bound, not expected use.
- **Retention/atomicity:** two slots retained; temp write → flush/fsync → checksum header → fsync → reread/validate → `os.replace` → reread published slot. `recover()` selects newest valid compatible slot. Windows uses a one-byte `msvcrt` lock. These guarantees are source-level only; filesystem/power-loss behavior was not tested. Smoke S2 writes per-attempt files and is a different implementation.
- **Resume boundary:** committed-attempt resume covers successful and skipped attempts, RNG and cycle state. There is no mid-accumulation commit. Actual B4/CUDA process-kill/restart was NOT demonstrated; prior F3 evidence marks real recovery blocked.
- **Checkpoint size/I/O:** 256 MiB maximum per payload, actual serialized size UNKNOWN. Attempt history grows per attempt. `attempts_per_epoch` must be supplied and is not pinned as a full-run value. If a payload exceeds the slot cap, commit fails closed. The trainer commits attempt zero and every attempt. At exactly 256 attempts/epoch with no skips this is 35×(1+25,600)=896,035 commits. Skips add commits up to the configured cap. Cumulative write/read/hash cost is unmeasured. The 3,500 epoch-boundary count is not the implementation’s commit cadence.

## 6. Full-run workload calculations

| Quantity | Calculation | Full workflow |
|---|---:|---:|
| Detectors | 5 folds × 7 tails | 35 |
| Successful updates/detector | 100 epochs × 256 | 25,600 |
| Successful updates total | 35 × 25,600 | **896,000** |
| Original presentations/update | microbatch 2 × accumulation 8 | 16 |
| Original presentations total | 896,000 × 16 | **14,336,000** |
| CutPaste views/original | 3 | 3 |
| View presentations total | 14,336,000 × 3 | **43,008,000** |
| Epoch-boundary checkpoints | 35 × 100 | 3,500 (not actual per-attempt cadence) |
| Minimum research commits | 35 × (1 + 25,600) | **896,035** at no skips and 256 attempts/epoch |

AMP-skipped updates still consume eight microbatches, 16 originals, 48 views and one commit. Actual attempts/presentations/commits can therefore exceed successful-update arithmetic; the maximum depends on an `attempts_per_epoch` value not pinned here.

## 7. Resource estimates and uncertainty

These are source-derived calculations, not measured peaks. There is no defensible low/central/conservative whole-process RAM or VRAM peak estimate; both are **UNKNOWN**.

| Item | Calculation/input | Result and limit |
|---|---|---|
| Model parameter storage | 18,533,963 × 4-byte FP32 | ≈70.70 MiB; excludes buffers and allocator rounding. |
| FP32 gradients | up to parameter count ×4 bytes | ≈70.70 MiB theoretical; gradients persist across accumulation once created. |
| SGD momentum | up to parameter count ×4 bytes | ≈70.70 MiB theoretical after optimizer state creation. |
| One views batch | 2×3×3×380×380×4 | 10,396,800 bytes ≈9.92 MiB; host and then device, with other prefetched batches possible. |
| FP32 feature array, conservative row ceiling | 20,265 fold-fit rows ×1,792×4 | 145,259,520 bytes ≈138.53 MiB. A detector selects one class and so has fewer rows. |
| Float64 feature array, same ceiling | 20,265×1,792×8 | 290,519,040 bytes ≈277.06 MiB; conversion can overlap FP32 source. |
| One 1,792² float64 matrix | 1,792²×8 | 25,690,112 bytes ≈24.50 MiB per covariance or Cholesky matrix. Estimator/normalization scratch is additional and unknown. |
| Checkpoint | source cap | 256 MiB per slot/temp; actual file UNKNOWN; store cap ≈768 MiB plus metadata. |
| Full duration | no full detector timing | **UNKNOWN**; no extrapolation from two-update smoke. |
| Full peak host RAM | no full run; F3-I transient breach | **UNKNOWN**. |
| Full peak VRAM | no approved full research measurement | **UNKNOWN**; smoke peak not extrapolated. |

Likely peak points inferred from source: (1) B4 initialization during imports, checkpoint deserialization and device transfer; (2) six-view forward/backward with accumulated FP32 gradients and persistent momentum; (3) CPU checkpoint state coexisting with initialized trainer during resume; (4) feature concatenation and float64 Ledoit-Wolf/covariance/Cholesky; (5) worker startup/prefetch and checkpoint serialization. These are not measured peaks.

## 8. Resource guards and recommendations

| Resource/stage | Current guard evidence | Recommendation |
|---|---|---|
| Available physical RAM | F3-I launch floor 8 GiB. Launch sample 9,611,489,280 bytes; monitored low sample 8,552,411,136 bytes (below 8,589,934,592); final post-stop sample 9,599,590,400 bytes. | Keep the approved **8 GiB** minimum. Check before Python and monitor continuously through shutdown. Establish any extra margin from authorized measured peaks; do not lower the floor. |
| Free VRAM | F3-I launch floor 2 GiB; observed 2,913 MiB free. Research guard only checks PyTorch peak-reserved after CUDA setup/during work. | Keep **2 GiB free VRAM** before launch and recheck before model transfer. Record device-wide free/used and PyTorch allocated/reserved at each phase. |
| Disk | RecoveryStore checks free disk ≥320 MiB before each temp write; per-store cap ≈768 MiB. No aggregate 35-detector/output preflight. | Preflight aggregate stores, features, densities, scores, logs and headroom before any authorized run; retain per-commit guard. Measure actual file size/write time in an authorized bounded gate. |
| Worker startup | DataLoader is created after model initialization, with no host-RAM precheck at worker creation. F3R exercised CPU workers only. | In a separately authorized bounded worker-start gate, capture process tree/private memory and clean shutdown with exact config; do not alter worker count without methodology approval. |
| Checkpoint writes | Disk check is inside commit after initialization/training; no RAM guard around serialization. | Check disk prelaunch and per commit. Measure serialization RAM, size, duration, integrity, replace and resume under authorized evidence. |
| Duration/shutdown | Caller supplies wall-time budget; checked during microbatches/attempts, not an independent watchdog. Exception path rethrows; no explicit iterator shutdown `finally`. | After bounded evidence, set human-reviewed stage wall-time and independent supervisor stop/shutdown deadlines. Do not extrapolate from smoke. |

Research entry point reads/hashes metadata and checks CUDA availability/runtime before `budget.check`, then constructs/transfers B4; it has no built-in `GlobalMemoryStatusEx` or device-free-memory floor. Preflight must occur in a supervisor before launch and continue during initialization, not after model allocation.

## 9. Confirmed bottlenecks

1. **F3-I transiently crossed the RAM floor during B4 initialization.** The low sample was 37,523,456 bytes below 8 GiB; the process stopped before inference. This is the clearest observed resource blocker.
2. **No end-to-end research sweep exists in inspected code.** Research API is one fold/class at a time and shared Config requires smoke mode; orchestration across 35 detectors is absent.
3. **Research checkpoints serialize every attempt.** At least 896,035 commits under the stated no-skip/minimum-attempt calculation; serialization and verification cost are unmeasured.
4. **Full-covariance CPU density fitting is a separate host-memory stage.** It retains float64 features and full covariance/Cholesky; peak not measured.

“Bottleneck” means source-identified or historically measured pressure point; no throughput or full-run peak is asserted.

## 10. Confirmed / likely / unknown

### Confirmed

- B4 and 380×380 RGB are fixed; research trainer validates the shared configuration.
- Images stream through `Presentations`; metadata/path maps and feature arrays are retained as described.
- Loader config is batch 2, two workers, prefetch 2, pinned memory requested; accumulation is eight microbatches.
- One optimizer attempt presents 16 originals and 48 CutPaste views.
- Research commits every completed attempt using two 256 MiB slots and a bounded temp; resume selects newest valid slot.
- F3-I passed launch preflight, then transiently fell below 8 GiB while B4 initialized; inference was not reached. Final sample recovered after stop.
- F3-G cleanup found 18,087,936 allocated and 44,040,192 reserved. Residual allocation owners remain **UNKNOWN**.
- No actual B4/CUDA kill-and-resume recovery is established by inspected reports.

### Likely (source-based risk, not observed failure)

- Windows workers and prefetched/pinned batches increase host RAM during training.
- Feature concatenation and float64 fitting overlap CPU arrays and estimator scratch.
- Checkpoint serialization/resume can raise transient host memory and cumulative disk I/O.
- B4 activations are the principal uncertain VRAM component beyond parameters, gradients, momentum and inputs.

### Unknown

- Full research peak RAM/VRAM, per-worker private memory, B4 activation/workspace peak, serialization RAM peak and actual checkpoint size.
- Full-run duration/throughput, maximum AMP skips and actual commit count beyond the no-skip minimum.
- Aggregate storage for 35 detectors and successful Windows B4/CUDA kill-recovery/worker shutdown.
- Actual owners of the two residual CUDA allocations.

## 11. Minimum safe next steps

1. Human researcher reviews this audit and decides whether to approve methodology-preserving work to expose a full research sweep; smoke-only config must not be implicitly bypassed.
2. Technical reviewer independently reviews evidence and recommends PASS, FAIL or BLOCKED.
3. Codex may prepare a reviewable orchestration/preflight proposal; execution still needs human authorization under the existing responsibility matrix.
4. If authorized, run one bounded feasibility gate with exact B4, 380×380, current worker/batch/accumulation/AMP/optimizer/checkpoint settings. Monitor RAM, device-wide free VRAM, PyTorch allocated/reserved, stage peaks, disk, serialization, worker lifecycle and controlled shutdown. Stop at unchanged 8 GiB RAM or 2 GiB free-VRAM breach.
5. Demonstrate B4/CUDA restoration from a committed attempt in a separately authorized recovery gate before relying on interruption recovery.
6. Do not start the 35-detector sweep or Phase 4 without explicit human authorization after review.

**Bounded 256-update feasibility gate:** It should be considered as a separate human-reviewed proposal because it exercises one complete approved epoch and realistic checkpoint cadence for a detector. This report does **not** authorize that gate or execution. Current evidence cannot predict whether it passes the unchanged resource floors.

## 12. Hash and integrity record

SHA-256 for the source, configuration, reports and status inputs below was captured before writing this report and recomputed after; values matched. The two existing F3-G protected-hash manifests each list six protected artifacts (fold manifest, approved B4 checkpoint, and four F3 recovery evidence files); all six current hashes in each manifest matched its recorded baseline. `ml/phase3/model.py` was also inspected and its current hash is recorded below, but it was not one of the files in the initial pre-write hash set. The sole new file is this report. No inspected source/configuration/checkpoint/dataset/report/log or `PROJECT_STATUS.md` was modified. Hash strings are lowercase hexadecimal.

| Existing input | SHA-256 |
|---|---|
| `ml/phase3/config.py` | `41d04e37478cd3d8a7419d0528319305b413f64a71449b07b37b001932835347` |
| `ml/phase3/training.py` | `8b2e676a6c67589dc5ca7e3bb85b365399d1bfa3ae6268940b64f59572673da1` |
| `ml/phase3/transforms.py` | `fc51467105ed9bacae5c74faaf7eda6afb62e05a3afc48cb8f845b3848e21e1a` |
| `ml/phase3/partitions.py` | `2b1594f0ccf40cf9730b140dd90ab3c7c5cd0505d3c8a170096b88be7f42e478` |
| `ml/phase3/stages.py` | `bd70e090e47e255c4a2945d547a17bf803c6b73763118066b45f8f2b2d7ea1dc` |
| `ml/phase3/density.py` | `b79a7ea1e2476dbb5d60fd45b639aceac95fb979d6492270bb9474bb1917f8eb` |
| `ml/phase3/aid.py` | `82be1076592c9bd28c614f3471b677ecd4a3420b5df79eead0270270ea7b8cbb` |
| `ml/phase3/sampling.py` | `abdcf362e17c460ac13a2e9c390617307597bcbabd6f3a94dd500338436e3c8f` |
| `ml/phase3/records.py` | `edba1b101ef758b24a9187b5d1b7534615852633a6850b6ba6abe543bd90ecf2` |
| `ml/phase3/run.py` | `af312eb7385cac3866246548f7461675ab02299bd8d41a0d14a366b604f8c6e2` |
| `ml/phase3/model.py` (post-inspection record) | `4b0d94a844233646b2b98e5957b5f777808acf3bc5cfa817b8b9985d0ef3f8b6` |
| `ml/phase3_research/checkpoints.py` | `56fc7283bf732f53dfdb298909bb7e5f7483868bacdf9b870c68edd471c532e8` |
| `ml/phase3_research/training.py` | `b9f8ecd81a6a236a39e588fde4ac3a36139b0ec34a0462a30e7ec9ba6dfd288e` |
| `ml/phase3_research/run.py` | `b56c2f725c6ca106b16d3a8e28f02f1cc66330a5b6318d8460a48d2463eb403b` |
| `runs/phase3/verification/bounded_config.json` | `d33b29481014679d765172a6f40ac6a8fca13a7b473eb7cd8350a069a31eebe9` |
| `docs/PHASE3_GATE_B_PLAN.md` | `3b10672d5f0eda97b05d9b2df3cab3a4a26469b4707b6863b0a2c225954300a0` |
| `docs/PHASE3_GATE_C_REPORT.md` | `b9b8bfee061f6d0492408d4ab05416ff6f825fc417c73afbfe494846df1656dc` |
| `docs/PHASE3_GATE_F_REPORT.md` | `3af00ec6985f49100f34be8f45fc3ca1353d530019459dbc9ae7fb27c470b8c6` |
| `docs/PHASE3_GATE_F3_REPORT.md` | `1feed18f953e22e3bea59bf3ca79d998f34ac7211f9935910a6f04fe5c4e17af` |
| `docs/PHASE3_GATE_F3R_REPORT.md` | `033eb59951553080d50f9fc8ed9af2cd2e7a0878e6a61af12cc8bb32f854401d` |
| `docs/PHASE3_GATE_F3G1_REPORT.md` | `0f8c4048c03326d380fb15e2024a3b5868f9fbe486249da9a3d81124130fe321` |
| `docs/PHASE3_GATE_F3G2_REPORT.md` | `c70d267006eef0ec5a2cdd3cea1d10836dc308776364591bf67da4753c98ebef` |
| `docs/PHASE3_GATE_F3H_PREFLIGHT_FIX_REPORT.md` | `66b2e45861d750ddb486c6f8bfc94a24ca2b349d98280a3f3c056bccb6996968` |
| `docs/PHASE3_GATE_F3I_REPORT.md` | `dd3f210b2cc229e355a58b920b29df56b0b29b92cbfa2a94443add0e4dd7bd9a` |
| `docs/PHASE3_RUNBOOK.md` | `34e3897c16196cea4e4c00f01343f0e91519fb5fe99da4d0721fb3bbe8b0c5f9` |
| `PROJECT_STATUS.md` | `a939e68537156092b628aae0e708cddb2373b74be7e2dc498364265d719b0f43` |

F3-I’s report and monitor records establish the transient breach; the later post-stop recovery sample does not negate it. No speculative owner is assigned to either residual CUDA block. **Stop for human review.**
