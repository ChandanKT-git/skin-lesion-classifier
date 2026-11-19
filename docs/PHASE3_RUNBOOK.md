# Phase 3 bounded execution

This is the approved CutPaste-3Way/EfficientNet-B4 reconstruction, not a verified recovery of the target authors' detector. Phase 1/2 functionality remains unchanged. Research training, five-fold sweeps and all later phases are disabled in this CLI.

## Interfaces and identities

`ml.phase3.config.Config` contains immutable scientific/training settings. `partitions.read_partition` reads and verifies the approved manifest and original training labels without rebuilding folds. `transforms.Presentations` returns presentation keys and aligned base/normal/scar views. `model.Detector` loads every ImageNet key strictly before replacing the classifier. `training.ShuffledCycle` and `Trainer` implement consumption, committed-attempt state and bounded training. `density.Gaussian` fits full Ledoit-Wolf covariance and scores via Cholesky on independently L2-normalized float64 feature vectors. `records` reuses the existing content-cache utilities. `aid` preserves raw equation weights separately from probabilities; `sampling.sample_epoch` implements NV-once plus tail replacement draws. `stages` supplies independent operations; `run` validates explicit CLI inputs and never chains them.

The CLI requires stage outputs strictly inside `runs/phase3/`. Existing incompatible stage outputs are preserved by the unchanged shared cache utility under that stage's `cache_history`; verified hits perform no model training. Incompatible checkpoints are not overwritten. Explicit resume accepts only locally produced/trusted S2 pickle checkpoints and validates identities before restoring them. Never load an untrusted training checkpoint. Image content, approved fold membership, exact subset, implementation, configuration, runtime/device and model/density content enter identities. Smoke artifacts cannot satisfy research identities. CUDA memory probes cannot authorize CPU/CUDA interchange implicitly.

## Explicit commands

Run from the repository root. Each command is a separate invocation; there is no `all` command. The commands below use the recorded fold-0 MEL smoke membership. `verification/selection.json` records the selection rule, IDs and full eligible class counts. `mel2.json` is the first two of the eight MEL IDs in `mel8.json`. `nv8.json` contains membership only; these NV images are not decoded or scored.

The fixed approved manifest SHA-256 is `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813`. It must match the manifest supplied on the command line; never replace it with an automatically accepted hash from an unknown manifest.

Use these PowerShell variables for the commands below:

```powershell
$p3 = 'runs/phase3/efficientnet_b4/smoke_fold0_MEL_scale1024'
$cfg = 'runs/phase3/verification/bounded_config.json'
$init = 'runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth'
$approved = '959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813'
```

S0 resolves weights only when `--download` is explicitly supplied; otherwise missing weights fail. No image decoding or optimizer update occurs:

```powershell
.venv/Scripts/python.exe -m ml.phase3.run S0 --config $cfg --initialization $init --download --out "$p3/S0" --seconds 600 --max-vram-bytes 3000000000
```

S1 requires the passing S0 artifact and discards its full-fine-tuning probe model after one six-view backward pass, with no optimizer step:

```powershell
.venv/Scripts/python.exe -m ml.phase3.run S1 --config $cfg --initialization $init --s0 "$p3/S0" --out "$p3/S1" --fold 0 --class-name MEL --ids runs/phase3/verification/mel2.json --manifest-sha256 $approved --seconds 600 --max-vram-bytes 3000000000
```

S2 requires the matching S0/S1 artifacts. It stops at two successful updates (one head-only, one fine-tuning) or four attempts, whichever occurs first; failure to reach two successes returns failure. Every attempt consumes sixteen original presentations/eight microbatches; skipped AMP attempts do not advance successful-update counters. Attempt checkpoints contain complete model/optimizer/scheduler/scaler/RNG/cycle state. `--resume <trusted-attempt.pt>` explicitly restores a committed boundary with the same identities, preferably in a fresh stage directory; it does not reset caps.

```powershell
.venv/Scripts/python.exe -m ml.phase3.run S2 --config $cfg --initialization $init --s0 "$p3/S0" --s1 "$p3/S1" --out "$p3/S2_verified" --fold 0 --class-name MEL --ids runs/phase3/verification/mel8.json --manifest-sha256 $approved --seconds 600 --max-vram-bytes 3000000000
```

S3 requires the explicit passing S2 checkpoint and the same eight permitted fit IDs. It performs FP32 unaugmented inference, full 1792-dimensional Gaussian fitting and raw scoring, with no training:

```powershell
.venv/Scripts/python.exe -m ml.phase3.run S3 --config $cfg --initialization $init --s0 "$p3/S0" --s2 "$p3/S2_verified" --out "$p3/S3" --fold 0 --class-name MEL --ids runs/phase3/verification/mel8.json --manifest-sha256 $approved --seconds 600 --max-vram-bytes 3000000000
```

S4 requires **seven existing compatible S3 artifact directories**, one per tail, and an explicit NV membership list. Supply them using `--s3 <MEL-dir> <BCC-dir> <BKL-dir> <AKIEC-dir> <SCC-dir> <VASC-dir> <DF-dir>`. It creates one ID-only sampler epoch with at most eight NV IDs and 64 total positions. It never creates missing tail models. The currently authorized real-data smoke has only one detector; missing other tail artifacts are a blocker, not permission to train them. Synthetic artifact-only integration tests cover the seven-class interface without additional real models.

## Numerical/resource policy

Scoring uses `u_i=h_i/||h_i||_2` independently per image, before both fit and query. This declared reconstruction is not an unnormalized-feature Mahalanobis method. Reject invalid/zero norms, nonfinite or degenerate density fits, non-SPD covariance and factorization failure. No ridge/PCA/diagonal fallback or score standardization. AID uses exactly `exp(-abs(score-class_median))`; numerical underflow fails rather than changing the formula. Authoritative float64 raw weights and derived probabilities are stored separately.

The initial S1 probe at default GradScaler scale 65536 failed its finite-loss/gradient check. That run was preserved and did not authorize S2. The explicitly selected bounded configuration uses initial scale **1024** with the same FP16 training, B4, resolution, dimensions, batch/accumulation and scientific method. This is a recorded numerical setting, not automatic method adaptation. Successful lower-scale probes were regenerated after the seed/RNG and device-identity corrections, before any optimizer updates. Every earlier artifact remains preserved; only current matching artifacts are accepted.

Model initialization uses `21 + 1000*fold + 100*canonical_class_index`; data-order and presentation augmentation use separate stable derived streams. Augmentation seeds only the CPU generator inside an isolated context, preserving CUDA model RNG state. Shuffled passes are without replacement within a pass and carry across logical-epoch boundaries. Tiny classes wrap and reshuffle; repeated presentations receive fresh keyed views. Resume commits consumption only at completed optimizer-attempt boundaries, not at worker-prefetch positions.

Stage reports record device, elapsed time, process peak CPU working set, GPU peak allocated/reserved memory, image/presentation/view/update counts and identities. Peak CPU working set is process-wide, not an isolated allocator measurement for a single function. Wall-time checks surround bounded work and occur between microbatches; an individual kernel or covariance call is not asynchronously preempted. Failures return a nonzero status and do not invoke another stage.

The 896,000-update research recipe is configuration metadata only. Smoke success does not establish convergence, segmentation accuracy, clinical anomaly validity, complete dataset coverage or scientific fidelity. Stop for human review after bounded validation.
