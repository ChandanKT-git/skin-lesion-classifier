# Phase 3 Gate F1: research checkpoint-store reliability

**Result: PASS for the synthetic, single-host checkpoint-store tests described below; research execution and end-to-end resume remain BLOCKED.** This gate does not approve research training, the 256-update feasibility experiment, or Phase 4.

## Scope and implementation

Reviewed the Gate B checkpoint and replay requirements, the existing smoke trainer and stage publication, the Gate F draft and the research trainer's state contract. Changed only `ml/phase3_research/checkpoints.py` and added focused tests. The smoke trainer and research orchestration were not changed. No model, CUDA device or training image was initialized, and no training or scoring occurred.

The revised v2 store requires a dedicated directory with an exact ownership marker. It rejects legacy v1/unowned directories instead of modifying them. A checkpoint is a single file containing a versioned header, SHA-256 of the serialized payload, explicit metadata and trainer state. It writes and fsyncs a fixed store-owned temporary file, verifies its checksum and structural state, then atomically replaces one of two slots. It verifies the resulting slot. Before replacing a slot it retains the newest compatible, validated slot; the oldest valid or an invalid slot is the replacement target. Readers and writers take the same nonblocking OS file lock. A killed process releases its OS lock; subsequent lock attempts may need a short retry on Windows.

The store checks supplied detector/class/fold, configuration, fit, manifest, initialization, implementation and runtime identity values for exact compatibility. It checks the research schema, required model/optimizer/scheduler/AMP scaler/RNG/cycle state, attempt history, phase, successful/skip/microbatch counts, presentation cursor and an explicit no-pending-accumulation flag. A skipped AMP attempt can be a committed boundary: it advances the attempt/data cursor but not the successful-update count. These checks establish structural consistency, not that caller-supplied hashes accurately represent inputs or that every tensor and optimizer parameter can be loaded into the eventual real trainer.

## Failure scenarios and observed behavior

| Scenario | Result and behavior |
|---|---|
| Normal writes and retention | PASS: after three commits, recovery selected attempt 3 and slots contained attempts 2 and 3; the temporary file was absent. |
| Write failure before replacement | PASS: injected serialization failure and a partial-write disk-full failure removed the temporary file and preserved the last good slot. |
| Failure at replacement | PASS: injected replacement failure retained the prior valid slots and removed the temporary file. |
| Failure after replacement | PASS: injected failure during post-publication verification left the earlier known-good slot intact; recovery selected the newly valid slot. |
| Stale partial temporary file | PASS: the next locked commit removed the fixed, reserved temporary file; an unrelated historical file in the directory remained unchanged. A failed process may leave this temporary file until the next commit. |
| Corrupt newest slot | PASS: SHA-256 mismatch was rejected; recovery selected the older compatible slot. A later commit replaced the invalid slot while retaining that older good copy. |
| Valid checksum, invalid state | PASS: a payload with a recomputed checksum but missing CUDA RNG state was rejected and recovery selected the previous slot. |
| No valid slot | PASS: recovery failed and commit refused to overwrite the existing invalid slot; operator inspection is required. |
| Wrong metadata or identity | PASS: incompatible metadata cannot be recovered or overwrite the only existing incompatible slot; bad trainer identity and invalid metadata are rejected. |
| Incomplete or uncommitted state | PASS: pending accumulation, missing RNG or optimizer data, inconsistent cursor and partial microbatch counters were rejected. A complete skipped-attempt boundary was accepted. |
| Disk preflight and size limit | PASS: simulated insufficient space prevented publication; a deliberately oversize serialization failed during bounded writing, removed the partial file and retained the good slot. |
| Concurrent writer | PASS on this Windows host: a second process was rejected while another process held the lock. After terminating the lock holder, retry acquired the released lock and committed successfully. |
| Unowned directory | PASS: store creation refused it and left the existing historical file untouched. |

The first unrestricted test run reported **16 passed, 2 failed**: one test reduced the read limit below the existing slot size, and the immediate Windows lock reacquisition failed after process termination. The corrected test keeps the existing slot valid and retries lock acquisition; the subsequent intermediate run exposed PyTorch masking the intended size-limit exception, which was corrected. The final expanded run passed.

## Storage and concurrency policy

Each complete slot, including header, is capped at **268,435,456 bytes (256 MiB)**. The store permits at most two slots plus one bounded temporary payload, a fixed 41-byte ownership marker and a one-byte lock file: **805,306,410 bytes (768 MiB plus 42 bytes)** of store-owned logical file contents. Unrelated files, filesystem allocation overhead and backups are outside this bound. The store requires at least one slot limit plus a **64 MiB free-space reserve** before each write; free-space checks do not reserve space against other processes, so a later disk-full error must still be handled. Only the reserved temporary path and alternating slots in the dedicated owned directory are replaced or removed; no historical project artifacts are automatically deleted.

The OS lock covers validation, cleanup, preflight, serialization and publication, as well as reads. Contending operations fail with `StoreBusy`; callers must retry explicitly. The lock is for cooperating processes on one host and filesystem; it does not protect against noncooperating writers or guarantee network-filesystem locking semantics. It is not a distributed lock.

## Validation and limits

Final command:

```powershell
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider tests/test_phase3_research_checkpoints.py --basetemp runs/phase3/verification/gate_f1_unrestricted_complete_20261118
```

**20 passed in 24.35 seconds; 0 failed.** The sandboxed attempt was interrupted after temporary-directory permission errors; the complete test runs used approved unrestricted execution. `ruff check --no-cache ml/phase3_research/checkpoints.py tests/test_phase3_research_checkpoints.py` passed. Tests use synthetic CPU state and temporary directories; they do not train or load a model.

Remaining limits: atomic replacement and file fsync were exercised using injected failures, not a physical power-loss test; directory-entry durability after power failure is not guaranteed by these tests, especially on Windows. SHA-256 detects accidental corruption but does not authenticate data. `torch.load(..., weights_only=False)` can execute pickle code: open only trusted locally generated stores. Full runtime/configuration/fit identity construction is a future orchestration responsibility, and the store does not independently recompute those provenance claims. Full B4/CUDA checkpoint size, scheduler/scaler interoperability, actual interruption/restart equivalence, worker prefetch and augmentation replay remain untested and require their separately authorized gate. Research orchestration remains disabled.
