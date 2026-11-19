# Phase 3 Gate F3 — blocked at preflight

**Result: BLOCKED.** The mandatory `docs/PHASE3_GATE_F2_REPORT.md` was absent. The prior F2 conversation reported 36 passing focused tests and unverified real B4/CUDA recovery. This records the available evidence without creating or replacing the required historical report. No CUDA model or training process was launched.

## Preflight

- Workspace: `C:\Users\Shivadharushni M\Desktop\Syn`. Git resolved to the parent user-profile repository, `C:/Users/Shivadharushni M`. Paths in this report are relative to the workspace.
- `Get-FileHash` verified `data/processed/isic2019/fold_manifest.csv` as `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813`.
- `Get-FileHash` verified `runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth` as `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`. The verified smoke S0 metadata identifies the same digest and the `EfficientNet_B4_Weights.IMAGENET1K_V1` enum.
- Read-only inspection of the Gate B, F and F1 requirements, research code, and focused test definitions confirmed the intended contract. The separate research entry point requires explicit fresh or resume selection. It takes the complete requested class from verified outer-fit rows, verifies source-image bytes and uses the Gate F1 `RecoveryStore`. Fresh/resume behavior and real-data selection were not exercised in F3.
- Fold 0 MEL was the candidate. Its smoke checkpoint and scoped cohort are incompatible with the research recovery format and full-class stream. The approved ImageNet initialization is reusable. No F3 cohort was finalized, no input IDs were presented, and no store was created.
- The store's source defines a 256 MiB slot cap, a 64 MiB free-space reserve, and a total store-owned logical contents cap of 805,306,410 bytes. These are configured limits. Actual checkpoint sizes, filesystem allocation overhead and checkpoint I/O were not measured.

## Hardware snapshot

`nvidia-smi` reported the RTX 3050 under driver 572.40, 4,094 MiB total and 102 MiB used (3,992 MiB implied free), 54 °C, and 17% utilization. Cursor was the only process listed in that snapshot. The workspace volume reported 26,674,003,968 available bytes. `Get-CimInstance Win32_OperatingSystem` was denied, so physical RAM was not verified. This snapshot does not establish training headroom.

## Acceptance

| Criterion | Result | Evidence or blocker |
|---|---|---|
| Manifest and initialization fingerprints | PASS | Both exact digests matched. |
| Mandatory Gate F2 report and execution preflight | BLOCKED | Required report absent. RAM query denied. |
| Verified research membership and exact input IDs | BLOCKED | Candidate fold 0 MEL only. No F3 membership run. |
| CUDA model initialization | BLOCKED | No model process launched. |
| Actual CUDA training and accounting | BLOCKED | Zero F3 attempts, updates, skips, and presentations. |
| Checkpoint persistence, sizes, checksums and I/O timings | BLOCKED | No F3 generations written or read. |
| External termination and fresh-process restoration | BLOCKED | No training PIDs or interruption boundary. |
| Training continuation and replay | BLOCKED | No restored state, subsequent step, or presentation comparison. |
| Uninterrupted control and numerical equivalence | BLOCKED | No control or interrupted arm. No comparisons or thresholds applied. |
| Runtime resource measurements | BLOCKED | Preflight snapshot only. No initialization, update, recovery, peak-memory or post-run measurements. |
| Full-epoch feasibility | NOT TESTED | Outside Gate F3. |

Executed read-only preflight commands: `Get-Location`, `git rev-parse --show-toplevel`, `Get-Item`, `Get-FileHash`, `rg`, `Get-Content` for local metadata, `nvidia-smi`, `Get-CimInstance`, and `DriveInfo.AvailableFreeSpace`. No F3 test suite or training commands ran. Historical artifacts and source were preserved. Gate G, full training, scoring, AID, sampling and Phase 4 were not started.

## Preflight remediation — 2026-11-18

The table below supersedes the initial preflight observations above. F3 execution remains pending separate authorization.

| Preflight item | Result | Evidence |
|---|---|---|
| Gate F2 report availability and evidence consistency | PASS | The [reconstructed F2 report](PHASE3_GATE_F2_REPORT.md) is available. The original terminal output records **36 passed in 18.44 s**. Collection of the same five test files found **36 tests in 2.61 s**. Ruff and the original two-module mypy check passed again. The original report, standalone F2 logs and per-test timings were unavailable. |
| Approved fold manifest SHA-256 | PASS | `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813` |
| Approved B4 initialization SHA-256 | PASS | `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`. The S0 descriptor agrees on the digest and ImageNet V1 enum. |
| CUDA device visibility | PASS | `nvidia-smi` at 08:40:20.533 local showed the RTX 3050 A Laptop GPU, driver 572.40, 4,094 MiB total, 3,788 MiB reported free, 106 MiB reported used, 54 °C, and 14% utilization. Cursor was the only entry in the compute-app snapshot. PyTorch 2.11.0+cu128 reported CUDA available using the NVML-based availability setting and reported its CUDA runtime as uninitialized. |
| Read-only physical RAM measurement | PASS | Windows `kernel32!GlobalMemoryStatusEx` via Python `ctypes`. See both measurements below. |
| Training RAM headroom | BLOCKED | The latest snapshot showed about 5.53 GiB available, below the earlier Gate D1 pre-stage floor of 6 GiB. The D1 floor is a historical reference. These snapshots do not establish F3 training headroom. |
| Disk availability and store capacity preflight | PASS | `shutil.disk_usage` reported 26,655,330,304 free bytes on the volume containing `runs/phase3` against the store's 335,544,320-byte write preflight minimum. The configured cap is 805,306,410 logical bytes per store, including both slots, the bounded temporary payload and store metadata. No store was opened for writing. |
| Research configuration and static checkpoint compatibility | PASS | Configuration imports and source inspection verified 380px, CUDA FP16 AMP with initial scale 65,536, microbatch 2, accumulation 8, two workers, and 5,120 / 20,480 successful updates by stage. The entry point requires explicit fresh/resume selection and uses the existing Gate F1 store. The trainer and store agree on `research-1`, metadata and committed-state checks. Smoke recovery artifacts are incompatible. The approved pretrained initialization is compatible by fingerprint. |
| Fold 0 MEL candidate membership | PASS | Approved partition and source-image verification found 20,265 outer-fit rows, including 3,618 eligible MEL images. MEL counts in manifest test folds 1–4 were 904, 905, 904 and 905. Each selected JPEG matched its manifest hash. The fold/class seed is 121. Ordered-ID identity is `3532c08b95c9c8e3b95d38c84b9b31dbf0a34e6238dfa0ed79c133c2d8d42e0a`; fit identity is `09fa577f376256d9176caac243aa28007cf32232c0a13571f31374109a32bce3`. No input presentations were generated. |
| Real CUDA checkpoint compatibility and restore | BLOCKED | Requires an authorized F3 run to establish serialized size, actual runtime identity compatibility and successful state restoration. |

| Timestamp (local, UTC+05:30) | Total physical RAM (bytes) | Available (bytes) | Used (bytes, total minus available) |
|---|---:|---:|---:|
| 2026-11-18 08:40:35 | 16,780,754,944 | 5,782,355,968 | 10,998,398,976 |
| 2026-11-18 08:41:36 | 16,780,754,944 | 5,934,022,656 | 10,846,732,288 |

The first mypy invocation with `--cache-dir NUL` returned a mypy internal error. The original F2 command with the normal cache configuration passed. Pytest ran in collection-only mode with its cache plugin disabled. The partition check read original training labels and verified JPEG bytes without decoding or augmentation. No EfficientNet-B4 instance, training or scoring, checkpoint writes, or recovery simulation occurred. The execution criteria and full-epoch feasibility remain untested.

## Authorized execution — blocked by the final RAM check

On 2026-11-18 the initial execution preflight passed. Immediately before calling the research entry point, the control worker measured **6,363,959,296 bytes (5.93 GiB) available**, 78,491,648 bytes below the required 6 GiB. It exited with code 1 before model or CUDA initialization. The supervisor confirmed the exit at 08:57:00.799960 local time and stopped. The interrupted and resumed arms were never launched.

| Snapshot (local, UTC+05:30) | Total RAM (bytes) | Available RAM (bytes) | Used RAM (bytes) | Free disk (bytes) |
|---|---:|---:|---:|---:|
| Initial, 08:55:07 | 16,780,754,944 | 6,893,387,776 | 9,887,367,168 | 37,394,436,096 |
| Supervisor launch, 08:56:51.001926 | 16,780,754,944 | 7,110,475,776 | 9,670,279,168 | 37,392,629,760 |
| Worker final check, before exit at 08:57:00 | 16,780,754,944 | 6,363,959,296 | 10,416,795,648 | 37,387,915,264 |
| After supervisor exit | — | — | — | 37,386,301,440 |

RAM was measured with `GlobalMemoryStatusEx`; used RAM is total minus available. Disk exceeded the store's 335,544,320-byte free-space minimum each time. Nine supervisor GPU samples showed 4,094 MiB total, 3,800 MiB reported free, 94 MiB reported used, 54 °C and 15–23% utilization. These are device-level startup samples. No PyTorch allocation or reservation peaks, training temperatures or throttling observations were obtained.

The manifest and initialization SHA-256 digests were rechecked and matched the exact values above. The selected configuration was fold 0 MEL with the verified 3,618-image outer-fit membership. No sampler or loader was constructed and the exact set of presented input IDs is empty. Attempt, success, skip, original-presentation and view counts are all zero. No checkpoint generation, slot, size, checksum, write duration or read duration exists for this execution.

The planned comparison used bitwise equality for tensors and augmentation outputs, exact state and identifier comparisons, four target successes and eight maximum attempts per arm. The interrupted arm additionally had a four-attempt cap before the second success and another four-attempt cap after recovery. The experiment harness was added under the run directory only. Its syntax was checked; only its launch guard and supervisor exit handling were exercised. No production trainer, model, smoke, or store code was edited.

Execution command:

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3_20261118/recovery.py
```

Supervisor PID **2108** spawned control worker PID **9720**. The worker exited on its own due to the RAM guard. This is not evidence of external termination or fresh-process recovery. The worker reported `RuntimeError: Final launch RAM or disk floor failed: {'ram_total': 16780754944, 'ram_available': 6363959296, 'ram_used': 10416795648, 'free_disk': 37387915264}`. The supervisor reported `RuntimeError: Stopped at control, exit 1; see control.log`. No OOM occurred and no retry was performed. Evidence is in [control.log](../runs/phase3/gate_f3_20261118/control.log), [supervisor.jsonl](../runs/phase3/gate_f3_20261118/supervisor.jsonl) and [recovery.py](../runs/phase3/gate_f3_20261118/recovery.py).

| Execution acceptance criterion | Result |
|---|---|
| Approved fingerprints, fold/class verification and disk preflight | PASS |
| Available physical RAM ≥6 GiB immediately before initialization | FAIL |
| CUDA model initialization and timing | BLOCKED |
| Actual CUDA training, resource peaks and update accounting beyond zero | BLOCKED |
| Initial and subsequent checkpoint persistence and checksum verification | BLOCKED |
| External interruption at a committed boundary | BLOCKED |
| Fresh-process checkpoint restoration and restored-state comparison | BLOCKED |
| Subsequent training continuation | BLOCKED |
| Uninterrupted control versus resumed numerical and presentation equivalence | BLOCKED |
| Full-epoch feasibility | NOT TESTED |

## Reauthorized execution — control failed during DataLoader startup

**Result: FAIL.** The RAM and disk startup checks passed. The approved B4 model initialized on CUDA, and the Gate F1 store committed and read back the initial state. The first training attempt failed before a microbatch was delivered when Windows denied the DataLoader multiprocessing pipe. Neither further arm was launched.

### Preflight, scope and tolerances

- Control worker preflight at 09:00:27.231410 local (UTC+05:30) measured 6,618,034,176 bytes available (6.16 GiB), 16,780,754,944 total, and 10,162,720,768 used. Free disk was 37,380,890,624 bytes, above the 335,544,320-byte store minimum. After exit there were 37,297,270,784 free bytes.
- Both approved SHA-256 values were reverified: manifest `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813` and initialization `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`.
- Fold 0 MEL, seed 121, and the approved 3,618-image ordered outer-fit membership were used. The exact eligible IDs are preserved in [control_membership.json](../runs/phase3/gate_f3_20261118_retry/control_membership.json). No batches reached the trainer, so the set of consumed presentation IDs is empty. Although the attempt staged entries in memory, the recovered attempt-zero cursor is unchanged.
- The run reused the predeclared bitwise tensor and augmentation comparison, exact non-tensor state comparison, four successful updates per arm and eight maximum attempts, with a four-attempt cap per interrupted segment. No configuration, source or store safeguards were changed. Command: `.venv/Scripts/python.exe -B runs/phase3/gate_f3_20261118_retry/recovery.py`.

### CUDA and checkpoint evidence

| Measurement | Observed |
|---|---|
| B4 strict load / CUDA transfer plus synchronization | 0.509 s / 0.317 s |
| Worker startup through model initialization | 25.239 s |
| Peak PyTorch CUDA allocation / reservation before first attempt | 75,167,232 / 90,177,536 bytes |
| Supervisor observations, 26 samples | GPU total 4,094 MiB, free 3,644–3,801 MiB, utilization 6–28%, temperature 53–56 °C. Lowest sampled available RAM 6,270,341,120 bytes. |
| Available / used RAM at verified commit | 6,270,312,448 / 10,510,442,496 bytes |
| Checkpoint generation / slot / size | Attempt 0 / slot 0 / 75,045,284 bytes |
| Store commit / additional checksum-verified recovery read | 0.616 s / 0.130 s |
| Committed counters | Stage A, epoch 0, 0 completed attempts, 0 successful and skipped updates, 0 presentations and views |

Payload SHA-256 from the verified store envelope: `a4e52643b715ddc101a711d57cb98637131017d6f121097c94a0f0a1a3c2b5c9`. Whole-file SHA-256: `bf92cbe15a70609c926fb03effc9fcb5c84a48ecae237c7f06da6afdebe51de7`. The in-process readback matched the initial live state's canonical hashes for model parameters and buffers, optimizer, scheduler, scaler, Python/NumPy/CPU/CUDA RNG, cycle, configuration, progress, and ordered membership. This verified persistence and initial state readback. It did not exercise fresh-process restoration. No update duration, peak training memory, thermal throttling, or AMP overflow could be measured. No OOM was observed.

### Failure and disposition

Supervisor PID 21912 recorded the spawned launcher as PID 11484. The training worker logged PID 3604. The launcher exited with code 1 at 09:00:52.034008 local after the worker traceback. Neither PID was present at the subsequent process check. No external termination was issued. The PID distinction will matter for any later interruption test because terminating the launcher alone would not prove termination of the training worker.

The traceback ends at `multiprocessing.connection.Pipe` calling `_winapi.CreateFile` with `PermissionError: [WinError 5] Access is denied`. It occurred during the approved two-worker DataLoader's queue creation. The source of the Windows denial was not independently established. The supervisor stopped on the failure. No retry, workaround, DataLoader change, or recovery simulation was performed. The verified slot remains in the new run directory. See [control.log](../runs/phase3/gate_f3_20261118_retry/control.log), [control.jsonl](../runs/phase3/gate_f3_20261118_retry/control.jsonl), and [supervisor.jsonl](../runs/phase3/gate_f3_20261118_retry/supervisor.jsonl).

| Acceptance criterion | Result |
|---|---|
| RAM and disk startup checks, fingerprints and approved membership | PASS |
| CUDA B4 model initialization | PASS |
| Checkpoint persistence | PASS for attempt zero only |
| Actual CUDA training and two successful updates before interruption | FAIL |
| External interruption after a successful committed boundary | BLOCKED |
| Fresh-process checkpoint restoration and complete restored-state comparison | BLOCKED |
| Training continuation and two further successful updates | BLOCKED |
| Numerical equivalence and presentation replay at the three required boundaries | BLOCKED |
| Full-epoch feasibility | NOT TESTED |

Gate G and later work were not started.

## Outside-sandbox retry — stopped during provenance preflight

**Result: BLOCKED before CUDA initialization.** The supervisor's expected digest for the historical `control.jsonl` omitted one character. The independent hash check reproduced the originally recorded digest, and the old attempt-zero checkpoint and all original logs remained intact. The harness literal was corrected and checked against the on-disk digest. The corrected supervisor was not relaunched after the failed preflight.

Command, run from `C:\Users\Shivadharushni M\Desktop\Syn` with command-scoped approval to execute outside the restricted sandbox:

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3_20261118_unrestricted/recovery.py
```

The executable was `C:\Users\Shivadharushni M\Desktop\Syn\.venv\Scripts\python.exe`, using the project `.venv` and 64-bit CPython 3.13.3 from `C:\Python313`. The supervisor and CPU probes ran in the approved outside-sandbox context. The GPU and file hash queries were read-only preflight commands. No training worker or recovery process was launched.

| Preflight check | Result | Evidence |
|---|---|---|
| Manifest and B4 initialization SHA-256 | PASS | Independent hashes matched both approved digests listed above. |
| Historical artifacts preserved | PASS | Slot whole-file SHA-256 remained `bf92cbe15a70609c926fb03effc9fcb5c84a48ecae237c7f06da6afdebe51de7`. All three log hashes matched the pre-F3-R records. In particular, `control.jsonl` was `adb77d82420439bdaf5ef134532f54dc27c8b2252812fece7ef2ad4ec8b1e2e1`. |
| Supervisor provenance guard | FAIL | Expected `adb77d82420439bda5ef134532f54dc27c8b2252812fece7ef2ad4ec8b1e2e1`, missing the `f` after `bda`. The baseline preflight printed `RuntimeError: Preflight digest mismatch: ...\gate_f3_20261118_retry\control.jsonl` and exited 1 at 09:11:59.296729 local. The supervisor propagated the nonzero exit and exited 1. |
| RTX 3050 visibility | PASS | Read-only NVIDIA SMI showed RTX 3050 A Laptop GPU, 4,094 MiB total, 3,801 MiB free, 52 °C and 23% utilization. |
| RAM and disk startup snapshot | PASS | At 09:11:45.783963 local (UTC+05:30), Windows reported 7,339,433,984 bytes available, 16,780,754,944 total and 9,441,320,960 used. Free disk was 37,260,435,456 bytes against the 335,544,320-byte minimum, and 37,255,520,256 bytes after exit. The model-stage RAM recheck was not reached. |
| Outside-sandbox two-worker startup | PASS | CPU probe exit 0. Plain spawn child exited 0, both minimal DataLoader workers returned batches, and project workers 19996 and 22552 returned eight batches, 16 synthetic presentation IDs and 48 bitwise-verified CPU views. PyTorch warned that pinned memory was unused with CUDA hidden. |
| Current checkpoint compatibility | BLOCKED | The provenance guard stopped before the historical checkpoint could be read and checked against the current runtime and configuration. No attempt-zero copies were created. The intended approach was to validate the original and clone its state through the Gate F1 store into separate control and interrupted stores, then explicitly resume both. |

Fold 0 MEL remained the selected experiment. This retry consumed zero real image IDs or views and completed zero attempts, successful updates, or skips. There were no new checkpoint generations, checksums, sizes, or I/O timings, and no CUDA training memory, initialization time, or recovery time measurements. The comparison criterion remained bitwise equality.

| Execution criterion | Result |
|---|---|
| CUDA B4 initialization in this retry | BLOCKED |
| Actual CUDA training | BLOCKED |
| New checkpoint persistence | BLOCKED |
| External training-process interruption | BLOCKED |
| Fresh-process restoration and state comparison | BLOCKED |
| Training continuation and numerical equivalence | BLOCKED |
| Full-epoch feasibility | NOT TESTED |

The launcher, worker probe and failed baseline command evidence is preserved in [supervisor.jsonl](../runs/phase3/gate_f3_20261118_unrestricted/supervisor.jsonl), [cpu_workers.log](../runs/phase3/gate_f3_20261118_unrestricted/cpu_workers.log) and [baseline_preflight.log](../runs/phase3/gate_f3_20261118_unrestricted/baseline_preflight.log). No production trainer or checkpoint-store code changed. Gate G and later work were not started.

## Final read-only preflight — 2026-11-18

| Verification | Result | Evidence |
|---|---|---|
| Expected digest formatting and independent file hashes | PASS | All six expected and measured values matched exactly, with 64 lowercase hexadecimal characters each. |
| Historical checkpoint and logs unchanged | PASS | The four historical artifact hashes matched the recorded values both before and after verification. |
| Approved fold manifest and B4 initialization | PASS | Both matched the approved values in this report. |
| Checkpoint envelope and current static trainer compatibility | PASS | Gate F1 `RecoveryStore.read(0)` verified the checksum, metadata and committed-state structure and deserialized to CPU. Current configuration, implementation, fit and composite identities matched. |
| Live CUDA runtime identity and model restoration | BLOCKED | The stored runtime identity was used for the CPU inspection. This scope did not authorize live CUDA verification or loading state into a model. |
| Available physical RAM and disk | PASS | At 09:17:31.935607 UTC+05:30, Windows `GlobalMemoryStatusEx` reported 16,780,754,944 total bytes, 6,679,207,936 available (6.22 GiB), and 10,101,547,008 used. `shutil.disk_usage` reported 35,858,063,360 free bytes against the 335,544,320-byte store minimum. |
| Outside-sandbox two-worker startup and batch delivery | PASS | Standard-library spawn PID 22364 exited 0. Minimal DataLoader workers 14732 and 3296 returned four batches. Project workers 21244 and 19908 returned eight batches. |
| Complete outside-sandbox CPU probe | FAIL | Probe process exit code 1. Final output was `parent=17380 contributing_workers={0: 21244, 1: 19908} batches=8`. The prior warning said pinned memory was unused with CUDA hidden. No traceback or final bitwise replay confirmation was captured. The reason for the nonzero exit is unverified. No retry was run. |
| F3 execution | BLOCKED | Read-only preflight authorization only. Full-epoch feasibility remains NOT TESTED. |

Expected slot and corrected `control.jsonl` SHA-256 values came from the historical-artifact row above and were checked against the corrected harness. The `control.log` and `supervisor.jsonl` references came from the corrected harness's preserved digest map and agree with the prior F3-R hash output. PowerShell `Get-FileHash` and the project's streaming `file_digest` independently agreed.

| File | Expected and observed SHA-256 |
|---|---|
| `runs/phase3/gate_f3_20261118_retry/control_store/slot0.pt` | `bf92cbe15a70609c926fb03effc9fcb5c84a48ecae237c7f06da6afdebe51de7` |
| `runs/phase3/gate_f3_20261118_retry/control.log` | `a2804fd17db7ee330818fa7b6772454fb059b2bb13e82d3b76688720d5b5753d` |
| `runs/phase3/gate_f3_20261118_retry/control.jsonl` | `adb77d82420439bdaf5ef134532f54dc27c8b2252812fece7ef2ad4ec8b1e2e1` |
| `runs/phase3/gate_f3_20261118_retry/supervisor.jsonl` | `19ac932e74a67465846a4e1320823e9d5152e684492479c2ef07931b4eb261a4` |
| `data/processed/isic2019/fold_manifest.csv` | `959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813` |
| `runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth` | `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e` |

Slot 0 is 75,045,284 bytes with payload SHA-256 `a4e52643b715ddc101a711d57cb98637131017d6f121097c94a0f0a1a3c2b5c9`. It holds schema `research-1`, fold 0 MEL, stage A and all progress counters at zero. Its 3,618 ordered IDs, permutation, generator and cursor matched the current approved initial stream. Scheduler and optimizer group rates matched 0.003 and 0.03, optimizer momentum state was empty, and the saved GradScaler initial scale matched 65,536. The checkpoint records one CUDA RNG entry. PyTorch reported `torch.cuda.is_initialized() == False`; no model was constructed. An initial inline assertion matched a slash-joined path against a split Python expression in the harness. The corrected parser compared the actual digest values and exited 0.

Commands from `C:\Users\Shivadharushni M\Desktop\Syn`:

```powershell
Get-FileHash data/processed/isic2019/fold_manifest.csv,runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth,runs/phase3/gate_f3_20261118_retry/control_store/slot0.pt,runs/phase3/gate_f3_20261118_retry/control.log,runs/phase3/gate_f3_20261118_retry/control.jsonl,runs/phase3/gate_f3_20261118_retry/supervisor.jsonl
.venv/Scripts/python.exe -B runs/phase3/gate_f3r_20261118/windows_workers.py
```

The worker command ran with command-scoped outside-sandbox approval. The in-process CPU verification and resource measurement used `.venv/Scripts/python.exe -B -` with inline Python on stdin, `CUDA_VISIBLE_DEVICES=-1`, Gate F1 `RecoveryStore.read(0)`, and the current research identity functions. No checkpoint writes, model initialization, training, or recovery run occurred.

## Gate F3-D — CPU batch delivery and replay passed, process failed

**Diagnostic result: FAIL.** The unchanged CPU probe reproduced a native Windows process fault. Both workers delivered their batches and all bitwise comparisons completed successfully in this rerun. The probe process nevertheless exited with `-1073741819` (`0xC0000005`, access violation). F3 remains blocked.

The original command was `.venv/Scripts/python.exe -B runs/phase3/gate_f3r_20261118/windows_workers.py`, run outside the restricted sandbox. Its partial terminal evidence remains preserved above. In particular, PID 17380 had received eight batches, but the original terminal capture showed exit 1 without a replay completion marker. The original fixture was `runs/phase3/gate_f3r_20261118/synthetic.png`, SHA-256 `0c3ae0d3814a123237877cd03db76e6d70cd2ecb93d4553163ba59a974c80e48`. The probe script SHA-256 was `8a4f3042a7aa491b319111986c4dc3cc100bd1830dc14811cd2ad966b0f9f67a`. Both matched before and after the diagnostic.

One diagnostic rerun used the same inputs, Python 3.13.3, PyTorch 2.11.0+cu128, Windows `spawn`, unchanged seeds and two workers. It ran outside the restricted sandbox with Python's fault handler enabled and separate stream capture. The script set `CUDA_VISIBLE_DEVICES=-1` and verified that PyTorch CUDA was uninitialized. No model or training was run.

```powershell
.venv/Scripts/python.exe -B -X faulthandler runs/phase3/gate_f3r_20261118/windows_workers.py 1> runs/phase3/gate_f3d_20261118/probe1.stdout.log 2> runs/phase3/gate_f3d_20261118/probe1.stderr.log
$f3dProbeExit = $LASTEXITCODE
Set-Content -LiteralPath runs/phase3/gate_f3d_20261118/probe1.exit.txt -Value $f3dProbeExit
exit $f3dProbeExit
```

| Check | Result | Observation |
|---|---|---|
| Spawn and minimal CPU DataLoader | PASS | Spawn child 13624 exited 0. Minimal workers 21336 and 8904 returned four batches. |
| Project worker delivery | PASS | Parent PID 15452 received eight batches from worker 0, PID 6512, and worker 1, PID 18020. |
| Presentation and bitwise replay | PASS | The fixture ID was `synthetic` for presentation indices 0–15 in order. All 48 CutPaste views at 380×380 matched their serial CPU equivalents via `torch.equal`. The probe printed its replay confirmation and `PASS project_probe`. No Python exception was raised by the comparison. |
| Complete CPU probe process | FAIL | Windows access violation and exit `-1073741819` despite completed assertions. |
| Original exact comparison outcome | BLOCKED | The original terminal output stopped short of the confirmation. The matching crash records establish its process fault, but cannot establish whether that run completed the replay assertions. |

### Fault evidence

The rerun's fault handler reported `Windows fatal exception: access violation`. At that snapshot, the Python call stack showed `windows_workers.py:54 (collect)` → DataLoader `__next__` → `_next_data` → `_shutdown_workers` → `multiprocessing.Process.join` → `popen_spawn_win32.py:114 (wait)`. Two queue feeder threads were waiting. This snapshot puts the Python thread in worker shutdown at the time of the native fault. It does not identify the native callback that faulted or show any failure inside `torch.equal`.

Read-only Windows Application Error events, Event ID 1000, independently linked the old and new Python parents to the same faulting module, `nvdxgdmal64.dll_unloaded`, offset `0x83b0`. The old PID `0x43e4` (17380) has records 115545 (`0xc000041d`, 09:15:51 local) and 115547 (`0xc0000005`, 09:16:31). The rerun PID `0x3c5c` (15452) has records 115551 (`0xc000041d`, 09:20:21) and 115553 (`0xc0000005`, 09:20:49). The faulting application path was `C:\Python313\python.exe`. The repeated module and offset establish recurrence of the native failure. Why the module was unloaded and what triggered the access violation remain unverified. The expected CPU-only pinned-memory warning also appeared.

Complete capture: [stdout](../runs/phase3/gate_f3d_20261118/probe1.stdout.log), [stderr and fault-handler traceback](../runs/phase3/gate_f3d_20261118/probe1.stderr.log), [exact exit code](../runs/phase3/gate_f3d_20261118/probe1.exit.txt). No additional rerun was needed to establish recurrence. The original attempt-zero checkpoint and all three logs matched the SHA-256 values in the preceding preflight table before and after diagnosis. No production or diagnostic script was edited, no process was deliberately terminated, and no checkpoint or model state was loaded or written. CUDA execution remains outside the authorization.

## Gate F3-E — CPU native-crash isolation

**Result: FAIL.** The unchanged reference probe exited cleanly in this matrix, but the project-only ordinary-iteration case reproduced the native fault. The fault is intermittent, and F3 remains blocked.

The temporary CPU diagnostic ran from the project root with command-scoped approval outside the restricted sandbox. It used Python 3.13.3, PyTorch 2.11.0+cu128 and Windows `spawn`. CUDA devices were hidden. Every test was a fresh process. Project cases used the unchanged F3-R probe function, original synthetic fixture, two workers and the original seeds and bitwise assertions. The project-only cases omitted the reference's preceding spawn and minimal probes and recorded worker exit codes. Within the project-only pair, the sole diagnostic branch difference was normal iterator exhaustion versus explicitly invoking the same iterator's shutdown routine after reading the known batch count. The minimal case kept the same loader settings and replaced the whole project dataset with 16 scalar tensors. It therefore tests a smaller workload and cannot isolate CutPaste from tensor size or dataset behavior. The import-only case loaded the same project dependency set without creating a DataLoader.

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3e_20261118/cpu_matrix.py
```

The supervisor ran the original script with `.venv/Scripts/python.exe -B -X faulthandler runs/phase3/gate_f3r_20261118/windows_workers.py`, then `.venv/Scripts/python.exe -B -X faulthandler runs/phase3/gate_f3e_20261118/cpu_matrix.py <case>` with `ordinary`, `explicit`, `minimal`, and `imports` in that order. Full absolute commands, child exit codes and timings are in [results.jsonl](../runs/phase3/gate_f3e_20261118/results.jsonl). The supervisor exited 0 after collecting all five cases. That status records completion of the matrix.

| Fresh process | Exit | Observations |
|---|---|---|
| Unchanged reference, PID 1132 | 0 | Both project workers returned eight batches. All 16 presentations and 48 CutPaste views matched serial CPU replay bitwise. |
| Project-only ordinary iteration, PID 19204 | 3221225477 (`0xC0000005`) | Both workers (3176, 21800) delivered eight batches and exited 0. The parent printed worker shutdown completion. It did not print bitwise replay confirmation or the ordinary return marker. |
| Project-only explicit shutdown, PID 10964 | 0 | Both workers (1532, 17044) delivered eight batches and exited 0 after the explicit shutdown call. All 48 CutPaste views matched bitwise. Ordinary Python return completed. |
| Minimal two-worker loader without CutPaste, PID 9744 | 0 | Workers 3232 and 26516 both exited 0. All eight batches contained the exact scalar sequence 0–15. Ordinary Python return completed. |
| Project dependencies only, PID 2544 | 0 | All imports completed and the process returned normally. No DataLoader was constructed. |

The [ordinary-case fault-handler capture](../runs/phase3/gate_f3e_20261118/ordinary.stderr.log) reports `Windows fatal exception: access violation`. At the snapshot, the Python thread was in `multiprocessing.connection._exhaustive_wait` via queue `get`, DataLoader `_try_get_data`, and `checked_collection`. This differs from the F3-D snapshot during worker-shutdown join. The ordinary-case stdout later reached [both workers exited and eight batches collected](../runs/phase3/gate_f3e_20261118/ordinary.stdout.log), with no replay result. There was no Python exception from a replay comparison. Read-only Windows Application Error records 115562 (09:34:11, `0xc000041d`) and 115564 (09:34:39, `0xc0000005`) tie PID `0x4B04` to `nvdxgdmal64.dll_unloaded` at offset `0x83b0`, matching the earlier signature. No matching crash event was observed for the four clean cases. The loader cases emitted the expected CPU-only pinned-memory warning.

The fault can occur while Python is still collecting batches and is therefore not confined to interpreter teardown or worker shutdown. One clean run per comparison does not establish that explicit shutdown prevents the fault or that a single dependency is uninvolved. The evidence identifies a repeated native fault location without establishing what triggers the callback or module unload. No workaround or production change was made.

Historical Windows records 115545, 115547, 115551 and 115553 were copied read-only into [reference event evidence](../runs/phase3/gate_f3e_20261118/reference-events.xml.txt). The new records are in [matrix event evidence](../runs/phase3/gate_f3e_20261118/matrix-events.xml.txt). Before-and-after SHA-256 checks matched for the original probe and fixture, its F3-D stdout, stderr and exit-code capture, the protected attempt-zero slot, and all three historical logs. No checkpoint/model load or write, CUDA initialization, training, or recovery was performed.

## Gate F3-F — instrumented CPU iteration and shutdown

**Result: BLOCKED.** The four instrumented CPU runs passed and yielded no new crash to isolate. Earlier native failures remain reproducible across the historical F3-D and F3-E evidence. The instrumented results establish the two lifecycle paths on clean runs, but do not establish a trigger or a fix.

The temporary harness ran outside the restricted sandbox with the unchanged synthetic fixture, two workers, batch size 2, prefetch 2, the original seeds and augmentation, and the same bitwise assertions. It delegated each presentation to the original Dataset method and each collation to the original worker collator. Both modes shared the instrumentation. The only intentional mode difference was what happened after the eighth batch. Ordinary iteration issued a ninth `next(iterator)`, which returned `StopIteration` after normal shutdown. The explicit diagnostic called the iterator's internal shutdown routine directly at that point. Timestamped, flushed records span augmentation, collation, every batch request and delivery, the final-batch marker, shutdown, worker exit codes, iterator reference release, bitwise replay and parent `atexit`. Reference release was logged without a destructor hook. Instrumentation can affect timing.

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3f_20261118/trace_cpu.py
```

The supervisor started four fresh children with `.venv/Scripts/python.exe -B -X faulthandler runs/phase3/gate_f3f_20261118/trace_cpu.py <mode>`. [Results](../runs/phase3/gate_f3f_20261118/results.jsonl) preserve the absolute command, launcher PID, exact child exit code and duration. Each child used the project Windows virtual environment with CUDA hidden.

| Run | Parent PID | Worker PIDs, both exit 0 | Process exit | Evidence |
|---|---:|---|---:|---|
| 1, ordinary | 12512 | 19684, 20272 | 0 | [Timestamped stdout](../runs/phase3/gate_f3f_20261118/1-ordinary.stdout.log) |
| 2, explicit | 7784 | 11148, 17812 | 0 | [Timestamped stdout](../runs/phase3/gate_f3f_20261118/2-explicit.stdout.log) |
| 3, explicit | 17972 | 19688, 10952 | 0 | [Timestamped stdout](../runs/phase3/gate_f3f_20261118/3-explicit.stdout.log) |
| 4, ordinary | 3128 | 13144, 6640 | 0 | [Timestamped stdout](../runs/phase3/gate_f3f_20261118/4-ordinary.stdout.log) |

Each run returned eight batches and matched all 48 views on presentation IDs 0–15 bitwise. Both shutdown paths completed, and all four children reached their parent `atexit` marker. Each stderr log contains the expected CPU pinned-memory warning and no traceback. No Python Windows Application Error Event 1000 appeared during the matrix. The observed crash count was 0/2 ordinary and 0/2 explicit. One previous project-only ordinary run crashed in F3-E while its Python thread was waiting for batch data, before the final-batch marker. F3-D sampled a crash while the Python thread was waiting on worker shutdown with batches already obtained. Together those snapshots do not confine the fault to a final-batch, destruction, or process-exit transition. These few runs do not support a comparative crash-rate estimate.

Existing Windows Error Reporting minidumps were available under `%LOCALAPPDATA%\CrashDumps`. A read-only metadata extraction from `python.exe.17380.dmp`, `python.exe.15452.dmp`, and `python.exe.19204.dmp` found exception code `0xc000041d` in all three and mapped each exception address to offset `0x83b0` in the recorded unloaded `nvdxgdmal64.dll` address range. The recorded exception threads were `0x4ecc`, `0x0cf8`, and `0x3830`, respectively. For PIDs 15452 and 19204, these differ from the Python threads shown waiting in their fault-handler snapshots. This reinforces the distinction between the sampled Python operation and the native faulting thread. The paired Application Error events report `0xc0000005` at the same offset. No symbolized native call stack was obtained, and the metadata does not establish what called into that address range. [Extracted dump metadata](../runs/phase3/gate_f3f_20261118/native-dump-metadata.jsonl) contains only exception and module fields. Original full dumps stayed in place.

All 23 [protected artifact digests](../runs/phase3/gate_f3f_20261118/protected-before.json) matched after testing. This includes the original checkpoint and historical logs, the F3-R probe and fixture, F3-D capture, and the complete F3-E matrix and event snapshots. The instrumentation remained isolated in the run directory. No CUDA initialization, model or checkpoint loading, training, scoring, recovery, driver or settings change occurred. Gate F3 remains blocked.

## Gate F3-G — CUDA diagnostic blocked by available physical RAM

**Preflight FAIL. S0–S4 BLOCKED.** The probe measured 5,949,403,136 bytes (5.54 GiB) available at 09:57:22.349389 UTC+05:30, 493,047,808 bytes below the required 6,442,450,944 bytes. It stopped before importing PyTorch, initializing CUDA, or deserializing a model. The diagnostic ran once with command-scoped approval outside the restricted Windows sandbox, from the project root.

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3g_20261118/cuda_probe.py
```

The supervisor launched the following child. Both processes exited 1. Child PID 15052 started preflight at 09:57:22.161963 UTC+05:30 and the supervisor recorded the exit at 09:57:22.371420 UTC+05:30, code `0x00000001`. The traceback ends with `RuntimeError: Available physical RAM is below 6 GiB`.

```powershell
.venv/Scripts/python.exe -B -u -X faulthandler runs/phase3/gate_f3g_20261118/cuda_probe.py --child
```

| Check | Result | Measurement |
|---|---|---|
| Python and package metadata | PASS | `C:\Users\Shivadharushni M\Desktop\Syn\.venv\Scripts\python.exe`, 64-bit CPython 3.13.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128. |
| Live CUDA runtime | BLOCKED | Package metadata identified CUDA 12.8 builds. The probe stopped before reading the imported runtime version or testing CUDA availability. |
| Physical RAM | FAIL | 5,949,403,136 bytes available of 16,780,754,944 total. Required 6,442,450,944 bytes. |
| Disk capacity | PASS | 33,516,888,064 bytes (31.22 GiB) free against the existing 335,544,320-byte threshold. |
| GPU visibility and baseline | PASS | NVIDIA GeForce RTX 3050 A Laptop GPU, driver 572.40, 4,094 MiB total, 700 MiB used, 3,194 MiB free, 53 °C, 8% utilization. |
| GPU after child exit | Measured | 712 MiB used, 3,182 MiB free, 53 °C, 9% utilization. These are device-wide readings. |
| S0 CUDA tensor arithmetic | BLOCKED | CUDA initialization and tensor operations were not reached. |
| S1 EfficientNet-B4 initialization | BLOCKED | The weight file hash matched. Strict deserialization, parameter checks and CUDA transfer were not reached. |
| S2 Inference forward | BLOCKED | No input, feature or logit tensors were produced. |
| S3 Forward/backward | BLOCKED | No loss or gradients were produced. |
| S4 Cleanup and process stability | BLOCKED | CUDA allocator measurements and normal CUDA process exit were untested. The observed process exit was the deliberate preflight failure. |

The supervisor's Application Error query returned exit 1. A separate read-only `wevtutil qe Application` query succeeded (exit 0) for Application Error Event 1000 from 09:57:21.954536 UTC+05:30 onward and found zero records for faulting PID 15052 (`0x3acc`). The child traceback contains no native access violation, and the historical `nvdxgdmal64.dll_unloaded` fault at offset `0x83b0` did not appear in the queried window. This preflight exit provides no evidence about stability after CUDA use or resolution of the intermittent fault.

All six expected digests were valid 64-character hexadecimal values. The approved manifest and B4 initialization matched, and the original attempt-zero slot and three historical logs matched the authoritative values above. All six SHA-256 hashes, sizes, and modification times matched before and after the probe. The record includes [timestamped child output](../runs/phase3/gate_f3g_20261118/child.stdout.jsonl), [full traceback](../runs/phase3/gate_f3g_20261118/child.stderr.log), and [before/after protected hashes](../runs/phase3/gate_f3g_20261118/protected-hashes.json).

Defer separate Gate F3 recovery authorization. A successful, separately authorized bounded CUDA run under the required RAM conditions would provide CUDA execution and cleanup evidence for review. The historical native fault remains unresolved. Gate F3-G stopped without retry and awaits human review.

## Gate F3-G — authorized CUDA execution and cleanup failure

**Result: FAIL.** Preflight and S0–S3 passed. S4 failed the diagnostic's zero-allocation assertion, and the CUDA child and supervisor both exited 1. This run establishes CUDA availability and bounded B4 execution. Clean in-process CUDA cleanup and successful process exit remain unverified.

The supervisor ran outside the restricted Windows sandbox from the project root using the project venv and launched one diagnostic child.

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3g_20261118_authorized/cuda_probe.py
.venv/Scripts/python.exe -B -u -X faulthandler runs/phase3/gate_f3g_20261118_authorized/cuda_probe.py --child
```

The logs record the absolute commands. All times below are local UTC+05:30 on 2026-11-18. The child was PID 27920, started preflight at 10:08:12.752657 and its exit was recorded at 10:08:41.442545 (0x00000001).

Preflight measured 7,338,926,080 bytes of available physical RAM out of 16,780,754,944, with 6,706,675,712 bytes still available after imports against a 6,442,450,944-byte minimum. Disk had 33,304,551,424 bytes free against a 335,544,320-byte minimum. The verified project environment ran 64-bit CPython 3.13.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, and CUDA runtime 12.8. PyTorch reported CUDA uninitialized at preflight. The NVIDIA GeForce RTX 3050 A Laptop GPU was visible with driver 572.40, 4,094 MiB total, 838 MiB used, 3,056 MiB free, 48 °C, and 7% utilization. S0 verified CUDA device capability 8.9 and used the diagnostic's existing 3,000,000,000-byte PyTorch allocator cap.

| Stage | Result | Start / end | Elapsed s | Peak allocated / reserved, bytes | Validation |
|---|---|---|---:|---:|---|
| Preflight | PASS | 10:08:12.752657 / 10:08:30.651153 | 17.898 | — | Verified artifact identities, resources, package versions, runtime build and GPU visibility. |
| S0 | PASS | 10:08:30.651278 / 10:08:31.822533 | 1.171 | 8,522,752 / 23,068,672 | Synchronized FP32 2 × 2 arithmetic on cuda:0 returned finite, exact values [[13, 29], [25, 57]]. Tensor references were released. |
| S1 | PASS | 10:08:31.822800 / 10:08:33.810605 | 1.988 | 83,367,424 / 90,177,536 | Project Detector strictly loaded the approved ImageNet B4 weights; the detector and surrogate head had 18,533,963 FP32 parameters on cuda:0. |
| S2 | PASS | 10:08:33.811021 / 10:08:35.578836 | 1.768 | 130,509,312 / 157,286,400 | Project resize and normalization prepared one synthetic 380 × 380 RGB image. Input (1, 3, 380, 380), spatial endpoint (1, 1792, 12, 12), pooled endpoint (1, 1792), and finite logits (1, 3) were FP32 CUDA tensors. |
| S3 | PASS | 10:08:35.579200 / 10:08:38.377231 | 2.798 | 773,132,288 / 824,180,736 | One eval-mode forward/backward kept BatchNorm statistics fixed for batch one. FP32 CUDA logits (1, 3) and loss 1.1222814321517944 were finite; all 426 gradient tensors (18,533,963 elements) were finite and cleared. The model parameter and buffer digest matched before and after. |
| S4 | FAIL | 10:08:38.378061 / 10:08:38.768820 | 0.391 to exception | 94,668,800 / 824,180,736 | After reference release, garbage collection, synchronization and empty_cache, the allocator still held 18,087,936 bytes allocated and 44,040,192 reserved. The zero-memory assertion raised RuntimeError. |

S4 began with 94,668,800 bytes allocated and 824,180,736 reserved. Device-wide usage before cleanup was 1,719 MiB used, 2,175 MiB free, 49 °C, and 8% utilization. The assertion fired before the in-process post-cleanup device-wide sample. After process exit, usage returned to 838 MiB used, 3,056 MiB free, 48 °C, and 6% utilization. PyTorch allocator counters do not identify the owners of the remaining allocations. No claim of a leak or a specific workspace source can be made from this capture.

The read-only Windows Application Error Event 1000 query succeeded and found zero records for PID 27920 in the observed window. The Python traceback records the cleanup assertion. There was no observed access violation or nvdxgdmal64.dll_unloaded fault at offset 0x83b0. The historical intermittent native failure remains unresolved.

The approved fold manifest, B4 weight file, original attempt-zero checkpoint, and all three historical logs matched their authoritative SHA-256 digests before and after. All six expected hashes were exactly 64 hexadecimal characters, and file sizes and modification times also matched. No training, optimizer update, scoring run, feature export, checkpoint write, worker-setting change, or recovery operation took place.

Evidence is preserved in [supervisor commands and exits](../runs/phase3/gate_f3g_20261118_authorized/supervisor.jsonl), [stage telemetry](../runs/phase3/gate_f3g_20261118_authorized/child.stdout.jsonl), [full traceback](../runs/phase3/gate_f3g_20261118_authorized/child.stderr.log), [Application Error capture](../runs/phase3/gate_f3g_20261118_authorized/application-events.xml), and [before/after SHA-256 verification](../runs/phase3/gate_f3g_20261118_authorized/protected-hashes.json).

Defer separate Gate F3 recovery authorization pending review of the cleanup result and the unresolved historical native fault. The diagnostic stopped after this attempt and awaits human review.
