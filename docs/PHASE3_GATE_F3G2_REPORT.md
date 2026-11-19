# Gate F3-G2 allocation attribution report

**2026-11-18 | Overall result: BLOCKED**

The supervisor stopped the environment preflight when sampled available physical RAM dropped to **5.95 GiB**, below the mandatory **6.00 GiB** floor. Experiments A–E never launched. G2 collected no allocator counters or ownership evidence. The owners of the historical S4 residual and the cause of the historical NVIDIA native fault remain **UNKNOWN**.

## Preflight and environment

| Check | Result | Evidence |
| --- | --- | --- |
| Available physical RAM | FAIL during preflight | 6,837,760,000 bytes at host capture, 6,740,041,728 bytes immediately before the child, minimum 6,386,135,040 bytes during the child. The floor was 6,442,450,944 bytes. |
| Free disk | PASS | 33,395,339,264 bytes (31.10 GiB) at supervisor preflight, above 10 GiB. |
| Project Python | PASS | `.venv\Scripts\python.exe` existed and started the isolated preflight child. |
| GPU and driver identity | PASS | NVIDIA GeForce RTX 3050 A Laptop GPU, UUID `GPU-c72a2b96-edf9-418c-4df4-70cebb9c2b09`, driver `572.40`, 4,094 MiB total. Identity matched the historical record. |
| PyTorch, torchvision and CUDA runtime | BLOCKED | Installed distribution directory names matched PyTorch `2.11.0+cu128` and torchvision `0.26.0+cu128`. The child stopped before emitting imported version strings or confirming CUDA runtime `12.8`. |
| `torch.cuda.is_available()` | BLOCKED | The preflight child emitted its start record only. The explicit availability check follows the imports and version validation. |
| NVIDIA baseline | PASS | Supervisor sample at 10:24:42.631267 IST showed 740 MiB used, 3,154 MiB free, 4% GPU utilization and 51 °C. |
| Six authoritative hashes | PASS | All six matched before and after. |

The earlier host capture at 10:22:58.6097857 IST showed 740 MiB used, 3,154 MiB free, 7% utilization and 53 °C. The preferred 7 GiB RAM level was never observed in the recorded preflight samples.

## Commands and execution record

The PowerShell working directory was `C:\Users\Shivadharushni M\Desktop\Syn`. The supervisor and its sole child used the project virtual environment explicitly.

```powershell
.venv\Scripts\python.exe -B -u runs/phase3/gate_f3g2_allocation_attribution/supervise.py *> runs/phase3/gate_f3g2_allocation_attribution/supervisor.log
& 'C:\Users\Shivadharushni M\Desktop\Syn\.venv\Scripts\python.exe' -B -u -X faulthandler 'C:\Users\Shivadharushni M\Desktop\Syn\runs\phase3\gate_f3g2_allocation_attribution\probe.py' preflight
nvidia-smi -i GPU-c72a2b96-edf9-418c-4df4-70cebb9c2b09 --query-gpu=uuid,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
```

The second command reproduces the arguments launched by the supervisor. The third shows its NVIDIA sampling command.

| Process | Start UTC | Exit observed UTC | Exit code | Resource and fault evidence |
| --- | --- | --- | --- | --- |
| Environment preflight, PID 20124 | 2026-11-18 04:54:42.695266 | 2026-11-18 04:54:44.380666 | 1 (`0x00000001`) | Supervisor termination after 1.685 seconds at the RAM floor. Minimum sampled free VRAM was 3,154 MiB. Child stderr was empty. |
| Supervisor | Host record at 2026-11-18 04:54:42.631267 | Exited after event collection and integrity capture | 1 | Reported the preflight resource stop. Exact supervisor process start and exit timestamps were not emitted. |

The PID-filtered Windows Application Error Event ID 1000 query returned zero events for the preflight child. The historical `nvdxgdmal64.dll_unloaded` fault remains unresolved. No repeat attempt occurred. [Supervisor output](../runs/phase3/gate_f3g2_allocation_attribution/supervisor.log) · [Child stdout](../runs/phase3/gate_f3g2_allocation_attribution/preflight.stdout.jsonl) · [Child stderr](../runs/phase3/gate_f3g2_allocation_attribution/preflight.stderr.log) · [Windows event capture](../runs/phase3/gate_f3g2_allocation_attribution/preflight.application-events.xml)

## Experiment results and allocator evidence

| Experiment | Result | Evidence unavailable |
| --- | --- | --- |
| A — CUDA baseline | BLOCKED | Allocated, reserved, peaks, `mem_get_info()` and `memory_stats()` after explicit CUDA initialization. |
| B — Minimal tensor lifecycle | BLOCKED | Runtime baseline, live tensor counters and post-deletion counters. |
| C — Strict B4 initialization and inference | BLOCKED | Initialization, forward and cleanup counters, allocator statistics and snapshot. |
| D — Strict B4 forward/backward | BLOCKED | Forward/backward and cleanup counters, allocator statistics and snapshot. |
| E — Allocation attribution | BLOCKED | Active and inactive block breakdown, segment totals, stack frames and bounded live tensor matches. |

Every experiment has no start time, end time or exit code because its process never launched. There are no G2 before/after allocator counters or snapshots. The original S4 requirement for both counters to reach zero **failed** at **18,087,936 bytes allocated** and **44,040,192 bytes reserved**. G2 leaves that result in place. Operational adequacy of the original cleanup remains **UNKNOWN**. [G1 evidence review](PHASE3_GATE_F3G1_REPORT.md)

## Allocation ownership and GPU-wide memory

| Category | Assessment |
| --- | --- |
| Live PyTorch tensor allocations | **UNKNOWN**. The historical allocated counter does not identify Python tensor owners. |
| Active caching-allocator blocks | **UNKNOWN** at block level. The historical allocated counter establishes outstanding bytes in PyTorch allocator accounting. An allocator snapshot would provide the block states and sizes. |
| Inactive cached blocks | **UNKNOWN**. The reserved figure includes allocator-managed segment memory. Its size alone does not identify inactive blocks or establish a leak. |
| CUDA runtime and context allocations | **UNKNOWN**. No initialized G2 baseline was collected to quantify context overhead. |
| cuDNN or other library workspaces | **UNKNOWN**. No workspace or stack attribution was captured. |
| Device-wide allocations outside PyTorch accounting | **UNKNOWN** by owner and size. NVIDIA readings are whole-device samples and G2 has no paired allocator measurements. |

**CONFIRMED** — G2 sampled 740 MiB before and after the preflight child. Historical F3-G sampled 838 MiB both before its child and after its exit. These are separate sampled baselines. Neither observation identifies the owners of the historical allocations.

**LIKELY** — The import phase contributed to the brief host RAM pressure given the timing. Host-wide sampling cannot determine the child's exact RAM contribution. G2 provides no basis for ranking candidate GPU allocation owners.

## Protected artifact integrity and scope

The approved fold manifest, B4 weights, attempt-zero checkpoint, and the historical `control.log`, `control.jsonl` and `supervisor.jsonl` all matched their authoritative SHA-256 values. Size and nanosecond modification time also matched across the supervisor's captures. [Before hashes and metadata](../runs/phase3/gate_f3g2_allocation_attribution/protected-before-ns.json) · [After hashes and metadata](../runs/phase3/gate_f3g2_allocation_attribution/protected-after.json)

The before/after inventory covered 79,510 readable workspace files outside the G2 directory and found zero additions, removals, size changes or modification-time changes. It covered readable checkpoints, caches, logs, manifests, historical reports, production source and configuration. Thirty-eight paths returned access denied in both passes. The inventory also excluded Git internals and directories whose names begin with `.phase1_pytest_tmp`. Those contents were outside independent verification. The six protected artifacts received content verification, and the rest of the inventory received metadata verification. Writes for this gate consisted of isolated diagnostic artifacts and this new report. [Inventory verification](../runs/phase3/gate_f3g2_allocation_attribution/integrity.json)

## Recommendation for human review

Keep progression on hold. Consider a separately authorized bounded diagnostic on a host with at least 7 GiB of available physical RAM at launch and sufficient headroom to remain above 6 GiB through imports and the backward workload. Preserve the literal S4 criterion and review any allocation evidence before making a recovery decision.


## Separately authorized execution at 10:36 IST

**Overall result: BLOCKED.** Environment preflight, A and B passed. The supervisor stopped C at the host RAM floor before any B4 initialization or inference result was recorded. D and E never launched. The preceding sections preserve the first authorization's outcome.

### Preflight and commands

Host preflight measured 7,123,550,208 bytes of available RAM (6.63 GiB) and 32,833,708,032 bytes of free disk (30.58 GiB). The RAM check passed the 6.00 GiB floor and fell below the preferred 7.00 GiB. All six authoritative SHA-256 checks passed. The project Python was 3.13.3, PyTorch was 2.11.0+cu128, torchvision was 0.26.0+cu128, CUDA was 12.8, and CUDA availability returned true. The preflight child reported CUDA was not explicitly initialized at that point. The RTX 3050 A Laptop GPU, UUID and driver 572.40 matched the verified environment. NVIDIA baseline was 773 MiB used, 3,121 MiB free, 4% utilization and 52 °C.

Commands ran from the project root in PowerShell. The supervisor launched each listed child separately. The isolated copies used a deeper output directory to preserve the prior scripts and evidence.

```powershell
$out = 'runs/phase3/gate_f3g2_allocation_attribution/second_authorization'
.venv/Scripts/python.exe -B -u "$out/supervise.py" *> "$out/supervisor.log"
# Child argument template, using absolute executable and script paths in the supervisor.
.venv/Scripts/python.exe -B -u -X faulthandler "$out/probe.py" <preflight|A|B|C>
nvidia-smi -i GPU-c72a2b96-edf9-418c-4df4-70cebb9c2b09 --query-gpu=uuid,name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu --format=csv,noheader,nounits
```

### Execution and native fault evidence

All timestamps below are UTC on 2026-11-18. RAM and VRAM minima are sampled values.

| Process | Result | PID | Start UTC | Exit observed UTC | Exit code | Min RAM bytes | Min free VRAM MiB |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| Preflight | PASS | 19532 | 05:06:22.829357 | 05:06:36.150232 | 0 | 6,557,147,136 | 3,121 |
| A, CUDA baseline | PASS | 26004 | 05:06:38.379834 | 05:06:45.402527 | 0 | 6,475,214,848 | 3,058 |
| B, minimal tensor lifecycle | PASS | 12304 | 05:06:47.633494 | 05:06:52.862110 | 0 | 6,522,384,384 | 3,056 |
| C, B4 inference lifecycle | FAIL, resource stop | 26488 | 05:06:55.078847 | 05:06:58.412268 | 1 | 6,426,755,072 | 3,058 |
| D, B4 forward/backward | BLOCKED | | | | | | |
| E, attribution | BLOCKED | | | | | | |

C entered CUDA and emitted its baseline. The supervisor then terminated it at 5.99 GiB available physical RAM. There was no recorded successful strict weight load, inference, or cleanup in C. Supervisor exit code was 1. Its first and last records were 05:06:22.782556 and 05:07:10.265883 UTC. Exact supervisor process start and exit timestamps were not captured. All four child stderr files were empty and each PID-filtered Windows Application Error Event ID 1000 capture contained zero events. C's abort was a resource stop. The historical NVIDIA fault remains **UNKNOWN**. [Supervisor output and exact child arguments](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/supervisor.log)

### Allocator and GPU evidence

Allocator counters and CUDA free memory are in bytes. CUDA total memory was 4,292,345,856 bytes in each captured sample. Full allocator statistics were captured in the child outputs linked below.

| Experiment and sample | Allocated | Reserved | Peak allocated | Peak reserved | CUDA free | NVIDIA used MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A initialized baseline | 0 | 0 | 0 | 0 | 3,404,778,702 | 836 |
| B initialized baseline | 0 | 0 | 0 | 0 | 3,404,778,702 | 836 |
| B tensor live | 4,096 | 2,097,152 | 4,096 | 2,097,152 | 3,402,681,550 | 838 |
| B after deletion, GC and sync | 0 | 2,097,152 | 4,096 | 2,097,152 | 3,402,681,550 | 838 |
| B after empty cache and sync | 0 | 0 | 4,096 | 2,097,152 | 3,404,778,702 | 836 |
| C initialized baseline | 0 | 0 | 0 | 0 | 3,404,778,702 | 836 |

[Experiment A](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/A.stdout.jsonl) · [Experiment B](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/B.stdout.jsonl) · [Experiment C](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/C.stdout.jsonl)

| Allocation category | Assessment |
| --- | --- |
| Live PyTorch tensor | **CONFIRMED** for B's sole explicit 1,024-element FP32 tensor. Allocation rose by 4,096 bytes and returned to zero after deletion, GC and synchronization. Historical S4 ownership is **UNKNOWN**. |
| Active caching-allocator blocks | **CONFIRMED** for B while its tensor was live, with one active block of 4,096 bytes. B had zero active blocks after GC. Historical block states are **UNKNOWN**. |
| Inactive cached blocks | **CONFIRMED** in B. While the tensor was live one inactive split accounted for 2,093,056 bytes. After GC one 2,097,152-byte segment remained reserved with zero active blocks. After empty cache, zero segments remained. |
| CUDA runtime and context | **LIKELY** contributed to the 63 MiB difference between device-wide samples at process baseline and after exit. The measurement cannot isolate the context's exact size or owner. |
| cuDNN or other library workspaces | **UNKNOWN**. No B4 forward or backward result was captured. |
| Device-wide allocations outside PyTorch accounting | **CONFIRMED** that whole-device usage exceeded PyTorch reserved bytes. Device-wide usage was 836 MiB at the initialized baselines with zero reserved, and 773 MiB after each child exited. Exact ownership of the difference is **UNKNOWN**. |

No cleanup snapshots, stack traces, or live tensor scans were produced for C or D. Experiment B met the literal zero-allocated and zero-reserved criterion after its own tiny tensor lifecycle. C and D provided no corresponding B4 result. The historical S4 still **FAILS** its literal requirement at 18,087,936 bytes allocated and 44,040,192 bytes reserved. Its allocation ownership and operational cleanup adequacy remain **UNKNOWN**.

### Integrity and disposition

All six authoritative SHA-256 values matched before and after, with identical size and nanosecond modification time. The metadata inventory recorded no additions, removals, size changes, or modification-time changes among 79,523 readable files outside the isolated output folder before this report addendum. It included the preceding G2 evidence. Thirty-eight paths remained inaccessible in both passes. The inventory also excluded Git internals and directories beginning with the phase-one pytest temp prefix. Diagnostic writes were confined to the new isolated output folder, followed by this addendum to the designated G2 report. [Integrity inventory](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/integrity.json) · [Before hashes](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/protected-before-ns.json) · [After hashes](../runs/phase3/gate_f3g2_allocation_attribution/second_authorization/protected-after.json)

Keep progression on hold for human review. A separately authorized diagnostic with more host RAM headroom would be needed to capture a B4 lifecycle and assess allocation ownership. No experiments were retried during this execution.


## C–E authorization at 10:39 IST

**Overall result: BLOCKED during environment preflight.** At the host check, 6,895,435,776 bytes (6.42 GiB) of RAM and 32,845,987,840 bytes (30.59 GiB) of disk were available. The GPU identity, driver and six protected hashes matched. NVIDIA baseline was 994 MiB used, 2,900 MiB free, 7% utilization and 51 °C.

From the project root, PowerShell ran the following supervisor command. The isolated copy selected preflight, C, D and E.

```powershell
$out = 'runs/phase3/gate_f3g2_allocation_attribution/cde_authorization'
.venv/Scripts/python.exe -B -u "$out/supervise.py" *> "$out/supervisor.log"
```

The supervisor launched the preflight child using the absolute project Python path with `-B -u -X faulthandler` and the absolute new `probe.py` path followed by `preflight`. PID 25088 started at 05:09:31.498141 UTC on 2026-11-18 and was observed exiting at 05:09:32.198041 UTC with code 1 following supervisor termination. Minimum sampled RAM was 6,415,622,144 bytes (5.98 GiB), below the 6,442,450,944-byte floor. Minimum free VRAM was 2,900 MiB. The child emitted only its start record, so current imported versions and CUDA availability were unverified. Windows Application Error Event ID 1000 capture contained zero matching events. The supervisor exited with code 1. [Supervisor log](../runs/phase3/gate_f3g2_allocation_attribution/cde_authorization/supervisor.log)

| Experiment | Result |
| --- | --- |
| C, B4 inference lifecycle | BLOCKED |
| D, B4 forward/backward | BLOCKED |
| E, attribution | BLOCKED |

A and B were outside this authorization. C, D and E have no process timestamps or exit codes because none launched. This run collected no new CUDA allocator evidence. The historical S4 assertion still **FAILS** and allocation ownership, cleanup adequacy and the cause of the historical NVIDIA fault remain **UNKNOWN**.

All six protected hashes and their metadata matched before and after. Inventory metadata showed zero changes among 79,543 readable files before this addendum, with 38 inaccessible paths and the same inventory exclusions as above. Writes were confined to the isolated evidence folder and this report addendum. Execution stopped at preflight pending human review. [Integrity record](../runs/phase3/gate_f3g2_allocation_attribution/cde_authorization/integrity.json)


## Experiment C authorization at 10:42 IST

**Preflight PASS. Experiment C FAIL due to the host RAM stop.** Host preflight measured 7,156,592,640 bytes (6.67 GiB) of available physical RAM and 32,828,653,568 bytes (30.57 GiB) of free disk. The GPU identity and driver 572.40 matched. The NVIDIA baseline was 782 MiB used, 3,112 MiB free, 4% utilization and 49 °C. The project Python 3.13.3 imported PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128, confirmed CUDA 12.8 and returned true for CUDA availability. All six protected SHA-256 values matched.

From the project root, PowerShell ran `.venv/Scripts/python.exe -B -u runs/phase3/gate_f3g2_allocation_attribution/c_authorization/supervise.py` with combined output redirected to that directory's supervisor.log. The isolated supervisor selected preflight and C. It launched each child with the absolute project Python path and `-B -u -X faulthandler`, the isolated probe's absolute path and the matching stage argument. [Supervisor log and child commands](../runs/phase3/gate_f3g2_allocation_attribution/c_authorization/supervisor.log)

| Process | Result | PID | Start UTC | Exit observed UTC | Exit code | Min sampled RAM bytes | Min free VRAM MiB |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| Preflight | PASS | 24172 | 05:12:49.431900 | 05:12:52.217615 | 0 | 6,512,361,472 | 3,112 |
| C | FAIL, resource stop | 25288 | 05:12:54.366352 | 05:12:56.906485 | 1 | 6,421,590,016 | 3,050 |

All times are for 2026-11-18. The supervisor terminated C when sampled host RAM reached 5.98 GiB, below the 6.00 GiB floor, and itself exited with code 1. Both PID-filtered Windows Application Error Event ID 1000 captures were empty. C stderr was empty.

C recorded a synchronized baseline with 0 bytes allocated, reserved, peak allocated and peak reserved. CUDA reported 3,404,778,702 bytes free out of 4,292,345,856 bytes. NVIDIA showed 844 MiB in use at the sample and 782 MiB after process exit. **CONFIRMED** that the baseline's whole-device memory use exceeded the allocator's reserved bytes. Exact ownership is **UNKNOWN**. C yielded no strict B4 initialization confirmation, inference result, cleanup sample, snapshot, or live tensor scan. The original S4 literal failure and its allocation owners remain unchanged and the cause of the historical NVIDIA fault remains **UNKNOWN**. A, B, D and E were outside this authorization. [C allocator counters and statistics](../runs/phase3/gate_f3g2_allocation_attribution/c_authorization/C.stdout.jsonl)

All six protected artifacts matched their authoritative hashes before and after, with identical metadata. No metadata changes were found among 79,554 readable files before this addendum. Thirty-eight paths remained inaccessible and the prior inventory exclusions still applied. Writes were confined to the isolated output directory and this addendum. The diagnostic stopped without a retry. [Integrity record](../runs/phase3/gate_f3g2_allocation_attribution/c_authorization/integrity.json)
