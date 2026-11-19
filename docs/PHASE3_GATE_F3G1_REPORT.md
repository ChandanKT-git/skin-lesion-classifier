# Gate F3-G1 — read-only CUDA cleanup failure investigation

## Executive summary

**PASS — investigation complete.** **CONFIRMED:** The prior F3-G run passed preflight and S0–S3. S4 raised its own Python RuntimeError after cleanup because PyTorch still reported 18,087,936 allocated bytes and 44,040,192 reserved bytes. **UNKNOWN:** The saved counters cannot identify allocation ownership. The zero/zero check validly enforces the diagnostic's literal target. It cannot by itself establish a model tensor leak or serve as a general CUDA cleanup criterion. **CONFIRMED:** The child exited 1, device-wide VRAM returned to its sampled baseline, and the saved Event 1000 query found no matching crash. The historical intermittent native fault remains unresolved.

Reviewed [Gate F3 report](PHASE3_GATE_F3_REPORT.md#gate-f3-g--authorized-cuda-execution-and-cleanup-failure), lines 216–367, and [project status](../PROJECT_STATUS.md), lines 3–5, against the raw sources below. Paths are relative to the project root. Run timestamps are 2026-11-18 local time (UTC+05:30), unless marked UTC.

## Exact S4 reconstruction

**CONFIRMED:** In `runs/phase3/gate_f3g_20261118_authorized/cuda_probe.py`, the diagnostic instantiated the project Detector in eval mode (line 184). It did not instantiate an optimizer or trainer. This differs from the production SGD and training step in `ml/phase3/training.py:111–128,203–235`. The project Detector strictly loads B4 weights on CPU before transfer (`ml/phase3/model.py:16–37`). The recovery checkpoint reader uses CPU deserialization (`ml/phase3_research/checkpoints.py:208,222`) and was outside the diagnostic execution path.

1. S2 removed its logits and PIL image references (probe line 215). S3 verified finite gradients and identical model parameter/buffer digests, cleared gradients with `model.zero_grad(set_to_none=True)`, checked every listed gradient was `None`, and deleted the gradient list, logits, loss, and target (lines 224–245). The gradient list held parameter references. The S3 PASS marker confirms these steps returned.
2. S4 started at 10:08:38.378061 and reset allocator peak counters through `begin` (lines 144–147, 247). It captured allocator and device-wide telemetry before deletion (line 248, log emitted at 10:08:38.487746).
3. It deleted the local model and input bindings, invoked `gc.collect()`, synchronized CUDA, called `torch.cuda.empty_cache()`, then synchronized CUDA again (lines 249–253). Reaching line 254 confirms the calls returned. No GC collection count was recorded. Deleting local bindings establishes removal of those references.
4. At line 254 it called `require(memory()["allocated"] == 0 and memory()["reserved"] == 0, ...)`. The nonzero allocated value made the first condition false, short-circuiting the reserved comparison. The separately evaluated error message captured all four counters. Line 51 raised RuntimeError. The exception marker was emitted at 10:08:38.768820 and the child re-raised it (lines 323–329). `finish("S4", ..., gpu=gpu())` at line 256 was unreachable, so the planned post-cleanup in-process device-wide sample and PASS marker are absent.

**CONFIRMED:** The failure occurred within the running diagnostic function, before interpreter shutdown. The traceback identifies line 254 and contains no native fault-handler message. Sources are `runs/phase3/gate_f3g_20261118_authorized/child.stderr.log:1–15` and `child.stdout.jsonl:15–20` in the same directory.

## CUDA memory accounting and measured resources

**CONFIRMED:** PyTorch's current allocated counter covers in-use allocator allocations, conventionally described as memory occupied by tensors. Current reserved counts bytes managed by its caching allocator, including in-use and retained capacity. The two max counters track the corresponding high-water marks since reset. S1–S4 reset peaks at entry, so S4's peaks include the live S3-end baseline it inherited. `empty_cache()` releases unused, releasable cached capacity. It leaves active allocations intact, and a segment with active blocks can retain other capacity. Synchronization waits for queued work. It does not clear live references, persistent library resources, or the CUDA context. Context and direct runtime/driver allocations outside the allocator are excluded from its counters. The probe's `nvidia-smi` query is a device-wide sample and includes other users of the GPU as well as CUDA memory outside the PyTorch allocator. These measurements have different scopes. Sources are probe lines 83–94, 139–152, 247–256 and installed `.venv/Lib/site-packages/torch/cuda/memory.py:212,513–581`. [PyTorch 2.11 CUDA memory management](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management)

| Sample time / source | Allocated bytes | Reserved bytes | Peak allocated / reserved bytes | Device-wide GPU |
|---|---:|---:|---:|---|
| 10:08:13.174588, child log line 3 | — | — | — | 838 MiB used / 3,056 free, 48 °C, 7% |
| 10:08:31.822533, S0 end, line 11 | 8,519,680 | 20,971,520 | 8,522,752 / 23,068,672 | — |
| 10:08:33.810605, S1 end, line 13 | 83,367,424 | 90,177,536 | 83,367,424 / 90,177,536 | — |
| 10:08:35.578836, S2 end, line 15 | 86,149,632 | 157,286,400 | 130,509,312 / 157,286,400 | — |
| 10:08:38.377231, S3 end, line 17 | 94,668,800 | 824,180,736 | 773,132,288 / 824,180,736 | — |
| 10:08:38.487746, S4 pre-cleanup log, line 19 | 94,668,800 | 824,180,736 | 94,668,800 / 824,180,736 | 1,719 MiB used / 2,175 free, 49 °C, 8% |
| 10:08:38.768820, S4 exception marker, line 20 | 18,087,936 | 44,040,192 | 94,668,800 / 824,180,736 | — |
| 10:08:47.103314, supervisor line 6 | — | — | — | 838 MiB used / 3,056 free, 48 °C, 6% |

**CONFIRMED:** Before imports, available RAM was 7,338,926,080 bytes of 16,780,754,944, with 33,304,551,424 bytes free on disk (10:08:13.235124). After imports and before CUDA initialization, available RAM was 6,706,675,712 bytes (10:08:30.650998). Both passed the 6 GiB floor. No post-workload or post-exit RAM was sampled, so its recovery is **UNKNOWN**. Device-wide usage returned to the initial sampled value of 838 MiB after child exit. That equality gives an aggregate observation at the tool's MiB resolution. Per-process residency and the intermediate GPU usage after cleanup but before exit are **UNKNOWN**. Sources are the authorized `child.stdout.jsonl:3–8,19–20` and `supervisor.jsonl:6`.

## Allocation ownership and acceptance criterion

**CONFIRMED:** Cleanup reduced allocated bytes by 76,580,864 and reserved bytes by 780,140,544. S0 already had 8,519,680 allocated bytes and 20,971,520 reserved after deleting its two tensors, synchronizing and emptying cache, before any model existed. This establishes that a nonzero post-cleanup reading can occur in this probe without a model. It does not link the S0 blocks to the S4 blocks. The S3 digest and gradient checks establish unchanged model state and cleared parameter gradients before S4. Sources are probe lines 164–175, 217–245 and authorized `child.stdout.jsonl:11,17,19–20`.

**UNKNOWN:** No allocator snapshot, allocation history, block addresses, allocator backend, or live-object ownership map was recorded. The 18,087,936 bytes cannot be assigned to a tensor, Python reference, native workspace, or another allocator client. PyTorch documents persistent cuBLAS workspaces as one possible kind of library state. Neither the documentation nor the observed sizes identifies a workspace in this run. Allocations outside the PyTorch allocator can contribute to device-wide usage but cannot directly account for its allocated counter. [PyTorch 2.11 cuBLAS workspace behavior](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cublas-workspaces)

**CONFIRMED:** Zero allocated and reserved is a valid literal requirement if the intended invariant is a fully empty PyTorch allocator at that exact point. As a general release criterion after CUDA execution, it needs a documented, justified allocator baseline and ownership context. Nonzero allocated bytes warrant investigation. Nonzero reserved bytes alone do not establish a leak. Conversely, zero PyTorch counters would still leave CUDA context, driver memory, and process-exit behavior outside the assertion's scope. The existing S4 FAIL is warranted under its specified criterion.

## Process exits and historical NVIDIA fault

**CONFIRMED:** The child PID 27920 exit was recorded at 10:08:41.442545 as 1 (0x00000001), after the uncaught Python RuntimeError. The original command result and the historical Gate F3 report (lines 334–343) record supervisor exit 1 as well. The supervisor JSONL records the child's status explicitly. The supervisor source returns 1 for a nonzero child status even with unchanged hashes and zero crash records (lines 294–320). The Python assertion is the observed cause of the unsuccessful run. No additional native failure was recorded.

**CONFIRMED:** The authorized probe queried the Application log with provider Application Error and Event ID 1000, starting at the launcher timestamp truncated to whole seconds (04:38:12 UTC), then filtered on the faulting PID in EventData. For exit 1 it waited five seconds before querying. At 10:08:47.023550 the supervisor recorded query success, zero matching events, and no historical signature. The saved `application-events.xml` is zero bytes. This rules out a matching Event 1000 **in the collected result set**. Along with the traceback and exit 1, it supports no observed recurrence in this attempt. Events logged later, under other providers or event IDs, or outside the PID filter are outside this capture. Sources are probe lines 259–278, 303–317 and authorized `supervisor.jsonl:3–6`.

| Historical run | Confirmed comparison |
|---|---|
| F3-D | `runs/phase3/gate_f3d_20261118/probe1.stdout.log:14` printed PASS, `probe1.stderr.log:11` recorded a native access violation, and `probe1.exit.txt:1` records -1073741819 (0xC0000005). `runs/phase3/gate_f3e_20261118/reference-events.xml.txt:1–4` preserves Event 1000 records 115551/115553 for PID 15452 and 115545/115547 for PID 17380, at unloaded NVIDIA module offset 0x83b0. |
| F3-E | Only the ordinary case returned 0xC0000005 in `runs/phase3/gate_f3e_20261118/results.jsonl:1–5`. `matrix-events.xml.txt:1–2` links records 115564/115562 to faulting PID 19204 at the same offset, including 04:04:39.2504607 UTC for record 115564. Use EventData PID for the crash, not the matrix's launcher PID. |
| F3-F | Four instrumented CPU cases exited 0 (`runs/phase3/gate_f3f_20261118/results.jsonl:1–4`). Saved metadata maps three earlier dumps to offset 0x83b0 in the unloaded NVIDIA DLL (`native-dump-metadata.jsonl:1–3`). The extracted metadata does not identify the caller or trigger. |
| Earlier F3-G | Available RAM of 5,949,403,136 bytes stopped preflight at 09:57:22.349389, before CUDA. Sources are `runs/phase3/gate_f3g_20261118/child.stdout.jsonl:5` and `child.stderr.log:1–9`. The historical report documents the separate PID-filtered event query at lines 324–326. |
| Authorized F3-G | Nonzero Python exit followed the explicit S4 assertion. No historical signature in the saved Event 1000 query. |

**UNKNOWN:** The inspected run records do not establish that an ASUS GPU mode change resolved the fault. There is no recorded controlled before/after comparison by GPU mode in the inspected evidence. The historical intermittent NVIDIA fault remains unresolved.

## Confirmed findings and unresolved questions

- **CONFIRMED:** The known model/input/output/loss references were dropped, gradients were cleared, and GC, synchronization and cache release calls returned before the exact-zero assertion failed.
- **CONFIRMED:** The bounded workload completed and the byte counters fell after cleanup. The single process did not demonstrate a successful ordinary exit through the probe's acceptance path.
- **UNKNOWN:** The owners and lifetimes of the remaining allocation blocks, whether post-exit RAM recovered, the device-wide value immediately after in-process cleanup, and the root trigger for the historical native fault.

## Recommended next gate

Keep F3 recovery deferred. Consider a separately authorized, bounded CUDA allocation-attribution diagnostic whose only goal is to capture allocator backend, allocation history/snapshots and live-object evidence from a post-CUDA-initialization baseline through cleanup. Capture post-cleanup device-wide and RAM measurements before any assertion can stop collection, and preserve a separately observed exit code and bounded Windows event window. Retain the existing assertion under this authorization. This recommendation requires human review and separate authorization before any execution.

## Phase 3 recovery responsibilities

| Role | Responsibility and authority |
|---|---|
| Codex | Implementation, diagnostic evidence collection, resource preflight, and remediation proposals. |
| Human researcher | Approves methodology changes and authorizes workload execution. |
| Technical reviewer | Independently reviews evidence and recommends **PASS**, **FAIL**, or **BLOCKED**. |

The technical reviewer recommends a disposition; the human researcher retains methodology approval and workload authorization. The owners of the remaining CUDA allocations are **UNKNOWN**. No speculative technical owner is assigned. The later Gate F3-I diagnostic stopped at the 8 GiB RAM floor before inference or cleanup, so those owners remain unresolved. The 256-update run and Phase 4 remain **NOT AUTHORIZED**. See the [Gate F3-I report](PHASE3_GATE_F3I_REPORT.md).

## Integrity and scope

**CONFIRMED:** Read-only inspection and comparison used PowerShell file hashing, file reads, and source searches. No Python process was launched, no CUDA operations ran, and no diagnostic or training workload was rerun. No code, packages, drivers, settings, existing documentation, checkpoints, logs, caches, manifests, or research artifacts were modified by this investigation. The sole created file is `docs/PHASE3_GATE_F3G1_REPORT.md`.

Integrity checks covered 63 inspected files, including the 59 initial inputs and four additional source references. SHA-256, size, and UTC last-write timestamps matched across the investigation comparisons. The six authoritative F3-G digests and captured file sizes/last-write times also match across the original before/after capture in `runs/phase3/gate_f3g_20261118_authorized/protected-hashes.json`. The investigation independently rehashed those six files against the recorded expected digests. The authorized probe SHA-256 is `a725ff73a232989d10e133b3254dcedb611836726d18d3ec82b5dec6eb8d8b1c`. The empty event capture SHA-256 is `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.
