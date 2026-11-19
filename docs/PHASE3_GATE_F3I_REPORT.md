# Gate F3-I â€” Bounded CUDA Allocation Attribution

**Overall: BLOCKED.** The fresh launch preflight passed, strict EfficientNet-B4 initialization completed, and allocator-history snapshots were captured at baseline and initialization. The supervisor then observed available RAM below the approved 8 GiB floor and stopped the only diagnostic process. Inference and cleanup were not reached. The owners of Experiment C's two post-cleanup active blocks remain **UNKNOWN**.

No retry was made. The 256-update run and Phase 4 are **NOT AUTHORIZED** by this report.

## Decisions

| Gate F3-I check | Result | Evidence |
|---|---|---|
| Prelaunch RAM â‰¥8 GiB | PASS | `GlobalMemoryStatusEx`: 9,612,197,888 available bytes at 05:58:00.2175119 UTC; 9,611,489,280 bytes immediately before launch. Floor: 8,589,934,592 bytes. |
| Prelaunch free VRAM â‰¥2 GiB | PASS | RTX 3050 UUID `GPU-c72a2b96-edf9-418c-4df4-70cebb9c2b09`: 2,913 MiB free at both preflight samples. Floor: 2,048 MiB. |
| Approved checkpoint identity | PASS | SHA-256 `23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e`; matched before launch and in the child record. |
| History enabled before model initialization | PASS | PyTorch 2.11.0+cu128 `_record_memory_history(enabled="all", context="all", stacks="all", max_entries=20000, clear_history=True)` was called before model construction/transfer. Baseline snapshot was saved. |
| Strict B4 initialization and tensor/block correlation | PASS | The child reached the initialized snapshot and recorded 720 model parameter/buffer tensor addresses. All 720 active allocator blocks matched one-to-one by address range to those tensor storage records. Their allocation frames include the B4 `.to("cuda:0")` path. |
| Inference at 380Ã—380 | BLOCKED | No forward or inference result event was emitted before the resource-floor stop. |
| Cleanup snapshots and post-cleanup live-object scan | BLOCKED | No after-GC or after-`empty_cache()` stage ran. No post-cleanup live-object/referrer inventory exists. |
| Attribution of C's two residual blocks | UNKNOWN | Neither C address/size pair was found among the new process's initialization active blocks or initialization allocation events. Cross-process identity is not inferred, and the diagnostic stopped before inference/cleanup. |
| Native fault | NOT OBSERVED | The supervisor's PID-filtered Application Error Event 1000 query recorded zero matching events. The child was stopped for the RAM floor. |

## Baseline and diagnostic design

The baseline is Experiment C's final snapshot, [`after_empty_cache.snapshot.json`](../runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/after_empty_cache.snapshot.json), and its event log, [`stdout.jsonl`](../runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/stdout.jsonl). The two target blocks are:

| C segment address / size | C active block address | Block size | Requested size |
|---|---:|---:|---:|
| 30,089,936,896 / 2,097,152 | 30,089,936,896 | 1,048,576 | 1,048,576 |
| 30,194,794,496 / 20,971,520 | 30,203,408,896 | 8,519,680 | 8,519,680 |

The isolated [`diagnostic.py`](../runs/phase3/gate_f3i_20261118/diagnostic.py) strictly loads the approved project `Detector` and checkpoint, uses eval mode and `torch.inference_mode()` with one FP32 `(1, 3, 380, 380)` input, and contains no backward, optimizer, training, or DataLoader path. It records CUDA allocator counters, inactive block bytes, `cudaMemGetInfo` total/free bytes, allocator snapshots/history, and model tensor storage pointers. After inference it would delete references, collect garbage, capture live CUDA tensors/referrers, call `empty_cache()`, and capture a final snapshot. The PowerShell [`run.ps1`](../runs/phase3/gate_f3i_20261118/run.ps1) performs the `GlobalMemoryStatusEx` and NVIDIA preflight before starting Python and monitors both floors while the single child runs.

No production source, configuration, architecture, resolution, dependency, driver, or allocator setting was changed. The new history recording is diagnostic instrumentation; no allocator backend or memory cap was set.

## Execution and resource stop

An initial supervisor invocation failed while initializing the PowerShell `MEMORYSTATUSEX.dwLength` field. It stopped before Python launch and before CUDA use. The struct length was corrected to 64 bytes; the subsequent invocation launched exactly one Python process (PID 7388). This was a supervisor setup correction, not a diagnostic retry.

All times below are UTC on 2026-11-18. Available-RAM minimum is **8,589,934,592 bytes**; free-VRAM minimum is **2,048 MiB**.

| Time | Event | Available RAM | Free VRAM | Result |
|---|---|---:|---:|---|
| 05:58:00.2175119 | Preflight | 9,612,197,888 | 2,913 MiB | Both floors pass |
| 05:58:00.2784545 | Immediately before Python launch | 9,611,489,280 | 2,913 MiB | Both floors pass |
| 05:58:10.258086 | Baseline allocator snapshot saved | See monitor samples | 2,913 MiB at nearby sample | Python/CUDA initialized; no allocator segments |
| 05:58:12.375966 | Initialized allocator snapshot saved | See monitor samples | 2,755 MiB at 05:58:12.5055462 | Strict B4 initialization completed |
| 05:58:13.1341754 | RAM floor breach | **8,552,411,136** | 2,733 MiB | 37,523,456 bytes below floor; supervisor stopped PID 7388 |
| 05:58:14.0021584 | Post-stop sample | 9,599,590,400 | 2,913 MiB | Above both floors after process termination |

The supervisor recorded child exit with a null exit-code field after force-stopping on the resource breach; it did not record a normal child exit code. PID 7388 was no longer present when checked. The Windows Application Error query count was zero. No inference, cleanup, or post-cleanup snapshot was recorded.

## Captured allocator evidence

| Stage | Allocated / active bytes | Reserved bytes | Inactive block bytes | Segments | Blocks (active / inactive) | Runtime total / free / used bytes |
|---|---:|---:|---:|---:|---:|---:|
| Baseline, before model | 0 | 0 | 0 | 0 | 0 / 0 | 4,292,345,856 / 3,404,778,702 / 887,567,154 |
| Initialized | 75,167,232 | 90,177,536 | 15,010,304 | 16 | 720 / 2 | 4,292,345,856 / 3,314,601,166 / 977,744,690 |
| Inference / after GC / after `empty_cache()` | NOT CAPTURED | NOT CAPTURED | NOT CAPTURED | NOT CAPTURED | NOT CAPTURED | NOT CAPTURED |

The baseline snapshot contains one history event (the snapshot itself). The initialized snapshot contains 737 device-history events: 1 snapshot event, 16 segment allocations, and 720 allocator allocations. All 720 initialized active blocks have Python stack frames. A representative stack runs through `torch.nn.Module.convert` / `_apply` / `.to`, ending at `diagnostic.py:192`, where the B4 model is transferred to CUDA. The current initialized model tensor inventory contains 720 parameter/buffer storages; each maps to one active allocator block by address range. The C target sizes (1,048,576 and 8,519,680 bytes) do not occur as active-block sizes or allocator `alloc` event sizes in the initialized snapshot. Neither C target address appears in that snapshot's initialization history.

The new snapshot addresses belong to another process. Address equality or inequality across processes does not establish allocation identity. The size/trace comparison above describes only the new process's **initialization**; it cannot attribute C's final post-inference blocks.

PyTorch emitted a warning that C++ context recording is unsupported on this Windows platform. Python allocation frames were captured, but native C++ stack attribution was not available. The snapshots are [`baseline.snapshot.json`](../runs/phase3/gate_f3i_20261118/attempt_001/baseline.snapshot.json) and [`initialized.snapshot.json`](../runs/phase3/gate_f3i_20261118/attempt_001/initialized.snapshot.json); the structured event and monitor records are [`python.stdout.log`](../runs/phase3/gate_f3i_20261118/python.stdout.log) and [`monitor.jsonl`](../runs/phase3/gate_f3i_20261118/monitor.jsonl).

## Attribution conclusion

**C block 30,089,936,896 / 1,048,576 bytes: UNKNOWN.** No same-address or same-size active block/allocation event appeared in the new initialization evidence. No post-inference or cleanup capture was reached.

**C block 30,203,408,896 / 8,519,680 bytes: UNKNOWN.** No same-address or same-size active block/allocation event appeared in the new initialization evidence. No post-inference or cleanup capture was reached.

The initialization correlation demonstrates that this PyTorch version's Python frames and model tensor pointers can map ordinary B4 parameter allocations to active allocator blocks. It does not establish that either C residual was a model parameter, output, workspace, Python-retained tensor, or another allocator client. No leak conclusion is supported. No production cleanup or zero-allocation assertion change is recommended from this blocked run.

## Integrity and hashes

The original C `after_empty_cache.snapshot.json`, C `stdout.jsonl`, and approved B4 checkpoint SHA-256 values captured before the diagnostic matched after it. No existing C evidence or checkpoint was modified. The supervisor script was intentionally corrected once before the sole Python launch; its final hash is reported below. Hashes cover all C folder files, the C diagnostic scripts and allocator-attribution probe inspected as inputs, the checkpoint, the existing G2 report, and all F3-I files present at report creation other than this report itself.

```text
C70D267006EEF0EC5A2CDD3CEA1D10836DC308776364591BF67DA4753C98EBEF  docs/PHASE3_GATE_F3G2_REPORT.md
A674927A7978DF4CF9C994B1028E9794FDBF7A7D63D80D9A9FD2BA5AEB2ADF46  runs/phase3/gate_f3g2_allocation_attribution/probe.py
542AB673B85B6F4308B774F13510245AD2603619388CC14F493B31140C247BDB  runs/phase3/gate_f3g2_manual/b4_lifecycle.py
B787324F1CC5B98C6770BE7B4198C2632F3E6DDEB097C0AF129D69E874B351C5  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/after_empty_cache.snapshot.json
5D270E6D21022C39885BEABC8451D23D39830EE2977C0C62593528E4BA198FD7  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/after_gc.snapshot.json
CC413701A7E9B8950207BF0006D795210D1528605D877BDB04D994C0D7201A07  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/application-events.xml
4F53CDA18C2BAA0C0354BB5F9A3ECBE5ED12AB4D8E11BA873C2F11161202B945  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/baseline.snapshot.json
CDF8F05C0A07CDE267599ECB1D7081574FD818FE5AD86F9F4B560398BA0E64FE  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/forward.snapshot.json
E8DD73A6EEA8C6B25ECCBD512C87DAF2D8A2249609D036779EDB1EC3BA6B549B  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/initialized.snapshot.json
70DC7820E23685892D56E0D7FB02AFABEF29C4796771903B398F22526334C661  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/monitor.jsonl
D1A953B1DD2440861EA99C3315AF43B766638BEE9045233F9A0DDB0E46AE8507  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/runner.stderr.log
1F6236BE5BCA062761189210479CD4D346FEF5D1F7DCFB7D92177C3C7515EAA5  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/status.json
74415911720ABA3724E75A542B28CF534DF24678C7AD652381799C8753085A87  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/stderr.log
E4AE8B0ED3043097CA663EC11AEB8F55ACC36EB2FB62139B5D73859B770C4F26  runs/phase3/gate_f3g2_manual/C_20261118T052307Z_073f3a17787d4004b28149f757c24340/stdout.jsonl
A7A942C3DA15FA30F24140C76846B775C892B1BD1248E0F4425E05DB65EC5F87  runs/phase3/gate_f3g2_manual/experiment_c.py
044233CF7123DC26D778272566DFA484B7A9B02878C003E29EBE3A04982118E1  runs/phase3/gate_f3g2_manual/experiment_e.py
2F558FF5FBB26638FB16E7173E9F83484710072D4021C1FDFDC5689DA547DA96  runs/phase3/gate_f3i_20261118/application-events.xml
768C05E14C6EF99AC5C0F92A9EE51FB9B3E6971937449D560E2C67CB1CB0EACF  runs/phase3/gate_f3i_20261118/attempt_001/baseline.snapshot.json
954CEDEE94A767F92D911F9257099EE5CE29056112057003FD4CD0FEC18A85D6  runs/phase3/gate_f3i_20261118/attempt_001/initialized.snapshot.json
57239B55EDEE4F796140D2DDC80EF525E57CF5827A00499793791C0A219708EA  runs/phase3/gate_f3i_20261118/diagnostic.py
0998CF19051398DA43D9B46833AB1A133DFCE8CA256A21798D333FF40B02E04B  runs/phase3/gate_f3i_20261118/monitor.jsonl
0726BB3E468A8E0E6C5A203FCCF65EC033ECFE273F034C8F081E11DA8223208D  runs/phase3/gate_f3i_20261118/python.stderr.log
5D92F63AB350B6066A3E59EC2286DF184E15DFFB3573FACCD223C1053DAAA129  runs/phase3/gate_f3i_20261118/python.stdout.log
CD60E09C71501DDD6EEEC71E40B23B46F77BD5B4D3C2332ADD8538A8EF70E84E  runs/phase3/gate_f3i_20261118/run.ps1
4B31164DEE5B84E3D8339E1691E228A1DAD8C61F27ECE0F3BE8E2B102D09C3FF  runs/phase3/gate_f3i_20261118/status.json
23AB8BCD5BDBEF61A7A43B91ADCAD81F622FD7F36FB4935A569828D77888C44E  runs/phase3/weights/efficientnet_b4_rwightman-23ab8bcd.pth
```

The F3-I directory contains one Python diagnostic PID only. This run performed no backward pass, optimizer update, DataLoader work, training, inference forward, cleanup, or retry. The process did initialize CUDA and transfer the approved model before the RAM floor was breached. The 256-update run and Phase 4 remain unauthorized.

## Phase 3 recovery responsibility matrix

| Role | Responsibility and authority |
|---|---|
| Codex | Implementation, diagnostic evidence collection, resource preflight, and remediation proposals. |
| Human researcher | Approves methodology changes and authorizes workload execution. |
| Technical reviewer | Independently reviews evidence and recommends **PASS**, **FAIL**, or **BLOCKED**. |

The human researcher retains approval of methodology changes and authorization of workload execution. The technical reviewer provides an independent recommendation. Ownership of both C residual CUDA allocations remains **UNKNOWN**; no speculative technical owner is assigned. Gate F3-I is **BLOCKED** at its RAM floor. The 256-update run and Phase 4 are not authorized. Stop for human review.

