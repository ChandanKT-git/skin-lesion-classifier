# Gate F3-R — Windows DataLoader multiprocessing diagnostic

**Result: PASS for the CPU-only diagnostic outside the execution sandbox.** The original Windows denial reproduced with plain Python inside the sandbox. All three probes passed unchanged under an approved, command-scoped unrestricted run. The evidence identifies the execution sandbox as the differentiating condition. The specific sandbox rule or Windows access-control entry was not identified. There is no evidence implicating antivirus or a project Dataset defect.

## Original failure and environment

The [original control traceback](../runs/phase3/gate_f3_20261118_retry/control.log) ends in `multiprocessing.connection.Pipe(duplex=False)`, line 575, when `_winapi.CreateFile` opens the client endpoint of the named pipe. The exact exception is `PermissionError: [WinError 5] Access is denied`. DataLoader had entered `__iter__` and was constructing its worker-result queue. The call failed before child-process creation, dataset serialization, worker initialization, or batch delivery.

The research entry point calls the trainer with the approved configuration. Its DataLoader uses `Presentations`, two workers, batch size 2, prefetch factor 2, pinned memory requested, sequential order and a seeded generator. No custom worker initializer is supplied. `Presentations` is a module-level dataset and uses presentation-keyed CutPaste. The interpreter is the project virtual environment's 64-bit CPython 3.13.3, based on `C:\Python313\python.exe`, with PyTorch 2.11.0+cu128 on Windows 11 build 26200. The default multiprocessing method was `spawn` in both runs.

## Controlled comparison

Run from the project root:

```powershell
.venv/Scripts/python.exe -B runs/phase3/gate_f3r_20261118/windows_workers.py
```

The first invocation ran in the workspace sandbox. The second used identical command text, interpreter and script under an explicit approval to execute outside the sandbox. The script hides CUDA devices and uses CPU data only. Its diagnostic collator reports real worker IDs and PIDs alongside standard collation.

| Probe | In the sandbox | Outside the sandbox |
|---|---|---|
| Standard-library one-way pipe and default spawn | FAIL at `_winapi.CreateFile`, before starting a child | PASS. Spawn child PID 7540 sent its PID and exited 0. |
| Minimal two-worker PyTorch DataLoader | FAIL at the worker-result queue pipe | PASS. Workers 0 and 1, PIDs 10476 and 6956, contributed four batches with correct values and order. |
| Project `Presentations` with two workers and synthetic RGB input | FAIL at the same queue pipe | PASS. Workers 0 and 1, PIDs 23496 and 17168, contributed eight batches. All 16 presentation IDs and 48 views aligned, and CPU replay matched bitwise. Views were 380×380. |

The sandboxed run exited 1. PyTorch also printed a secondary destructor error about missing `_shutdown` on the partially constructed iterator. The unrestricted run exited 0 in 9.07 seconds. Its project probe requested pinned memory and PyTorch reported that it was unused with no accelerator. CUDA pinning, GPU execution, and actual F3 interruption and restoration remain untested by this diagnostic.

## Remediation and preservation

The validated remedy is an approval scoped to the individual command outside the execution sandbox. A separately authorized F3 run should request approval for its specific supervisor command so the supervised workers can create their normal pipes. The CPU probe approval does not authorize a training command. No Windows policy, security software, dependency, multiprocessing method, worker count, trainer, Dataset, or checkpoint-store change was made.

New files are this report, [windows_workers.py](../runs/phase3/gate_f3r_20261118/windows_workers.py) and its synthetic PNG fixture. Before-and-after SHA-256 checks matched for the original attempt-zero slot and all three diagnostic logs. The preserved slot's whole-file SHA-256 is `bf92cbe15a70609c926fb03effc9fcb5c84a48ecae237c7f06da6afdebe51de7`.

No B4 model or CUDA runtime was initialized, and no training, scoring, checkpoint publication, or recovery experiment ran. F3 execution awaits explicit authorization.
