# Phase 3 Gate F2 — reconstructed implementation and validation report

This report was reconstructed during Gate F3 preflight remediation. No original report was found in the accessible Phase 3 workspace, and the parent Git repository had no commits to recover it from. The reconstruction uses the original F2 tool outputs in the conversation, the existing source and tests, and read-only consistency checks performed during remediation.

## Implementation verified by source inspection

- `ml/phase3_research/training.py` implements a 5,120-success warm-up and a 20,480-success fine-tuning stage, with 256 successful updates per logical epoch. It reuses the approved B4 model and its BatchNorm handling, the shared CutPaste views and shuffled stream, SGD and GradScaler. Eight two-original microbatches account for 16 presentations and 48 views per attempt. A skipped AMP step consumes presentations and leaves the successful-update count and scheduler position unchanged.
- `ml/phase3_research/run.py` requires explicit fresh or resume selection for a single fold and tail class. It derives the complete class stream from verified outer-fit rows, verifies original-image bytes, requires the approved B4 initialization digest and CUDA, and derives provenance and runtime identities.
- The trainer uses the Gate F1 store for attempt zero and completed attempts. The state includes model and optimizer state, scheduler, scaler, RNGs, membership and cursor, and attempt and stage accounting. Publication errors stop the invocation. Recovery errors propagate with context. Smoke source and the Gate F1 store were outside the F2 edits.

## Recorded F2 validation

The original unrestricted command and terminal result are preserved in the F2 conversation:

```powershell
.venv/Scripts/python.exe -B -m pytest -q -x -p no:cacheprovider tests/test_phase3_research_training.py tests/test_phase3_research_checkpoints.py tests/test_phase3_training.py tests/test_phase3_data.py tests/test_phase3_integration.py --basetemp runs/phase3/verification/gate_f2_unrestricted
```

**36 passed in 18.44 seconds.** An earlier sandbox invocation failed on pytest temporary-directory permissions. Focused cases included synthetic replay across the stage boundary, actual CPU GradScaler overflow on a tiny synthetic model, retry exhaustion, commit failure and explicit recovery, F1 store tests, and smoke/data regressions. The CUDA RNG component in the synthetic trainer fixture was substituted. No real F2 CUDA process restart was demonstrated.

Original F2 static results:

- `.venv/Scripts/ruff.exe check --no-cache ml/phase3_research tests/test_phase3_research_training.py` passed.
- `.venv/Scripts/mypy.exe --follow-imports=silent ml/phase3_research/training.py ml/phase3_research/run.py` passed for the two specified modules. The earlier package-wide check reported eight errors in the existing F1 checkpoint module, so no package-wide mypy pass is claimed.

During remediation, Ruff and the two-module mypy check passed again. Pytest collection of the same five files found 36 tests. Their bodies were not rerun during remediation. The original command did not request JUnit output, no standalone F2 test log was located in accessible workspace files, and the historical pytest temp directory was inaccessible in the current sandbox. The recorded terminal output is the evidence for the original pass count and duration. No historical per-test timings or full-suite pass are claimed.

## Validation limit

Gate F2 did not establish real B4/CUDA checkpoint size, fresh-process recovery, or numerical replay equivalence. No full epoch, 256-update feasibility run, or Phase 4 work was executed in F2.
