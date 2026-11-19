# Phase 3 Gate F: implementation status (incomplete)

**Result: BLOCKED. Gate F acceptance has not been met. Do not use the research draft for training.** Full research training, the 256-update feasibility experiment and Phase 4 were not started.

## Smoke constraints inspected

The existing `ml.phase3.run` exposes only S0–S4 and `Config` rejects non-smoke mode. S1 uses two images; S2 selects two to eight permitted class images and runs at most two successful updates in four attempts, with one warm-up success before fine-tuning. It records one snapshot per attempt, then a final checkpoint. S3 and score-record validation require smoke identities. The trainer rejects checkpointing with pending accumulation and smoke resume rejects counters beyond its caps. These restrictions cannot be removed to implement the approved research schedule.

The existing smoke source was not edited. Research draft files are outside `ml/phase3`, whose Python files are incorporated into smoke implementation identities. The existing smoke trainer regression tests passed: 3 passed in 11.74 seconds. The first sandboxed test invocation failed because pytest could not access its temporary directory; the successful rerun used an approved unrestricted command.

## Draft only

`ml/phase3_research/training.py` introduces a separate trainer draft with 5,120 warm-up and 20,480 fine-tuning successful updates, inherited optimizer and AMP state, eight microbatches per attempt, and the existing keyed data stream. It distinguishes research checkpoint schema from smoke. Its `run` method deliberately raises: there is no research execution interface or complete orchestration. The draft has not been validated as faithful or safe for research execution.

`ml/phase3_research/checkpoints.py` sketches two alternating hash-verified recovery slots. It caps each serialized slot at 256 MiB, with a nominal maximum of 768 MiB for two slots and one temporary payload, excluding small metadata. It refuses unowned directories and stale temporary writes and retains another verified slot during replacement. It has not undergone crash, concurrency, corruption, filesystem durability, size-limit, or real-checkpoint validation. This is a draft budget, not a demonstrated guarantee.

Both new modules passed Python syntax parsing. No research-mode test suite or CUDA replay validation has been completed.

## Required before acceptance

- Complete and independently validate the explicitly selected research execution path, full membership and provenance identities, exact optimizer/scheduler/AMP behavior and enforcement of all approved settings. Verify that research artifacts cannot be confused with smoke artifacts.
- Test and harden bounded checkpoint publication and recovery, including partial writes, corrupt slots, concurrent writers, disk-full behavior, rollback and preservation of historical artifacts. Establish the complete storage maximum including metadata and temporary files.
- Demonstrate a real EfficientNet-B4/CUDA process termination and fresh-process disk reload with AMP, two workers, skipped attempts, accumulation boundaries and the warm-up-to-fine-tuning transition. Compare uninterrupted and resumed model, optimizer, scheduler, scaler, RNG, stream and augmentation behavior. No such demonstration was performed.
- Perform appropriate research and smoke regression tests and document their exact scope and results. Then submit a complete Gate F report for human review.

The draft does not authorize or start any later work. A separate authorization remains required for the 256-update feasibility experiment, full research training and Phase 4.
