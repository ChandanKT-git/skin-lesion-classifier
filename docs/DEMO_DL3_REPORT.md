# Gate DEMO-DL-3 — Stable Diffusion Text Encoder Download

**Result: PASS.** The missing FP16 text-encoder weight was downloaded into the existing pinned Hugging Face snapshot and validated. No model was loaded; no CUDA initialization, inference, or generation occurred. Stop here pending separate inference approval.

## Download identity and progress

- Repository: `stable-diffusion-v1-5/stable-diffusion-inpainting`
- Revision: `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb` (matches `ml/config.py` and cache `refs/main`)
- File: `text_encoder/pytorch_model.fp16.bin`
- API: project `.venv` Python 3.13.3, `huggingface_hub.hf_hub_download`, exact repo/revision/filename; existing default cache, no force-download.
- Destination: `C:\Users\Shivadharushni M\.cache\huggingface\hub\models--stable-diffusion-v1-5--stable-diffusion-inpainting\snapshots\8a4288a76071f7280aedbdb3253bdb9e9d5d84bb\text_encoder\pytorch_model.fp16.bin`
- Progress: **246,187,076 / 246,187,076 bytes (100%)**. File creation and last-write timestamps span about 59 seconds; timestamp-derived average throughput is about **3.98 MiB/s**. The noninteractive process did not emit a live tqdm bar, so this rate is derived from filesystem timestamps rather than a sampled Hub progress callback.
- Disk preflight: **28.51 GiB free**, above the 15 GiB requirement.

## Validation

- Exact file exists at the pinned snapshot path and is **246,187,076 bytes**, matching the Hub `x-linked-size` metadata.
- SHA-256: `05eee911f195625deeab86f0b22b115d7d8bc3adbfc1404f03557f7e4e6a8fd7`.
- A `local_files_only=True` call to the Hub API for the same revision and file returned that exact snapshot path.
- Cache `refs/main` equals the requested revision, and the corresponding snapshot directory contains all required components. No required snapshot file is missing.
- Tokenizer files present: `merges.txt`, `special_tokens_map.json`, `tokenizer_config.json`, `vocab.json`.
- Text encoder files present: `config.json`, `pytorch_model.fp16.bin`.
- Model index, scheduler config, UNet config/FP16 weights, and VAE config/FP16 weights are also present.
- No `.incomplete` file exists at the required snapshot file path. Three pre-existing `.incomplete` blobs remain in the cache and were preserved as instructed (8,376,164 bytes; 9,706,638 bytes; and 0 bytes). The 8,376,164-byte fragment has the same hash stem as the completed file; it remains an unreferenced partial blob alongside the complete snapshot file. No cache blobs were deleted.

The Hub warned that Windows symlinks are unavailable; it stored the completed snapshot file directly. The pinned snapshot path and local-only Hub lookup both resolve successfully.

## Integrity and restrictions

SHA-256 values for `pyproject.toml`, `requirements.txt`, `ml/config.py`, `ml/diffusion.py`, and `ml/generate.py` match the pre-download values recorded in Gate DEMO-DL-2. No project dependencies, source, datasets, research checkpoints, or other project artifacts were changed. No additional download process remains active.

| Requirement | Result |
|---|---|
| Same repository and pinned revision | PASS |
| Only requested missing file downloaded | PASS |
| Expected size and cache path | PASS |
| Tokenizer and text encoder present | PASS |
| Required pinned file complete; existing partial blobs preserved | PASS |
| Dependencies and research artifacts unchanged | PASS |
| CUDA, inference, or generation | NOT RUN |

Stop and await approval before inference.
