# Gate DEMO-DL-2 — Stable Diffusion Inpainting Download Report

**Decision: BLOCKED.** The cache was inspected and the pinned checkpoint identity was verified, but the missing text-encoder weights could not be retrieved because Hugging Face connections were refused. No inference or image generation was run. Stop here pending network availability and later approval for inference.

## Checkpoint identity and resources

- Project configuration: `ml/config.py` sets `SD_INPAINT_ID` to `stable-diffusion-v1-5/stable-diffusion-inpainting`.
- Cache `refs/main`: `8a4288a76071f7280aedbdb3253bdb9e9d5d84bb`.
- Download and metadata request used that same repository ID and revision.
- Free disk before the download attempt: **28.55 GiB**, above the required 15 GiB floor.
- Python: project `.venv` Python 3.13.3; `huggingface_hub` 1.33.0.

## Cache inventory

The snapshot at the pinned revision contains `model_index.json`, scheduler config, tokenizer files, UNet config and FP16 weights, and VAE config and FP16 weights. `text_encoder/config.json` is present, but its model weights are absent from the snapshot.

The metadata-only dry run identified the requested missing file as:

`text_encoder/pytorch_model.fp16.bin`

The cache also contains these pre-existing incomplete blobs. They were preserved:

| Blob | Size |
|---|---:|
| `05eee911f195625deeab86f0b22b115d7d8bc3adbfc1404f03557f7e4e6a8fd7.a9b21aed.incomplete` | 8,376,164 bytes |
| `770a47a9ffdcfda0b05506a7888ed714d06131d60267e6cf52765d61cf59fd67.246d7374.incomplete` | 9,706,638 bytes |
| `77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e.4581af32.incomplete` | 0 bytes |

The local incomplete-blob names do not identify their repository paths without Hub metadata, so their file mapping remains **UNKNOWN**. No incomplete files were deleted or overwritten by this gate. The dry run did not complete, so required-file completeness and checkpoint validation did not pass.

## Download attempt and stop reason

A single `.venv` process ran `snapshot_download` in metadata-only (`dry_run=True`) mode, restricted to `text_encoder/*`, against the pinned revision. The Hub client attempted five retries for:

`https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/resolve/8a4288a76071f7280aedbdb3253bdb9e9d5d84bb/text_encoder/pytorch_model.fp16.bin`

Each attempt failed with **`WinError 10061: No connection could be made because the target machine actively refused it`**. The client stopped after five retries and exited with `httpx.ConnectError`; no repeated download process was launched. Since this was a metadata-only check, no download progress occurred and no files were intentionally fetched in this gate.

## Integrity and validation

SHA-256 values recorded before and after the Hub check were unchanged:

| Protected project file | SHA-256 |
|---|---|
| `pyproject.toml` | `B466B0B29FC52DFCE8A6161EB990EB420BB8BA96DE4C36B9165948F676FB87D0` |
| `requirements.txt` | `CDBC11852F2E18335AE4C5F3706B6B275613C6D9757A0CA6775FF631A35843BC` |
| `ml/config.py` | `CE0D60C8E4415BDE3BB38144340FC1B10FC979A62EC5BF8966B2086FFA6D0B5F` |
| `ml/diffusion.py` | `1683CA2A267833F409CF8B898A2E4B3C67C468ED20799CF29E58EC95C06DCE68` |
| `ml/generate.py` | `EAA1AF8B5AB8A3465A27D71E3D3E94B79ABC6F20817C58E86784509242034934` |

No project dependency, research source, dataset, or approved checkpoint was modified. The project cache identity and existing files were left intact. No CUDA workload, model load, inference, or generation was started. No demo output was created.

## Gate results

| Requirement | Result |
|---|---|
| Repository ID and revision match project configuration/cache ref | PASS |
| Disk floor of 15 GiB | PASS (28.55 GiB available) |
| Missing file identified | PASS (`text_encoder/pytorch_model.fp16.bin`) |
| Required files downloaded and validated | BLOCKED (Hub connection refused) |
| Existing incomplete blobs preserved | PASS |
| Dependencies and protected project files unchanged | PASS |
| Inference or generation started | NO |

Stop after this report. Do not run inference until the missing files are available and separately authorized.
