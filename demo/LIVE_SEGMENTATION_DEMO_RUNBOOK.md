# Live Phase 2 Segmentation Demonstration

The runner demonstrates real ISIC2019 training images using the existing Phase 2 MedSAM implementation, binary mask validation, and background extraction. It supports one image, a selected sequence, or one Phase 2 audit representative from each of the eight classes. It does not claim clinical segmentation accuracy.

## Commands for the professor

Run from PowerShell at the project root:

```powershell
Set-Location 'C:\Users\Shivadharushni M\Desktop\Syn'
$env:HF_HUB_OFFLINE = '1'
```

### One specified image — fresh inference

```powershell
.venv\Scripts\python.exe demo\live_segmentation_demo.py --image-id ISIC_0031430 --fresh-inference --open-each --output-dir demo\live_segmentation\multiple\single_demo
```

### Three specified images — fresh inference, sequential viewers

```powershell
.venv\Scripts\python.exe demo\live_segmentation_demo.py --image-ids ISIC_0031430 ISIC_0063047 ISIC_0033844 --fresh-inference --open-each --output-dir demo\live_segmentation\multiple\three_demo
```

### One audited representative from each of eight classes — fresh inference

```powershell
.venv\Scripts\python.exe demo\live_segmentation_demo.py --all-classes --fresh-inference --open-each --output-dir demo\live_segmentation\multiple\eight_class_demo
```

The runner prints and verifies the selected IDs and their GroundTruth class labels before loading MedSAM or starting inference. The fixed selections are:

| Class | Image ID | Phase 1 `test_fold` |
|---|---|---:|
| NV | `ISIC_0066739` | 3 |
| MEL | `ISIC_0067704` | 1 |
| BCC | `ISIC_0058483` | 4 |
| BKL | `ISIC_0072737` | 2 |
| AKIEC | `ISIC_0031430` | 2 |
| SCC | `ISIC_0063047` | 1 |
| VASC | `ISIC_0033844` | 4 |
| DF | `ISIC_0060129` | 1 |

All are selected from the 56-image Phase 2 audit sample. The runner checks the training GroundTruth, training metadata, Phase 1 fold manifest, and Phase 2 selection label. It does not scan or process the full dataset.

### Cache-only demonstration; no GPU inference

```powershell
.venv\Scripts\python.exe demo\live_segmentation_demo.py --all-classes --use-cache --no-open --output-dir demo\live_segmentation\multiple\cache_replay
```

The terminal reports `NOT PERFORMED — verified Phase 2 mask cache reused` for every image. This mode verifies existing audit images/masks and produces the same three-panel visualizations without loading MedSAM. It must be described as cache reuse, not live inference.

To use the viewer sequentially, pass `--open-each`. The runner opens one PNG, waits for the viewer to be closed and Enter to be pressed, then opens the next. Use `--no-open` to save all results without opening windows; it is also the default if neither presentation option is supplied.

## Processing and safeguards

Images are processed sequentially. Fresh mode checks available physical RAM and free VRAM before loading the checkpoint and again before each image, using floors of 6 GiB RAM and 2 GiB free VRAM. It resolves the offline MedSAM checkpoint and requires the exact config/weight fingerprints recorded by the Phase 2 audit. It loads one model for the whole sequence and calls `ml.segmentation.segment` with one image at a time. The approved 256×256 Phase 2 input and preprocessing are unchanged. No cached mask is consulted in fresh mode.

Each mask is validated as binary. `ml.background.extract_background` is used unchanged: lesion pixels are white and all other pixels retain their source values. After each image, temporary arrays are released and Python garbage collection runs. On a resource-floor breach or other failure, the process stops and prints completed and remaining image IDs.

## Outputs

- Cache mode: `demo/live_segmentation/multiple/IMAGE_ID.png` and matching `IMAGE_ID.json` by default. To preserve and rerun cache demonstrations, choose a new directory with `--output-dir`, as in the cache-only command above.
- Fresh mode: `demo/live_segmentation/multiple/fresh/IMAGE_ID.png` and matching JSON by default. The commands above use their own named output directories, each with a `fresh` subdirectory.

Fresh results use a separate `fresh` subdirectory so they never overwrite the cache-only visualizations created during validation. The runner refuses to overwrite any existing PNG or JSON in the selected output location. `--output-dir` selects a new base path when a demonstration is repeated; do not delete an existing result to force a rerun.

Each visualization contains the original 256×256 input, white-lesion/black-background mask, and white-filled extracted background. Titles include the image ID and verified class label. JSON records source, class, fold, inference/cache status, checkpoint identity, settings, mask coverage, resource preflight, and output path.

## Expected terminal output

The runner verifies cache and metadata first, prints the full selection list, then confirms the output names are unused. Fresh mode prints the measured RAM/VRAM preflight and states that cached masks are bypassed. Cache mode states that MedSAM was not run. For each image it prints a PASS line with class, inference status, foreground pixel count, and PNG path. Completion lists all processed IDs. Any failure exits nonzero and identifies completed and remaining images.

No fresh-inference runtime estimate is claimed: no multi-image GPU inference was run while preparing this runbook. The cache-only eight-image validation completed successfully; its duration is not presented as an inference estimate.

## Troubleshooting

- **An output already exists:** the runner refuses to overwrite it. Preserve the existing result; use the other mode-specific directory or a new, explicitly chosen output location.
- **Cache/source/implementation identity failure:** stop. Do not rebuild or overwrite Phase 2 artifacts.
- **Checkpoint is unavailable offline or its fingerprint differs:** stop; do not download or substitute a checkpoint.
- **RAM or VRAM floor failure:** the run stops and prints completed and remaining IDs. Close unrelated applications and only retry after measurements meet the displayed floors; do not lower resolution or thresholds.
- **CUDA/model error:** stop and preserve the error. Do not call cache mode fresh inference.
- **Viewer does not open:** use the printed PNG path manually. In `--open-each` mode, close the viewer and press Enter before advancing.

## Preparation validation

`--all-classes --use-cache --no-open` was run successfully. It selected the eight IDs in the table, verified their actual class labels and Phase 1 folds, and created eight readable 1440×720 PNGs with per-image JSON. All masks were binary and nondegenerate; background extraction preserved every unmasked source pixel and set masked pixels to white. Inference was **not performed**. The existing single-image demo output and Phase 1/Phase 2 artifacts were not overwritten. The eight-image fresh inference command above is documented but has not been run; it requires separate authorization.
