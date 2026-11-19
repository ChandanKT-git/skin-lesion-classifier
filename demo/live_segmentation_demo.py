"""Sequential, single- or multi-image live MedSAM demonstration."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from ml.background import extract_background
from ml.cache import array_digest, file_digest, identity
from ml.config import CLASSES, Config
from ml.data import _image_path, load_cache, split_paths
from ml.mask_cache import resolve_checkpoint
from ml.masks import validate_masks
from ml.segmentation import load_medsam, segment

AUDIT_DIR = PROJECT_ROOT / "runs/phase2_audit_seed21"
IMAGE_CACHE = AUDIT_DIR / "images.npy"
MASK_CACHE = AUDIT_DIR / "masks.npy"
IMAGE_MARKER = AUDIT_DIR / ".images"
MASK_MARKER = AUDIT_DIR / ".masks"
MASK_REPORT = AUDIT_DIR / "mask_validation.json"
SELECTIONS = AUDIT_DIR / "selected_images.csv"
OUTPUT_DIR = PROJECT_ROOT / "demo/live_segmentation/multiple"
REQUIRED_RAM = 6 * 1024**3
REQUIRED_VRAM = 2 * 1024**3

# Fixed, audited Phase 2 representatives. Actual GT class and fold membership are rechecked at runtime.
ALL_CLASS_REPRESENTATIVES = {
    "NV": "ISIC_0066739", "MEL": "ISIC_0067704", "BCC": "ISIC_0058483",
    "BKL": "ISIC_0072737", "AKIEC": "ISIC_0031430", "SCC": "ISIC_0063047",
    "VASC": "ISIC_0033844", "DF": "ISIC_0060129",
}
GT_CLASS_NAMES = dict(zip(CLASSES, ("NV", "MEL", "BCC", "BKL", "AKIEC", "SCC", "VASC", "DF")))


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def _verify_marker(marker_path: Path) -> dict[str, Any]:
    marker = _read_json(marker_path)
    if marker.get("schema") != 1 or identity(marker.get("dependencies", {})) != marker.get("identity"):
        raise ValueError(f"Cache identity is invalid: {marker_path}")
    hashes = marker.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError(f"Cache output hashes are missing: {marker_path}")
    for filename, expected in hashes.items():
        path = Path(filename)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if not path.is_file() or file_digest(path) != expected:
            raise ValueError(f"Cached output missing or changed: {path}")
    return marker


def _verified_audit(cfg: Config) -> tuple[np.ndarray, np.ndarray, dict[str, Any], list[str], dict[str, int]]:
    image_marker = _verify_marker(IMAGE_MARKER)
    mask_marker = _verify_marker(MASK_MARKER)
    report = _read_json(MASK_REPORT)
    if identity(report.get("dependencies", {})) != mask_marker.get("identity") or report.get("cache_identity") != mask_marker.get("identity"):
        raise ValueError("Mask validation report does not match the verified cache marker")
    entries = image_marker["dependencies"]["images"]
    names = [str(item[0]) for item in entries]
    if len(names) != len(set(names)):
        raise ValueError("Phase 2 audit cache contains duplicate image IDs")
    images, masks = load_cache(IMAGE_CACHE), load_cache(MASK_CACHE)
    if images.ndim != 4 or images.shape != (len(names), 256, 256, 3) or masks.shape != images.shape[:3]:
        raise ValueError(f"Unexpected Phase 2 cache shapes: images={images.shape}, masks={masks.shape}")
    if array_digest(images) != report["dependencies"].get("input_pixels"):
        raise ValueError("Phase 2 mask cache does not match the verified input image cache")
    expected_config = {"resolution": cfg.gen_res, "margin": cfg.sam_box_margin,
                       "batch_size": cfg.sam_batch_size, "tiny": cfg.tiny}
    if report["dependencies"].get("configuration") != expected_config:
        raise ValueError("Phase 2 cache configuration differs from the live demo")
    implementation = {name: file_digest(PROJECT_ROOT / "ml" / name) for name in
                      ("segmentation.py", "masks.py", "background.py", "anomaly.py", "config.py", "mask_cache.py", "cache.py")}
    if report["dependencies"].get("implementation") != implementation:
        raise ValueError("Current Phase 2 implementation hashes differ from the verified audit")

    paths = split_paths(cfg.data_root, "train")
    gt = pd.read_csv(paths.ground_truth)
    dataset_metadata = pd.read_csv(paths.metadata)
    if dataset_metadata.image.astype(str).duplicated().any():
        raise ValueError("Training metadata has duplicate image IDs")
    metadata_ids = set(dataset_metadata.image.astype(str))
    onehot = gt[list(CLASSES)].to_numpy()
    if not np.isfinite(onehot).all() or not np.all(onehot.sum(axis=1) == 1):
        raise ValueError("Training ground truth has invalid one-hot class rows")
    actual_labels = dict(zip(gt.image.astype(str), onehot.argmax(axis=1).astype(int)))
    manifest_path = cfg.data_root.parent / "processed/isic2019/fold_manifest.csv"
    if not manifest_path.is_file():
        manifest_path = PROJECT_ROOT / "data/processed/isic2019/fold_manifest.csv"
    manifest = pd.read_csv(manifest_path)
    if manifest.image.astype(str).duplicated().any():
        raise ValueError("Approved Phase 1 fold manifest has duplicate image IDs")
    manifest_rows = manifest.set_index(manifest.image.astype(str))
    class_map = {name: i for i, name in enumerate(CLASSES)}
    name_set = set(names)
    folds: dict[str, int] = {}
    selection = pd.read_csv(SELECTIONS).set_index("image")
    for image_id in names:
        if image_id not in actual_labels or image_id not in metadata_ids or image_id not in manifest_rows.index:
            raise ValueError(f"Audit sample {image_id} is missing from training GT, metadata, or approved fold manifest")
        if int(manifest_rows.loc[image_id, "label"]) != actual_labels[image_id]:
            raise ValueError(f"GT and Phase 1 manifest class disagree for {image_id}")
        if image_id not in selection.index:
            raise ValueError(f"Audit sample {image_id} is missing from Phase 2 selection metadata")
        class_name = GT_CLASS_NAMES[CLASSES[actual_labels[image_id]]]
        if str(selection.loc[image_id, "class"]) != class_name:
            raise ValueError(f"GT class and Phase 2 audit label disagree for {image_id}")
        folds[image_id] = int(manifest_rows.loc[image_id, "test_fold"])
    if len(name_set) != len(names):
        raise ValueError("Duplicate image IDs in audit cache")
    return images, masks, report, names, {"labels": actual_labels, "folds": folds}  # type: ignore[return-value]


def _class_label(image_id: str, labels: dict[str, int]) -> str:
    return GT_CLASS_NAMES[CLASSES[labels[image_id]]]


def _resolve_ids(args: argparse.Namespace, names: list[str], metadata: dict[str, Any]) -> list[str]:
    if args.all_classes:
        ids = [ALL_CLASS_REPRESENTATIVES[c] for c in ("NV", "MEL", "BCC", "BKL", "AKIEC", "SCC", "VASC", "DF")]
        for class_name, image_id in zip(("NV", "MEL", "BCC", "BKL", "AKIEC", "SCC", "VASC", "DF"), ids):
            if image_id not in names or _class_label(image_id, metadata["labels"]) != class_name:
                raise ValueError(f"Pinned representative {image_id} does not verify as {class_name} in the Phase 2 audit")
            if metadata["folds"][image_id] == 0:
                raise ValueError(f"Representative {image_id} is in outer fold 0 test membership")
        return ids
    ids = [args.image_id] if args.image_id else list(args.image_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Specify one or more unique image IDs")
    for image_id in ids:
        if image_id not in names:
            raise ValueError(f"{image_id} is not in the existing Phase 2 audit sample")
    return ids


def _available_ram() -> int:
    if sys.platform != "win32":
        raise RuntimeError("Fresh MedSAM preflight requires Windows GlobalMemoryStatusEx")

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) or status.ullTotalPhys == 0 or status.ullAvailPhys == 0:
        raise RuntimeError("GlobalMemoryStatusEx failed or returned invalid RAM measurements")
    return int(status.ullAvailPhys)


def _preflight() -> dict[str, float]:
    ram = _available_ram()
    if ram < REQUIRED_RAM:
        raise RuntimeError(f"Available RAM {ram / 1024**3:.2f} GiB is below the 6 GiB demo floor")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; fresh MedSAM inference was not started")
    free, total = torch.cuda.mem_get_info()
    if not (0 < free <= total) or free < REQUIRED_VRAM:
        raise RuntimeError(f"Free VRAM {free / 1024**3:.2f} GiB is invalid or below the 2 GiB demo floor")
    print(f"Preflight PASS: available RAM={ram / 1024**3:.2f} GiB; free VRAM={free / 1024**3:.2f}/{total / 1024**3:.2f} GiB", flush=True)
    return {"available_ram_gib": ram / 1024**3, "free_vram_before_gib": free / 1024**3, "total_vram_gib": total / 1024**3}


def _resource_guard() -> None:
    ram = _available_ram()
    if ram < REQUIRED_RAM:
        raise RuntimeError(f"Resource floor breached: available RAM {ram / 1024**3:.2f} GiB < 6 GiB")
    free, total = torch.cuda.mem_get_info()
    if not (0 < free <= total) or free < REQUIRED_VRAM:
        raise RuntimeError(f"Resource floor breached: free VRAM {free / 1024**3:.2f}/{total / 1024**3:.2f} GiB; minimum 2 GiB")


def make_visual(image: np.ndarray, mask: np.ndarray, background: np.ndarray, image_id: str,
                class_name: str, mode: str, output: Path) -> None:
    canvas = Image.new("RGB", (1440, 720), (11, 18, 32))
    draw = ImageDraw.Draw(canvas)
    font_dir = Path("C:/Windows/Fonts")
    def font(name: str, size: int) -> ImageFont.ImageFont:
        path = font_dir / name
        return ImageFont.truetype(str(path), size) if path.is_file() else ImageFont.load_default()
    reg, bold = "segoeui.ttf", "segoeuib.ttf"
    draw.text((64, 34), "PHASE 2 SEGMENTATION  /  REAL IMAGE", font=font(bold, 13), fill=(112, 188, 180))
    draw.text((64, 58), "MedSAM Segmentation Demonstration", font=font(bold, 31), fill=(246, 248, 252))
    draw.text((64, 108), f"{image_id}  |  Class: {class_name}  |  256 x 256  |  Mode: {mode}", font=font(reg, 15), fill=(173, 185, 202))
    badge = "REAL ISIC2019 IMAGE  -  NOT SYNTHETIC"
    draw.rounded_rectangle((1033, 54, 1374, 94), radius=18, fill=(218, 246, 232))
    draw.text((1050, 67), badge, font=font(bold, 12), fill=(20, 93, 65))
    panels = [("01", "Original dermoscopic image", "256px Phase 2 model input", Image.fromarray(image), Image.Resampling.LANCZOS),
              ("02", "Binary lesion mask", "White = lesion  |  black = background", Image.fromarray(mask * 255).convert("RGB"), Image.Resampling.NEAREST),
              ("03", "Extracted background", "Mask pixels filled white", Image.fromarray(background), Image.Resampling.LANCZOS)]
    panel_y, panel_w, panel_h, gap, start_x, side = 166, 424, 470, 24, 60, 360
    for i, (number, title, subtitle, panel, resample) in enumerate(panels):
        x = start_x + i * (panel_w + gap)
        draw.rounded_rectangle((x, panel_y, x + panel_w, panel_y + panel_h), radius=16, fill=(247, 249, 252), outline=(218, 225, 234))
        draw.rounded_rectangle((x + 20, panel_y + 20, x + 56, panel_y + 48), radius=8, fill=(225, 235, 246))
        draw.text((x + 29, panel_y + 24), number, font=font(bold, 13), fill=(44, 76, 116))
        draw.text((x + 68, panel_y + 19), title, font=font(bold, 16), fill=(24, 37, 57))
        draw.text((x + 24, panel_y + 54), subtitle, font=font(reg, 12), fill=(92, 108, 128))
        px, py = x + (panel_w - side) // 2, panel_y + 80
        canvas.paste(panel.resize((side, side), resample), (px, py))
        draw.rectangle((px - 1, py - 1, px + side, py + side), outline=(207, 215, 226))
        draw.text((x + 24, panel_y + 446), f"{image_id}  |  {class_name}", font=font(bold, 12), fill=(77, 94, 117))
    draw.line((64, 654, 1376, 654), fill=(48, 62, 82))
    draw.text((64, 670), "Engineering demonstration only. No clinical segmentation accuracy claim.", font=font(reg, 13), fill=(187, 197, 211))
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, format="PNG", optimize=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--image-id", help="Process one Phase 2 audit image ID.")
    selection.add_argument("--image-ids", nargs="+", help="Process several Phase 2 audit image IDs sequentially.")
    selection.add_argument("--all-classes", action="store_true", help="Select the pinned audited representative for each of eight classes.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh-inference", action="store_true", help="Run MedSAM inference; never reuse cached masks.")
    mode.add_argument("--use-cache", action="store_true", help="Reuse verified Phase 2 masks; no inference.")
    presentation = parser.add_mutually_exclusive_group()
    presentation.add_argument("--open-each", action="store_true", help="Open each result in order; close viewer and press Enter to continue.")
    presentation.add_argument("--no-open", action="store_true", help="Save all results without opening viewer windows (default).")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / Config.data_root)
    parser.add_argument("--output-dir", type=Path, help="Choose a new output directory; existing files are never overwritten.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = Config(data_root=args.data_root, gen_res=256, sam_box_margin=0.1, sam_batch_size=2, tiny=False)
    print("[1/5] Verifying Phase 2 audit cache, implementation, and class metadata...", flush=True)
    started = time.perf_counter()
    images, masks, mask_report, names, meta = _verified_audit(cfg)
    ids = _resolve_ids(args, names, meta)
    classes = {image_id: _class_label(image_id, meta["labels"]) for image_id in ids}
    mode = "FRESH INFERENCE" if args.fresh_inference else "VERIFIED CACHE"
    print("Selected images (Phase 2 audit sample; training metadata and Phase 1 fold manifest verified):", flush=True)
    for image_id in ids:
        print(f"  {image_id} — {classes[image_id]} (test_fold={meta['folds'][image_id]})", flush=True)
    base_output_dir = args.output_dir or OUTPUT_DIR
    if not base_output_dir.is_absolute():
        base_output_dir = PROJECT_ROOT / base_output_dir
    output_dir = base_output_dir / "fresh" if args.fresh_inference else base_output_dir
    outputs = {i: (output_dir / f"{i}.png", output_dir / f"{i}.json") for i in ids}
    existing = [str(p) for pair in outputs.values() for p in pair if p.exists()]
    if existing:
        raise FileExistsError("Refusing to overwrite existing demo outputs: " + ", ".join(existing))
    print(f"      PASS: {len(ids)} unique selections; output names are unused.", flush=True)

    checkpoint_info = mask_report["dependencies"]["checkpoint"]
    resource_info: dict[str, float] | None = None
    model = None
    inference_per_image: dict[str, float] = {}
    try:
        if args.fresh_inference:
            print("[2/5] Checking resource floors and loading the approved MedSAM once...", flush=True)
            resource_info = _preflight()
            checkpoint = resolve_checkpoint(cfg)
            if checkpoint.fingerprint != mask_report["dependencies"]["checkpoint"]:
                raise RuntimeError("Resolved MedSAM checkpoint fingerprint differs from the Phase 2 audit")
            checkpoint_info = {"repo": cfg.medsam_checkpoint, "revision_ref": cfg.medsam_revision,
                               "resolved_snapshot": checkpoint.path.name if checkpoint.path else "unknown", **checkpoint.fingerprint}
            model = load_medsam(cfg, "cuda", checkpoint.path)
            print("[3/5] Fresh inference mode active; cached masks will not be used.", flush=True)
        else:
            print("[2/5] Verified cache mode: MedSAM inference NOT PERFORMED for every selected image.", flush=True)
            print("[3/5] Selecting only the corresponding verified cached masks.", flush=True)

        completed: list[str] = []
        for position, image_id in enumerate(ids, start=1):
            output, metadata_path = outputs[image_id]
            row = names.index(image_id)
            image = np.array(images[row], copy=True)
            if image.shape != (256, 256, 3) or image.dtype != np.uint8:
                raise ValueError(f"Invalid Phase 2 source image for {image_id}: {image.shape}, {image.dtype}")
            source_path = _image_path(cfg.data_root, image_id)
            if file_digest(source_path) != _read_json(IMAGE_MARKER)["dependencies"]["images"][row][1]:
                raise ValueError(f"Raw source hash differs from Phase 2 cache for {image_id}")
            if args.fresh_inference:
                _resource_guard()
                assert model is not None
                tic = time.perf_counter()
                mask = segment(model, image[None, ...], cfg, "cuda", batch_size=1)[0]
                inference_per_image[image_id] = time.perf_counter() - tic
                status = "PERFORMED — fresh MedSAM inference; cache bypassed"
                mask_source = "fresh result from ml.segmentation.segment"
            else:
                mask = np.array(masks[row], copy=True)
                status = "NOT PERFORMED — verified Phase 2 mask cache reused"
                mask_source = str(MASK_CACHE.resolve())
            validate_masks(mask, (256, 256))
            background = extract_background(image, mask)
            if background.shape != image.shape or not np.all(background[mask == 1] == 255) or not np.array_equal(background[mask == 0], image[mask == 0]):
                raise RuntimeError(f"Background extraction validation failed for {image_id}")
            if np.std(image) < 1 or np.std(background) < 1 or np.unique(mask).size != 2:
                raise RuntimeError(f"Degenerate/blank output for {image_id}")
            make_visual(image, mask, background, image_id, classes[image_id], mode, output)
            with Image.open(output) as rendered:
                rendered.load()
                if rendered.format != "PNG" or rendered.mode != "RGB" or rendered.size != (1440, 720):
                    raise RuntimeError(f"Invalid visualization PNG for {image_id}")
            elapsed = time.perf_counter() - started
            result = {
                "source_image_id": image_id, "class_label": classes[image_id], "phase1_test_fold": meta["folds"][image_id],
                "source_path": str(source_path.resolve()), "source_partition": "ISIC2019 training",
                "processed_source": str(IMAGE_CACHE.resolve()), "mask_source": mask_source,
                "mode": mode, "inference_status": status, "checkpoint": cfg.medsam_checkpoint,
                "checkpoint_revision_ref": cfg.medsam_revision, "checkpoint_fingerprint": checkpoint_info,
                "mask_convention": "uint8 {0,1}; 1/white=lesion foreground, 0/black=background",
                "mask_foreground_pixels": int(np.count_nonzero(mask)), "mask_foreground_fraction": float(np.mean(mask)),
                "mask_shape": list(mask.shape), "background_rule": "ml.background.extract_background: set foreground pixels to 255; preserve all others",
                "configuration": {"resolution": cfg.gen_res, "sam_box_margin": cfg.sam_box_margin,
                                  "configured_batch_size": cfg.sam_batch_size, "actual_batch_size": 1, "tiny_model": cfg.tiny},
                "fresh_inference_seconds": inference_per_image.get(image_id, 0.0),
                "resource_preflight": resource_info if args.fresh_inference else None,
                "output_path": str(output.resolve()), "output_size": [1440, 720], "clinical_accuracy_claim": False,
            }
            metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            completed.append(image_id)
            print(f"[{position}/{len(ids)}] PASS {image_id} ({classes[image_id]}): {status}; foreground={np.count_nonzero(mask)}/65536; PNG={output}", flush=True)
            if args.open_each:
                os.startfile(str(output.resolve()))  # type: ignore[attr-defined]
                input("Close the image viewer, then press Enter for the next image...")
            del image, mask, background
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        print("[5/5] Complete: " + ", ".join(completed), flush=True)
        return 0
    except Exception as exc:
        print(f"STOP: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if "completed" in locals():
            remaining = [i for i in ids if i not in completed]
            print(f"Completed: {completed}; remaining: {remaining}", file=sys.stderr, flush=True)
        raise
    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
