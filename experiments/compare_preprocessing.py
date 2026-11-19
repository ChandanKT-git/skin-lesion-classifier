"""56-image preprocessing comparison, isolated from all production caches."""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from experiments.comparison_metrics import measurements
from experiments.comparison_visuals import comparison_panel
from experiments.medsam_preprocessing import infer_condition
from ml.background import extract_background
from ml.cache import file_digest, file_identities
from ml.config import Config
from ml.data import _image_path, load_cache
from ml.mask_cache import resolve_checkpoint, runtime_identity
from ml.segmentation import load_medsam, otsu_box


def save_example(directory: Path, image: np.ndarray, a: np.ndarray, b: np.ndarray, exact: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "masks.npz", current=a, official_input=b, official_exact_post=exact)
    Image.fromarray(image).save(directory / "original.png")
    for name, mask in (("current", a), ("official", b)):
        Image.fromarray(mask * 255).save(directory / f"{name}_mask.png")
        Image.fromarray(extract_background(image, mask)).save(directory / f"{name}_background.png")
    comparison_panel(image, a, b, directory / "comparison.png")


def summary(table: pd.DataFrame) -> dict:
    columns = [column for column in table if column.startswith(("a_", "b_"))]
    return {"image_count": len(table),
            "means": table[columns].mean().to_dict(), "medians": table[columns].median().to_dict(),
            "a_empty": int(table.a_empty.sum()), "b_empty": int(table.b_empty.sum()),
            "a_full": int(table.a_full.sum()), "b_full": int(table.b_full.sum()),
            "a_multiple_16px_components": int((table.a_components_at_least_16px > 1).sum()),
            "b_multiple_16px_components": int((table.b_components_at_least_16px > 1).sum())}


def audit_resolution(model, cfg: Config, device: str, selected: pd.DataFrame, boxes: np.ndarray,
                     audit: Path, out: Path) -> dict:
    images = load_cache(audit / "images.npy")
    a, _ = infer_condition(model, images, boxes, cfg, device, False, cfg.sam_batch_size)
    b, exact = infer_condition(model, images, boxes, cfg, device, True, cfg.sam_batch_size)
    previous = load_cache(audit / "masks.npy")
    records = []
    for index, row in selected.iterrows():
        record = {"image": row.image, "class": row["class"], **measurements(a[index], b[index], exact[index]),
                  "a_matches_prior_audit": bool(np.array_equal(a[index], previous[index]))}
        records.append(record)
        comparison_panel(images[index], a[index], b[index], out / f"{row.image}.png")
    np.savez_compressed(out / "masks.npz", current=a, official_input=b, official_exact_post=exact)
    table = pd.DataFrame(records)
    table.to_csv(out / "image_metrics.csv", index=False)
    return {**summary(table), "prior_audit_equal_images": int(table.a_matches_prior_audit.sum())}


def run(root: Path, audit: Path, out: Path) -> None:
    if out.exists() and (out / "experiment.json").exists():
        raise FileExistsError("experiment already exists; choose a new output directory to preserve it")
    selected = pd.read_csv(audit / "selected_images.csv")
    recorded = pd.read_csv(audit / "mask_observations.csv").set_index("image").loc[selected.image]
    assert len(selected) == 56 and selected.image.nunique() == 56
    assert selected.groupby("class").size().eq(7).all()
    boxes = recorded[["prompt_x0", "prompt_y0", "prompt_x1", "prompt_y1"]].to_numpy(np.float32)
    audit_images = load_cache(audit / "images.npy")
    assert np.array_equal(boxes, np.stack([otsu_box(image, 0.1) for image in audit_images]))
    out.mkdir(parents=True, exist_ok=True)
    cfg = Config(data_root=root)
    checkpoint = resolve_checkpoint(cfg)
    expected = json.loads((audit / ".masks").read_text())["dependencies"]["checkpoint"]
    assert checkpoint.fingerprint == expected, "checkpoint differs from original audit"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    model = load_medsam(cfg, device, checkpoint.path)
    assert getattr(model.config.vision_config, "image_size", None) == 1024
    records, prompts = [], []
    for index, row in selected.iterrows():
        path = _image_path(root, row.image)
        with Image.open(path) as source:
            image = np.array(source.convert("RGB"))
            replay = np.asarray(source.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC))
        assert np.array_equal(replay, audit_images[index]), "source image differs from original audit"
        height, width = image.shape[:2]
        native_box = boxes[index] * np.array([width / 256, height / 256, width / 256, height / 256])
        native_box = native_box.astype(np.float32)
        a, _ = infer_condition(model, image[None], native_box[None], cfg, device, False, 1)
        b, exact = infer_condition(model, image[None], native_box[None], cfg, device, True, 1)
        save_example(out / "native" / row.image, image, a[0], b[0], exact[0])
        records.append({"image": row.image, "class": row["class"], "height": height, "width": width,
                        "source_sha256": file_digest(path), **measurements(a[0], b[0], exact[0])})
        prompts.append({"image": row.image, "class": row["class"], "audit_xyxy": boxes[index].tolist(),
                        "native_xyxy": native_box.tolist(),
                        "model_xyxy": (native_box * np.array([1024 / width, 1024 / height,
                                                            1024 / width, 1024 / height])).astype(np.float32).tolist()})
        print(f"{index + 1}/56 {row.image}", flush=True)
    table = pd.DataFrame(records)
    table.to_csv(out / "image_metrics.csv", index=False)
    table.groupby("class").mean(numeric_only=True).to_csv(out / "class_summary.csv")
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2))
    replay_out = out / "audit256"
    replay_out.mkdir()
    replay_summary = audit_resolution(model, cfg, device, selected, boxes, audit, replay_out)
    experiment = {"created_utc": datetime.now(UTC).isoformat(), "checkpoint_sha256": checkpoint.fingerprint,
                  "reference_url": "https://github.com/bowang-lab/MedSAM/blob/main/MedSAM_Inference.py",
                  "reference_checked_utc": "2026-11-17", "runtime": runtime_identity(device),
                  "experimental_packages": {name: version(name) for name in ("scikit-image", "lazy-loader")},
                  "source_sha256": file_identities(list(Path("experiments").glob("*.py"))),
                  "sample_sha256": file_digest(audit / "selected_images.csv"),
                  "controls": {"native_batch_size": 1, "audit256_batch_size": cfg.sam_batch_size,
                               "prompts": "frozen audit xyxy mapped proportionally to native pixels; shared A/B",
                               "mask_polarity": "1=True=lesion", "mixed_precision": "float16 autocast on CUDA",
                               "primary_postprocess": "bilinear logits resize align_corners=False; logits > 0",
                               "exact_reference_post_sensitivity": "sigmoid before bilinear probability resize; >0.5",
                               "a_input": "bilinear antialias resize; /255 then ImageNet normalization",
                               "b_input": "skimage cubic order3 preserve_range antialias; uint8; minmax; CHW",
                               "minmax_epsilon": 1e-8,
                               "native_scope": "current segmenter on native input; no initial 256 resize in either arm",
                               "audit256_scope": "both use exact prior audit pixels; reproduces production input path"},
                  "native": summary(table), "audit256": replay_summary}
    (out / "experiment.json").write_text(json.dumps(experiment, indent=2))
    print(json.dumps(experiment, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Path("data/raw/isic2019"))
    parser.add_argument("--audit", type=Path, default=Path("runs/phase2_audit_seed21"))
    parser.add_argument("--out", type=Path, default=Path("runs/phase2_preprocessing_comparison"))
    args = parser.parse_args()
    run(args.data_root, args.audit, args.out)


if __name__ == "__main__":
    main()
