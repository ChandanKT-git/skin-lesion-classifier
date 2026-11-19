"""Bounded Phase 2 visual audit. Never invokes later pipeline stages."""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from ml.audit_diagnostics import save_sheets, topology
from ml.audit_sampling import candidates, select_examples
from ml.background import extract_background
from ml.cache import file_identities
from ml.config import CLASSES, PAPER_NAMES, Config
from ml.data import load_cache, load_isic
from ml.mask_cache import prepare_images, prepare_masks
from ml.masks import mask_statistics
from ml.segmentation import otsu_box


def audit(cfg: Config, seed: int, candidate_count: int, candidate_resolution: int) -> None:
    if candidate_count < 7 or candidate_resolution < 16:
        raise ValueError("use at least seven candidates per class and a candidate resolution >=16")
    cfg.out.mkdir(parents=True, exist_ok=True)
    pool = candidates(load_isic(cfg.data_root), seed, candidate_count)
    candidate_dir = cfg.out / "candidates"
    prepare_images(replace(cfg, gen_res=candidate_resolution), pool.image.tolist(), candidate_dir)
    selected = select_examples(pool, load_cache(candidate_dir / "images.npy"), seed)
    selected["class"] = [PAPER_NAMES.get(CLASSES[int(i)], CLASSES[int(i)]) for i in selected.label]
    selected.to_csv(cfg.out / "selected_images.csv", index=False)
    pool.to_csv(cfg.out / "candidate_images.csv", index=False)
    prepare_images(cfg, selected.image.tolist(), cfg.out)
    images = load_cache(cfg.out / "images.npy")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = prepare_masks(cfg, images, cfg.out, device)
    masks = load_cache(cfg.out / "masks.npy")
    metrics = [topology(mask) for mask in masks]
    selected = selected.join(pd.DataFrame(metrics))
    boxes = [otsu_box(image, cfg.sam_box_margin).tolist() for image in images]
    selected[["prompt_x0", "prompt_y0", "prompt_x1", "prompt_y1"]] = pd.DataFrame(boxes)
    selected.to_csv(cfg.out / "mask_observations.csv", index=False)
    background = extract_background(images, masks)
    foreground = masks.astype(bool)
    if not (background[foreground] == 255).all() or not (background[~foreground] == images[~foreground]).all():
        raise RuntimeError("background formula/preservation check failed")
    sheets = save_sheets(selected, images, masks, cfg.out)
    report = {"seed": seed, "candidate_count_per_class": candidate_count,
              "candidate_resolution": candidate_resolution, "audit_resolution": cfg.gen_res,
              "sampling": "seeded classwise candidate pool; five unique appearance-proxy extremes plus two random",
              "limitation": "appearance proxies are not clinical lesion labels; no reference masks or accuracy metrics",
              "mask_cache_identity": key, "mask_statistics": mask_statistics(masks),
              "diagnostic_sha256": file_identities([Path(path) for path in sheets]),
              "background_preservation_verified": True}
    (cfg.out / "audit_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Config.data_root)
    parser.add_argument("--out", type=Path, default=Path("runs/phase2_audit"))
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--candidates_per_class", type=int, default=64)
    parser.add_argument("--candidate_resolution", type=int, default=96)
    parser.add_argument("--resolution", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(4)
    audit(Config(data_root=args.data_root, out=args.out, gen_res=args.resolution), args.seed,
          args.candidates_per_class, args.candidate_resolution)


if __name__ == "__main__":
    main()
