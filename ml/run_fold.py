"""End-to-end pipeline, resumable per (stage, config key). Usage: python -m ml.run_fold --data_root ... --folds 0"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.anomaly import class_scores, eq4_weights, features, keep_lowest, load_dino
from ml.background import extract_background, save_grid
from ml.cache import cached_stage, chunked, file_digest, identity
from ml.classifier import pool, train_eval
from ml.config import CLASSES, Config
from ml.data import fold_indices, load_cache, load_isic, make_splits, stage
from ml.diffusion import encode, finetune, load_finetuned, load_vae
from ml.generate import generate, plan, syn_counts
from ml.mask_cache import prepare_images, prepare_masks
from ml.metrics import fid_kid, summary

# Config fields each stage depends on (transitively), so a stage re-runs only when its inputs change.
K_IMG = ("data_root", "gen_res", "tiny")
K_MASK = (*K_IMG, "sam_box_margin", "sam_batch_size")
K_FEAT = (*K_IMG, "cls_res")
K_W = (*K_FEAT, "seed", "fold_seed", "n_folds", "val_frac", "anomaly_norm")
K_DIFF = (*K_MASK, *K_W, "noise_background", "class_tokens", "class_hidden", "lora_rank", "diff_lr", "diff_steps",
          "diff_batch")
K_GEN = (*K_DIFF, "sample_steps", "max_syn_per_class")
K_CLS = (*K_GEN, "cls_lr", "cls_epochs", "cls_batch")


def save_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def global_stages(cfg: Config, n: int, images_of: Callable[[], np.ndarray], g: Path, device: str) -> None:
    """Fold-independent caches: masks, VAE latents of x and d, frozen DINOv2 features (all frozen models)."""
    def latents() -> None:
        vae, imgs, m = load_vae(cfg), images_of(), load_cache(g / "masks.npy")
        lat = encode(vae, imgs[:1], device).shape[1:]
        chunked(g / "zx.npy", n, lat, np.float16, lambda s, e: encode(vae, imgs[s:e], device))
        chunked(g / "zd.npy", n, lat, np.float16,
                lambda s, e: encode(vae, extract_background(imgs[s:e], m[s:e]), device))

    def feats() -> None:
        dino, imgs = load_dino(cfg), images_of()
        dim = dino.config.hidden_size
        chunked(g / "feats.npy", n, (dim,), np.float32, lambda s, e: features(dino, imgs[s:e], cfg, device))

    mask_key = prepare_masks(cfg, images_of(), g, device)
    image_key = file_digest(g / ".images")
    cached_stage(g / ".latents", {"masks": mask_key, "images": image_key},
                 [g / "zx.npy", g / "zd.npy"], latents)
    cached_stage(g / ".feats", {"config": cfg.key(*K_FEAT), "images": image_key}, [g / "feats.npy"], feats)


def run_fold(cfg: Config, k: int, y: np.ndarray, splits, g: Path, device: str) -> None:
    tr, va, te = fold_indices(splits, k)
    images, masks, feats = (load_cache(g / f) for f in ("images.npy", "masks.npy", "feats.npy"))
    zx, zd = load_cache(g / "zx.npy"), load_cache(g / "zd.npy")
    fd = cfg.out / f"fold{k}"
    upstream = {name: file_digest(g / name) for name in (".images", ".masks", ".latents", ".feats")}
    wd, dd, gd, cd = (fd / f"{s}_{identity({'config': cfg.key(*ks), 'upstream': upstream})[:16]}" for s, ks in
                      (("weights", K_W), ("diff", K_DIFF), ("gen", K_GEN), ("cls", K_CLS)))

    def weights() -> None:  # Eq. 4 on train portion; head class c1 is not resampled (weight 1)
        s = class_scores(feats[tr], y[tr], feats[tr], y[tr])
        w = np.ones(len(tr))
        for c in range(1, len(CLASSES)):
            w[y[tr] == c] = eq4_weights(s[y[tr] == c], cfg.anomaly_norm)
        np.save(wd / "scores.npy", s)
        np.save(wd / "weights.npy", w)

    def diff() -> None:
        meta = finetune(cfg, zx, zd, masks, tr, y[tr], np.load(wd / "weights.npy"), dd / "ckpt.pt", device)
        save_json(dd / "meta.json", meta)

    def gen() -> None:
        models = (*load_finetuned(cfg, dd / "ckpt.pt", device), load_vae(cfg))
        src, ys = plan(tr, y[tr], syn_counts(y[tr], cfg.max_syn_per_class))
        meta = generate(cfg, models, images, masks, zd, src, ys, gd, device)
        syn = load_cache(gd / "syn.npy")
        ex = [np.flatnonzero(ys == c)[:6] for c in range(len(CLASSES) - 1, 0, -1)]
        save_grid([r for e in ex if len(e) for r in (images[src[e]], syn[e])], str(gd / "syn_grid.png"))
        dino = load_dino(cfg)
        sf = features(dino, syn, cfg, device)
        np.save(gd / "syn_scores.npy", class_scores(feats[tr], y[tr], sf, ys))
        save_json(gd / "meta.json", meta | {"per_class": np.bincount(ys, minlength=len(CLASSES))})

    def cls() -> None:
        syn, ys, scores = load_cache(gd / "syn.npy"), np.load(gd / "syn_y.npy"), np.load(gd / "syn_scores.npy")
        val_p, test_p = pool((images, va)), pool((images, te))
        res = {}
        for gamma in cfg.gammas:
            keep = keep_lowest(scores, ys, gamma)
            r = train_eval(cfg, pool((images, tr), (syn, keep)), np.concatenate([y[tr], ys[keep]]),
                           val_p, y[va], test_p, device)
            res[str(gamma)] = r | {"val": summary(y[va], r["val_pred"]), "test": summary(y[te], r["test_pred"]),
                                   "n_syn": np.bincount(ys[keep], minlength=len(CLASSES))}
            print(f"fold {k} gamma {gamma}: val BMA {res[str(gamma)]['val']['bma']:.3f}", flush=True)
        sel = max((g_ for g_ in cfg.gammas if g_ > 0), key=lambda g_: res[str(g_)]["val"]["bma"], default=0.0)
        fid = {}
        for c in range(1, len(CLASSES)) if not cfg.tiny else ():  # FID needs downloaded Inception weights
            real = images[np.sort(tr[y[tr] == c])]
            for gamma in sorted({1.0, sel}):
                keep = keep_lowest(scores, ys, gamma)
                fake = syn[np.sort(keep[ys[keep] == c])]
                if len(real) > 1 and len(fake) > 1:
                    fid[f"{CLASSES[c]}_gamma{gamma}"] = fid_kid(real, fake, device)
        save_json(cd / "results.json", {"selected_gamma": sel, "y_val": y[va], "y_test": y[te], "test_idx": te,
                                        "gammas": res, "fid_kid": fid})

    stage(wd / ".done", cfg.key(*K_W), weights)
    stage(dd / ".done", cfg.key(*K_DIFF), diff)
    stage(gd / ".done", cfg.key(*K_GEN), gen)
    stage(cd / ".done", cfg.key(*K_CLS), cls)


def main(cfg: Config) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    g = cfg.out / "global"
    df = load_isic(cfg.data_root, check_counts=not cfg.tiny)
    splits = make_splits(df, cfg, cfg.data_root)
    g.mkdir(parents=True, exist_ok=True)
    splits.to_csv(cfg.out / "splits.csv", index=False)
    prepare_images(cfg, list(df.image), g)
    global_stages(cfg, len(df), lambda: load_cache(g / "images.npy"), g, device)
    for k in cfg.folds:
        run_fold(cfg, k, df.label.to_numpy(), splits, g, device)


def parse(argv: list[str] | None = None) -> Config:
    p = argparse.ArgumentParser(description=__doc__)
    for f in fields(Config):
        d = f.default
        if isinstance(d, bool):
            p.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=d)
        elif isinstance(d, tuple):
            p.add_argument(f"--{f.name}", nargs="+", type=type(d[0]), default=d)
        else:
            p.add_argument(f"--{f.name}", type=int if d is None else type(d), default=d)
    a: dict[str, Any] = vars(p.parse_args(argv))
    kw: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in a.items()}
    return Config(**kw)


if __name__ == "__main__":
    main(parse())
