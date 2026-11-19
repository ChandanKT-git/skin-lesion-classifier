"""Balanced synthetic generation (|c_j^syn| = max(0, |c1| - |c_j|)) written once to a uint8 memmap (gamma=1).

INTERPRETATION (Fig. 4): each synthetic image uses a same-class real training background, cycled with
different seeds when |c_j^syn| > |c_j|. The decoded image is composited back onto the background outside b.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from ml.background import extract_background
from ml.config import CLASSES, Config
from ml.diffusion import ClassEmbed, decode, rescale_mask, rows_to, sample


def syn_counts(train_labels: np.ndarray, cap: int | None) -> np.ndarray:
    n = np.bincount(train_labels, minlength=len(CLASSES))
    c = np.maximum(0, n.max() - n)
    return np.minimum(c, cap) if cap is not None else c


def plan(train_idx: np.ndarray, train_labels: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(source image row, label) per synthetic sample; same-class backgrounds cycled."""
    src = [np.resize(train_idx[train_labels == c], k) for c, k in enumerate(counts) if k]
    ys = [np.full(k, c) for c, k in enumerate(counts) if k]
    return (np.concatenate(src), np.concatenate(ys)) if src else (np.zeros(0, int), np.zeros(0, int))


def generate(cfg: Config, models: tuple, images: np.ndarray, masks: np.ndarray, zd: np.ndarray,
             src: np.ndarray, ys: np.ndarray, out: Path, device: str) -> dict:
    """Resumable at batch granularity: out/syn.npy + out/progress.json."""
    unet, cemb, sched, vae = models
    assert isinstance(cemb, ClassEmbed)
    vae.to(device).eval()
    path, prog = out / "syn.npy", out / "progress.json"
    shape = (len(src), *images.shape[1:])
    syn = np.lib.format.open_memmap(path, mode="r+" if path.exists() else "w+", dtype=np.uint8, shape=shape)
    done = json.loads(prog.read_text())["done"] if prog.exists() else 0
    t0, start = time.time(), done
    while done < len(src):
        b = np.arange(done, min(done + cfg.gen_batch, len(src)))
        rows = src[b]
        zdb = rows_to(zd, rows, device).float()
        gen = torch.Generator(device).manual_seed(cfg.seed * 10**7 + int(done))
        z = sample(unet, cemb, sched, zdb, rescale_mask(rows_to(masks, rows, device), tuple(zdb.shape[-2:])),
                   torch.from_numpy(ys[b]).to(device), cfg, gen)
        m = masks[rows].astype(bool)[..., None]
        syn[b[0]: b[-1] + 1] = np.where(m, decode(vae, z), extract_background(images[rows], masks[rows]))
        done = int(b[-1]) + 1
        syn.flush()
        prog.write_text(json.dumps({"done": done}))
    np.save(out / "syn_y.npy", ys)
    np.save(out / "syn_src.npy", src)
    dt = time.time() - t0
    return {"n": len(src), "generated_this_run": done - start, "seconds": dt,
            "images_per_sec": (done - start) / dt if done > start else None}
