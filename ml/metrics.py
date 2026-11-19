"""ISIC2019 challenge metrics (macro one-vs-rest), paired bootstrap, FID/KID."""
from __future__ import annotations

import numpy as np
import torch

from ml.config import CLASSES

M = len(CLASSES)


def confusion(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.bincount(y * M + p, minlength=M * M).reshape(M, M)


def summary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """BMA = mean per-class recall = macro sensitivity. Specificity/F1: macro one-vs-rest (UNSPECIFIED IN PAPER)."""
    cm = confusion(y, p)
    tp = np.diag(cm).astype(float)
    fn, fp = cm.sum(1) - tp, cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    recall = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    out = {"bma": recall.mean(), "sensitivity": recall.mean(), "specificity": spec.mean(), "f1": f1.mean()}
    out |= {f"recall_{c}": r for c, r in zip(CLASSES, recall, strict=True)}
    return {k: float(v) for k, v in out.items()}


def paired_bootstrap(
    y: np.ndarray, p_base: np.ndarray, p_aug: np.ndarray, iters: int, seed: int = 0
) -> dict[str, dict[str, float | int | str]]:
    """Same resampled indices for both models; 95% percentile CI of the delta (aug - base) per class + BMA."""
    rng = np.random.default_rng(seed)
    hit_b, hit_a = (p_base == y).astype(float), (p_aug == y).astype(float)
    deltas = np.empty((iters, M + 1))
    for i in range(iters):
        idx = rng.integers(0, len(y), len(y))
        n = np.maximum(np.bincount(y[idx], minlength=M), 1)
        d = (np.bincount(y[idx], hit_a[idx], M) - np.bincount(y[idx], hit_b[idx], M)) / n
        deltas[i] = np.append(d, d.mean())
    counts = np.bincount(y, minlength=M)
    s_a, s_b = summary(y, p_aug), summary(y, p_base)
    out: dict[str, dict[str, float | int | str]] = {}
    for j, name in enumerate([*CLASSES, "BMA"]):
        lo, hi = np.percentile(deltas[:, j], [2.5, 97.5])
        verdict = "NOT_RESOLVED" if lo <= 0 <= hi else ("IMPROVED" if lo > 0 else "DEGRADED")
        key = f"recall_{name}" if j < M else "bma"
        cnt = int(counts[j]) if j < M else len(y)
        out[name] = {"delta": s_a[key] - s_b[key], "ci_lo": float(lo), "ci_hi": float(hi), "verdict": verdict,
                     "n": cnt, "warning": "n<30" if cnt < 30 else ""}
    return out


def fid_kid(real: np.ndarray, fake: np.ndarray, device: str) -> dict[str, float | int]:
    """FID/KID between two uint8 (N,H,W,3) sets via torchmetrics (Inception features)."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    subset = min(len(real), len(fake), 1000)
    fid = FrechetInceptionDistance(normalize=False).to(device)
    kid = KernelInceptionDistance(subset_size=subset, normalize=False).to(device)
    for arr, is_real in ((real, True), (fake, False)):
        for s in range(0, len(arr), 64):
            x = torch.from_numpy(np.ascontiguousarray(arr[s: s + 64])).permute(0, 3, 1, 2).to(device)
            fid.update(x, real=is_real)
            kid.update(x, real=is_real)
    kmean, kstd = kid.compute()
    return {"fid": float(fid.compute()), "kid_mean": float(kmean), "kid_std": float(kstd),
            "n_real": len(real), "n_fake": len(fake), "kid_subset": subset}
