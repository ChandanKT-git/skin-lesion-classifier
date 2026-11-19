"""Shared frozen DINOv2 feature extractor + per-class anomaly scorer, Eq. 4 weights, gamma filtering.

Anomaly detector = MedIAnomaly (Cai et al. 2025) two-stage SSL pipeline, density stage as in their
ssl/two_stage/density.py (GaussianDensityTorch): L2-normalised embeddings -> Ledoit-Wolf Gaussian ->
Mahalanobis distance. STAND-IN: embeddings come from frozen self-supervised DINOv2 instead of their
CutPaste-trained ResNet18 (no per-class SSL training).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from transformers import Dinov2Config, Dinov2Model

from ml.config import DINO_ID, Config

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_dino(cfg: Config) -> Dinov2Model:
    if cfg.tiny:
        return Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, image_size=28))
    return Dinov2Model.from_pretrained(DINO_ID)


def amp(device: str | torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.autocast:
    """Mixed-precision autocast on GPU, no-op on CPU."""
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=dtype, enabled=kind != "cpu")


def to_input(x: torch.Tensor, res: int) -> torch.Tensor:
    """uint8 (B,H,W,3) on device -> ImageNet-normalised float (B,3,res,res)."""
    x = x.permute(0, 3, 1, 2).float() / 255
    if x.shape[-2:] != (res, res):
        x = F.interpolate(x, size=(res, res), mode="bilinear", antialias=True, align_corners=False)
    return (x - _MEAN.to(x.device)) / _STD.to(x.device)


@torch.inference_mode()
def features(model: Dinov2Model, images: np.ndarray, cfg: Config, device: str) -> np.ndarray:
    """L2-normalised CLS embeddings (N, D) float32."""
    model.eval().to(device)
    out = []
    for s in range(0, len(images), cfg.feat_batch):
        x = torch.from_numpy(np.ascontiguousarray(images[s: s + cfg.feat_batch])).to(device)
        with amp(device):
            f = model(pixel_values=to_input(x, cfg.cls_res)).pooler_output
        out.append(F.normalize(f.float(), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.config.hidden_size), np.float32)


def class_scores(fit_feats: np.ndarray, fit_y: np.ndarray, feats: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mahalanobis distance of each sample to the Gaussian fitted on real samples of its own class."""
    scores = np.full(len(y), np.nan)
    for c in np.unique(y):
        ref = fit_feats[fit_y == c].astype(np.float64)
        prec = LedoitWolf().fit(ref).precision_
        d = feats[y == c] - ref.mean(0)
        scores[y == c] = np.sqrt(np.einsum("im,mn,in->i", d, prec, d))
    return scores


def eq4_weights(scores: np.ndarray, norm: str) -> np.ndarray:
    """Eq. 4: w_i = 1 / exp(|median(A) - A_i|), scores of one class."""
    a = scores / scores.std() if norm == "std" and scores.std() > 0 else scores
    return np.exp(-np.abs(np.median(a) - a))


def keep_lowest(scores: np.ndarray, labels: np.ndarray, gamma: float) -> np.ndarray:
    """Per class keep floor(gamma * n_c) samples with the lowest anomaly scores; returns sorted indices."""
    keep = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        keep.append(idx[np.argsort(scores[idx], kind="stable")[: int(np.floor(gamma * len(idx) + 1e-9))]])
    return np.sort(np.concatenate(keep)) if keep else np.zeros(0, int)
