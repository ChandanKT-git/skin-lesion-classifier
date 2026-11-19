"""Single classifier train/eval loop. DEVIATION (user request): DINOv2 + linear head instead of Gessert's
EfficientNet. No data augmentation, no ensembling, plain cross-entropy (loss UNSPECIFIED IN PAPER)."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from ml.anomaly import amp, load_dino, to_input
from ml.config import CLASSES, Config
from ml.metrics import summary

# A sample pool: source arrays (uint8 (N,H,W,3) memmaps, all same H,W) + (n, 2) [source, row] refs.
Pool = tuple[list[np.ndarray], np.ndarray]


def pool(*parts: tuple[np.ndarray, np.ndarray]) -> Pool:
    """pool((arr0, rows0), (arr1, rows1), ...)."""
    refs = [np.stack([np.full(len(r), i), r], 1) for i, (_, r) in enumerate(parts)]
    return [a for a, _ in parts], np.concatenate(refs).astype(np.int64)


def _gather(p: Pool, idx: np.ndarray) -> torch.Tensor:
    arrays, ref = p
    first = arrays[0]
    out = np.empty((len(idx), *first.shape[1:]), np.uint8)
    for s in np.unique(ref[idx, 0]):
        sel = ref[idx, 0] == s
        rows = ref[idx[sel], 1]
        order = np.argsort(rows)  # sorted reads are faster on memmaps
        out[np.flatnonzero(sel)[order]] = arrays[s][rows[order]]
    return torch.from_numpy(out)


class Classifier(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.backbone = load_dino(cfg)
        self.head = nn.Linear(self.backbone.config.hidden_size, len(CLASSES))
        self.res = cfg.cls_res

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(pixel_values=to_input(x_uint8, self.res)).pooler_output)


@torch.inference_mode()
def predict(model: Classifier, p: Pool, cfg: Config, device: str) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(p[1]), cfg.feat_batch):
        x = _gather(p, np.arange(s, min(s + cfg.feat_batch, len(p[1])))).to(device)
        with amp(device):
            out.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(out)


def train_eval(
    cfg: Config, train: Pool, y_train: np.ndarray, val: Pool, y_val: np.ndarray, test: Pool, device: str
) -> dict:
    """Train; keep the epoch with best validation BMA; return val/test predictions and timings."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = Classifier(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.cls_lr)
    steps = cfg.cls_epochs * -(-len(y_train) // cfg.cls_batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    yt = torch.from_numpy(y_train)
    best, best_bma, epoch_s, val_hist = None, -1.0, [], []
    for _ in range(cfg.cls_epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(y_train))
        for s in range(0, len(perm), cfg.cls_batch):
            b = perm[s: s + cfg.cls_batch]
            x, y = _gather(train, b).to(device), yt[b].to(device)
            with amp(device):
                loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        epoch_s.append(time.time() - t0)
        bma = summary(y_val, predict(model, val, cfg, device))["bma"]
        val_hist.append(bma)
        if bma > best_bma:
            best_bma, best = bma, copy.deepcopy(model.state_dict())
    assert best is not None
    model.load_state_dict(best)
    return {"val_pred": predict(model, val, cfg, device), "test_pred": predict(model, test, cfg, device),
            "val_bma_history": val_hist, "epoch_seconds": epoch_s}
