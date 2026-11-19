import numpy as np
import torch
from diffusers import DDPMScheduler

from ml.config import CLASSES, Config
from ml.diffusion import (
    _sched_config,
    build_trainable,
    diffusion_loss,
    eq4_epoch,
    model_input,
    rescale_mask,
)

CFG = Config(tiny=True)


def test_mask_rescale_shape_and_coverage() -> None:
    m = torch.zeros(2, 64, 64)
    m[0, 10, 10] = 1  # a single lesion pixel must survive downscaling
    b = rescale_mask(m, (8, 8))
    assert b.shape == (2, 1, 8, 8) and b[0].sum() == 1 and b[1].sum() == 0


def test_nine_channel_concat() -> None:
    z = model_input(torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8), torch.ones(2, 1, 8, 8))
    assert z.shape == (2, 9, 8, 8) and torch.all(z[:, 8] == 1)


def test_loss_finite_and_grads_reach_unet_and_class_embedding() -> None:
    torch.manual_seed(0)
    unet, cemb = build_trainable(CFG, "cpu")
    sched = DDPMScheduler.from_config(_sched_config(CFG))
    zx, zd = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    loss = diffusion_loss(unet, cemb, sched, zx, zd, torch.ones(2, 1, 8, 8), torch.tensor([0, 7]), True)
    assert torch.isfinite(loss)
    loss.backward()
    lora = [p for n, p in unet.named_parameters() if "lora" in n]
    assert lora and any(p.grad is not None and p.grad.abs().sum() > 0 for p in lora)
    assert not any(p.requires_grad for n, p in unet.named_parameters() if "lora" not in n)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in cemb.parameters())


def test_eq4_epoch_balances_classes() -> None:
    labels = np.repeat(np.arange(len(CLASSES)), [30, 9, 5, 4, 3, 3, 2, 2])
    w = np.ones(len(labels))
    w[labels == 1] = [100, 0, 0, 0, 0, 0, 0, 0, 0]  # all mass on one sample
    order = eq4_epoch(labels, w, np.random.default_rng(0))
    counts = np.bincount(labels[order], minlength=len(CLASSES))
    assert np.all(counts == 30)
    assert sorted(order[labels[order] == 0]) == list(range(30))  # head class: each sample exactly once
    assert set(order[labels[order] == 1]) == {30}
