"""Inpainting latent diffusion (paper Fig. 3, Eq. 3) with FC class embedding and Eq. 4 oversampling.

z = concat[z_xt, z_dt, b*] (4+4+1 ch). UNet/VAE from SD-1.5-inpainting (external pretraining); its conv_in
expects [z, mask, masked_latents], so input channels are permuted once at load to the paper order.
theta_c (ClassEmbed) replaces the text encoder. DEVIATION (approved): LoRA on UNet attention, theta_c full.
Decision D: z_dt gets noise at the same t but INDEPENDENT of eps (shared eps would let z_xt - z_dt reveal the
clean target); at sampling z_dt is re-noised each step. noise_background=False keeps z_d clean (standard SD).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from torch import nn

from ml.anomaly import amp
from ml.config import CLASSES, SD_INPAINT_ID, Config

PAPER_ORDER = [0, 1, 2, 3, 5, 6, 7, 8, 4]  # SD conv_in [z, mask, masked] -> [z_xt, z_dt, b*]


class ClassEmbed(nn.Module):
    """theta_c: one-hot label -> MLP -> (tokens, cross_attention_dim) for UNet cross-attention."""

    def __init__(self, dim: int, hidden: int, tokens: int) -> None:
        super().__init__()
        self.tokens, self.dim = tokens, dim
        self.net = nn.Sequential(nn.Linear(len(CLASSES), hidden), nn.SiLU(), nn.Linear(hidden, tokens * dim))

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        return self.net(F.one_hot(y, len(CLASSES)).float()).view(-1, self.tokens, self.dim)


def load_vae(cfg: Config) -> AutoencoderKL:
    if cfg.tiny:
        return AutoencoderKL(block_out_channels=(16, 16), down_block_types=("DownEncoderBlock2D",) * 2,
                             up_block_types=("UpDecoderBlock2D",) * 2, latent_channels=4, norm_num_groups=8)
    return AutoencoderKL.from_pretrained(SD_INPAINT_ID, subfolder="vae", variant="fp16", torch_dtype=torch.float32)


def load_unet(cfg: Config) -> UNet2DConditionModel:
    if cfg.tiny:
        unet = UNet2DConditionModel(
            sample_size=8, in_channels=9, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32, attention_head_dim=8, norm_num_groups=8)
    else:
        unet = UNet2DConditionModel.from_pretrained(SD_INPAINT_ID, subfolder="unet", variant="fp16",
                                                    torch_dtype=torch.bfloat16)
        with torch.no_grad():
            unet.conv_in.weight.copy_(unet.conv_in.weight[:, PAPER_ORDER])
    assert unet.config.in_channels == 9
    return unet


def build_trainable(cfg: Config, device: str) -> tuple[UNet2DConditionModel, ClassEmbed]:
    """Frozen bf16 UNet + fp32 LoRA adapters, fp32 theta_c."""
    unet = load_unet(cfg).requires_grad_(False).to(device, torch.bfloat16 if device != "cpu" else torch.float32)
    unet.add_adapter(LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_rank, init_lora_weights="gaussian",
                                target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    for p in unet.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    unet.enable_gradient_checkpointing()
    cemb = ClassEmbed(unet.config.cross_attention_dim, cfg.class_hidden, cfg.class_tokens).to(device)
    return unet, cemb


@torch.inference_mode()
def encode(vae: AutoencoderKL, images: np.ndarray, device: str, batch: int = 4) -> np.ndarray:
    """uint8 (N,H,W,3) -> scaled fp16 latents (N,4,h,w) (posterior mean)."""
    vae.eval().to(device)
    out = []
    for s in range(0, len(images), batch):
        x = torch.from_numpy(np.ascontiguousarray(images[s: s + batch])).to(device).permute(0, 3, 1, 2)
        with amp(device):
            z = vae.encode(x.float() / 127.5 - 1).latent_dist.mean * vae.config.scaling_factor
        out.append(z.half().cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def decode(vae: AutoencoderKL, z: torch.Tensor, batch: int = 2) -> np.ndarray:
    """Chunked bf16 decode keeps 256px decoder activations inside 4 GB VRAM."""
    out = []
    for s in range(0, len(z), batch):
        with amp(z.device):
            x = vae.decode(z[s: s + batch] / vae.config.scaling_factor).sample
        out.append(((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def rows_to(a: np.ndarray, rows: np.ndarray, device: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a[rows])).to(device)


def rescale_mask(masks: torch.Tensor, size: tuple[int, ...]) -> torch.Tensor:
    """b -> b*: (B,H,W) {0,1} -> (B,1,h,w); max-pool so b* covers every lesion pixel (UNSPECIFIED IN PAPER)."""
    return F.adaptive_max_pool2d(masks[:, None].float(), size)


def model_input(z_xt: torch.Tensor, z_dt: torch.Tensor, b_star: torch.Tensor) -> torch.Tensor:
    return torch.cat([z_xt, z_dt, b_star.to(z_xt.dtype)], 1)


def diffusion_loss(unet: UNet2DConditionModel, cemb: ClassEmbed, sched: DDPMScheduler, zx: torch.Tensor,
                   zd: torch.Tensor, b_star: torch.Tensor, y: torch.Tensor, noise_bg: bool) -> torch.Tensor:
    """Eq. 3: E_t || eps_t - eps_theta([z_xt, z_dt, b*], t, y_emb) ||^2."""
    t = torch.randint(0, sched.config.num_train_timesteps, (len(zx),), device=zx.device)
    eps = torch.randn_like(zx)
    z_xt = sched.add_noise(zx, eps, t)
    z_dt = sched.add_noise(zd, torch.randn_like(zd), t) if noise_bg else zd
    pred = unet(model_input(z_xt, z_dt, b_star), t, encoder_hidden_states=cemb(y)).sample
    return F.mse_loss(pred.float(), eps.float())


def eq4_epoch(labels: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One fine-tuning epoch: every head-class (c1) sample once; classes j>=2 drawn with replacement
    with probability proportional to w (Eq. 4) until each has |c1| samples. Returns shuffled positions."""
    n1 = int((labels == 0).sum())
    parts = [np.flatnonzero(labels == 0)]
    for c in range(1, len(CLASSES)):
        idx = np.flatnonzero(labels == c)
        if len(idx):
            parts.append(rng.choice(idx, n1, replace=True, p=weights[idx] / weights[idx].sum()))
    return rng.permutation(np.concatenate(parts))


def finetune(cfg: Config, zx: np.ndarray, zd: np.ndarray, masks: np.ndarray, rows: np.ndarray, labels: np.ndarray,
             weights: np.ndarray, ckpt: Path, device: str) -> dict:
    """Train theta_d (LoRA) + theta_c for cfg.diff_steps on memmap rows (labels/weights aligned with rows).
    Resumes from ckpt; returns loss summary, peak VRAM and trainable parameter count."""
    torch.manual_seed(cfg.seed)
    unet, cemb = build_trainable(cfg, device)
    params = [p for p in unet.parameters() if p.requires_grad] + list(cemb.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.diff_lr)
    sched = DDPMScheduler.from_config(_sched_config(cfg))
    step, losses = 0, []
    if ckpt.exists():
        s = torch.load(ckpt, map_location=device)
        unet.load_state_dict(s["lora"], strict=False)
        cemb.load_state_dict(s["cemb"])
        opt.load_state_dict(s["opt"])
        step, losses = s["step"], s["losses"]
    lat = zx.shape[-2:]
    per_epoch = len(eq4_epoch(labels, weights, np.random.default_rng(0))) // cfg.diff_batch
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    unet.train()
    while step < cfg.diff_steps:
        epoch, pos = divmod(step, per_epoch)
        order = eq4_epoch(labels, weights, np.random.default_rng(cfg.seed + epoch))
        p = order[pos * cfg.diff_batch: (pos + 1) * cfg.diff_batch]
        r = rows[p]
        zxb, zdb = rows_to(zx, r, device).float(), rows_to(zd, r, device).float()
        with amp(device):
            loss = diffusion_loss(unet, cemb, sched, zxb, zdb, rescale_mask(rows_to(masks, r, device), lat),
                                  torch.from_numpy(labels[p]).to(device), cfg.noise_background)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        losses.append(float(loss))
        if step % 500 == 0 or step == cfg.diff_steps:
            _save(ckpt, unet, cemb, opt, step, losses)
    peak = torch.cuda.max_memory_allocated() / 2**30 if device != "cpu" else 0.0
    return {"steps": step, "final_loss_mean100": float(np.mean(losses[-100:])) if losses else None,
            "peak_vram_gb": peak, "trainable_params": sum(p.numel() for p in params)}


def _sched_config(cfg: Config) -> dict:
    if cfg.tiny:
        return dict(num_train_timesteps=1000, beta_schedule="scaled_linear", beta_start=0.00085, beta_end=0.012)
    return dict(DDPMScheduler.load_config(SD_INPAINT_ID, subfolder="scheduler"))


def _save(ckpt: Path, unet: UNet2DConditionModel, cemb: ClassEmbed, opt: torch.optim.Optimizer, step: int,
          losses: list[float]) -> None:
    lora = {k: v for k, v in unet.state_dict().items() if "lora" in k}
    tmp = ckpt.with_suffix(".tmp")
    torch.save({"lora": lora, "cemb": cemb.state_dict(), "opt": opt.state_dict(), "step": step, "losses": losses}, tmp)
    tmp.replace(ckpt)


def load_finetuned(cfg: Config, ckpt: Path, device: str) -> tuple[UNet2DConditionModel, ClassEmbed, DDIMScheduler]:
    unet, cemb = build_trainable(cfg, device)
    s = torch.load(ckpt, map_location=device)
    unet.load_state_dict(s["lora"], strict=False)
    cemb.load_state_dict(s["cemb"])
    unet.eval()
    cemb.eval()
    return unet, cemb, DDIMScheduler.from_config(_sched_config(cfg))


@torch.inference_mode()
def sample(unet: UNet2DConditionModel, cemb: ClassEmbed, sched: DDIMScheduler, zd: torch.Tensor,
           b_star: torch.Tensor, y: torch.Tensor, cfg: Config, gen: torch.Generator) -> torch.Tensor:
    """DDIM reverse process (UNSPECIFIED IN PAPER: sampler/steps, no CFG) from z_T ~ N(0, I)."""
    sched.set_timesteps(cfg.sample_steps, device=zd.device)
    z = torch.randn(zd.shape, generator=gen, device=zd.device)
    cond = cemb(y)
    for t in sched.timesteps:
        z_dt = sched.add_noise(zd, torch.randn(zd.shape, generator=gen, device=zd.device),
                               t.expand(len(zd))) if cfg.noise_background else zd
        with amp(zd.device):
            eps = unet(model_input(z, z_dt, b_star), t, encoder_hidden_states=cond).sample
        z = sched.step(eps.float(), t, z).prev_sample
    return z
