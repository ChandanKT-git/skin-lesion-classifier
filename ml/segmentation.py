"""MedSAM inference and the paper-unspecified box-prompt heuristic."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import SamConfig, SamModel

from ml.anomaly import amp, to_input
from ml.config import Config
from ml.masks import threshold_logits, validate_masks


def load_medsam(cfg: Config, device: str | torch.device | None = None,
                checkpoint_path: Path | None = None) -> SamModel:
    """Load pretrained MedSAM (or the random tiny test model) once and optionally place it on device."""
    if cfg.tiny:
        vision = dict(hidden_size=32, output_channels=32, num_hidden_layers=1, num_attention_heads=2, image_size=64,
                      global_attn_indexes=(0,), mlp_dim=64, num_pos_feats=16)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg.seed)
            model = SamModel(SamConfig(vision_config=vision, prompt_encoder_config=dict(hidden_size=32, image_size=64),
                                       mask_decoder_config=dict(hidden_size=32, mlp_dim=64, iou_head_hidden_dim=32)))
    else:
        if checkpoint_path is None:
            model = SamModel.from_pretrained(cfg.medsam_checkpoint, revision=cfg.medsam_revision)
        else:
            model = SamModel.from_pretrained(str(checkpoint_path), local_files_only=True,
                                             use_safetensors=(checkpoint_path / "model.safetensors").is_file())
    model.eval()
    return model.to(torch.device(device)) if device is not None else model  # type: ignore[arg-type]


def otsu_box(img: np.ndarray, margin: float) -> np.ndarray:
    """Return an Otsu-dark-region [x0,y0,x1,y1] prompt in source pixel coordinates.

    The paper cites MedSAM [35] but does not specify a prompt. This dark-pixel box is an explicit
    project assumption; sparse dark regions fall back to the central crop.
    """
    if img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8:
        raise ValueError(f"img must be uint8 RGB with shape (H,W,3), got {img.shape} {img.dtype}")
    if not np.isfinite(margin) or not 0 <= margin < 0.5:
        raise ValueError(f"margin must be finite and in [0, 0.5), got {margin}")
    h, w = img.shape[:2]
    if h < 1 or w < 1:
        raise ValueError(f"image dimensions must be non-empty, got {img.shape}")
    y0, y1 = int(margin * h), int((1 - margin) * h)
    x0, x1 = int(margin * w), int((1 - margin) * w)
    gray = img[y0:y1, x0:x1].mean(axis=-1).astype(np.uint8)
    histogram = np.bincount(gray.ravel(), minlength=256) / gray.size
    cumulative_weight = np.cumsum(histogram)
    cumulative_mean = np.cumsum(histogram * np.arange(256))
    between_class_variance = (cumulative_mean[-1] * cumulative_weight - cumulative_mean) ** 2
    between_class_variance /= np.maximum(cumulative_weight * (1 - cumulative_weight), 1e-12)
    ys, xs = np.nonzero(gray <= np.argmax(between_class_variance))
    if len(ys) < 0.01 * gray.size:
        return np.array([x0, y0, x1, y1], dtype=np.float32)
    return np.array([x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1], dtype=np.float32)


@torch.inference_mode()
def segment(model: SamModel, images: np.ndarray, cfg: Config, device: str | torch.device,
            batch_size: int | None = None) -> np.ndarray:
    """Infer binary uint8 lesion masks for an NHWC RGB uint8 image batch.

    Input may be rectangular. The same resize to MedSAM's square input size is applied to images and
    their prompts, then mask logits are resized back to the exact input height and width.
    """
    if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError(f"images must be uint8 RGB with shape (N,H,W,3), got {images.shape} {images.dtype}")
    n, height, width, _ = images.shape
    if height < 1 or width < 1:
        raise ValueError(f"image dimensions must be non-empty, got {images.shape}")
    batch_size = cfg.sam_batch_size if batch_size is None else batch_size
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if n == 0:
        return np.empty((0, height, width), dtype=np.uint8)
    model.eval()
    model_device = next(model.parameters()).device
    target_device = torch.device(device)
    if model_device != target_device:
        model.to(target_device)  # type: ignore[arg-type]
    vision_config = getattr(model.config, "vision_config", None)
    input_size = getattr(vision_config, "image_size", None)
    if not isinstance(input_size, int) or input_size < 1:
        raise ValueError("MedSAM configuration must define a positive vision_config.image_size")
    masks = np.empty((n, height, width), dtype=np.uint8)
    scale = np.array([input_size / width, input_size / height, input_size / width, input_size / height])

    for start in range(0, n, batch_size):
        batch = np.ascontiguousarray(images[start:start + batch_size])
        boxes = np.stack([otsu_box(image, cfg.sam_box_margin) for image in batch]) * scale
        # Cache slices are read-only memmaps; torch.tensor copies safely without retaining a NumPy alias.
        image_tensor = torch.tensor(batch, device=target_device)
        box_tensor = torch.from_numpy(boxes).to(device=target_device, dtype=torch.float32)[:, None]
        with amp(target_device, torch.float16):
            output = model(pixel_values=to_input(image_tensor, input_size), input_boxes=box_tensor,
                           multimask_output=False)
        batch_masks = threshold_logits(output.pred_masks[:, 0].float(), (height, width))
        validate_masks(batch_masks, (len(batch), height, width))
        masks[start:start + len(batch)] = batch_masks
    return masks
