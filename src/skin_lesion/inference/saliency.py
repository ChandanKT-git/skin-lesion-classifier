"""Multi-backbone Grad-CAM & late-fusion spatial saliency attribution for DINOv2, ConvNeXt, and Ensemble tracks."""
from __future__ import annotations

import base64
import contextlib
from dataclasses import dataclass
import io
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn


@dataclass(frozen=True)
class ClassSaliencyMap:
    """Spatial attribution map and telemetry for a single target class."""

    target_class: str
    target_index: int
    target_probability: float
    role_label: str  # "primary", "competing_high_risk", or "competing_differential"
    fused_heatmap: np.ndarray  # [H, W] float32 in [0, 1]
    vit_heatmap: Optional[np.ndarray]  # [H, W] float32 in [0, 1]
    cnn_heatmap: Optional[np.ndarray]  # [H, W] float32 in [0, 1]
    vit_native_grid: Optional[np.ndarray]  # [16, 16] float32 in [0, 1]
    cnn_native_grid: Optional[np.ndarray]  # [7, 7] float32 in [0, 1]
    focus_area_ratio: float
    peak_xy: Tuple[float, float]
    spatial_cosine_similarity: Optional[float]
    hotspot_iou: Optional[float]


@dataclass(frozen=True)
class SaliencyReport:
    """Complete spatial saliency attribution report for an analyzed dermoscopic image."""

    method: str
    is_ensemble: bool
    vit_grid_size: Optional[Tuple[int, int]]
    cnn_grid_size: Optional[Tuple[int, int]]
    crop_image: Image.Image
    primary: ClassSaliencyMap
    secondary: Optional[ClassSaliencyMap]


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    """Min-max normalizes a non-negative 2D activation map into [0.0, 1.0]."""
    clean = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.maximum(clean, 0.0)
    lo = float(clean.min())
    hi = float(clean.max())
    if hi - lo <= 1e-8:
        return np.zeros_like(clean, dtype=np.float32)
    return ((clean - lo) / (hi - lo)).astype(np.float32)


def _upsample_map(grid: np.ndarray, size: int = 224) -> np.ndarray:
    """Upsamples a 2D native grid (e.g. 16x16 or 7x7) to [size, size] using bicubic interpolation."""
    normed = _normalize_map(grid)
    resized = cv2.resize(normed, (size, size), interpolation=cv2.INTER_CUBIC)
    return _normalize_map(resized)


def _unnormalize_tensor_to_pil(
    tensor: torch.Tensor,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> Image.Image:
    """Reconstructs the exact 224x224 RGB PIL image seen by the model after preprocessing."""
    t = tensor.detach().cpu()
    if t.dim() == 4:
        t = t.squeeze(0)
    arr = t.numpy().transpose(1, 2, 0)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip((arr * std_arr + mean_arr) * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def _preprocessor_signature(service: Any) -> Optional[Tuple[Any, ...]]:
    """Returns the preprocessing fields that determine whether two branches share a frame."""
    prep = getattr(service, "preprocessor", None)
    if prep is None:
        return None
    return (
        getattr(prep, "input_size", None),
        getattr(prep, "resize_shortest_edge", None),
        tuple(getattr(prep, "mean", ()) or ()),
        tuple(getattr(prep, "std", ()) or ()),
        bool(getattr(prep, "hair_removal", False)),
        bool(getattr(prep, "vignette_crop", False)),
    )


@contextlib.contextmanager
def _model_locks(services: Sequence[Any]):
    locks = sorted({service.model_lock for service in services if hasattr(service, "model_lock")}, key=id)
    for lock in locks:
        lock.acquire()
    try:
        yield
    finally:
        for lock in reversed(locks):
            lock.release()


def _compute_spatial_metrics(
    fused: np.ndarray,
    vit_map: Optional[np.ndarray],
    cnn_map: Optional[np.ndarray],
    hotspot_threshold: float = 0.50,
) -> Tuple[float, Tuple[float, float], Optional[float], Optional[float]]:
    """Computes hotspot area ratio, peak normalized coordinates, and ViT-CNN spatial overlap metrics."""
    h, w = fused.shape
    focus_ratio = float(np.mean(fused >= hotspot_threshold))
    flat_idx = int(np.argmax(fused))
    py, px = divmod(flat_idx, w)
    peak_xy = (round(float(px) / max(1, w - 1), 3), round(float(py) / max(1, h - 1), 3))

    spatial_cos: Optional[float] = None
    hotspot_iou: Optional[float] = None
    if vit_map is not None and cnn_map is not None:
        v_flat = vit_map.reshape(-1).astype(np.float64)
        c_flat = cnn_map.reshape(-1).astype(np.float64)
        denom = float(np.linalg.norm(v_flat) * np.linalg.norm(c_flat))
        if denom > 1e-8:
            spatial_cos = round(float(np.dot(v_flat, c_flat) / denom), 4)
        else:
            spatial_cos = 0.0
        v_mask = vit_map >= hotspot_threshold
        c_mask = cnn_map >= hotspot_threshold
        union = int(np.logical_or(v_mask, c_mask).sum())
        inter = int(np.logical_and(v_mask, c_mask).sum())
        hotspot_iou = round(float(inter / union), 4) if union > 0 else 0.0

    return round(focus_ratio, 4), peak_xy, spatial_cos, hotspot_iou


def compute_dinov2_gradcam_grids(
    model: nn.Module,
    tensor: torch.Tensor,
    target_indices: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Computes class-discriminative 16x16 patch Grad-CAM + Token-CAM grids for a DINOv2Classifier."""
    backbone = getattr(model, "backbone", None)
    head = getattr(model, "head", None)
    if backbone is None or head is None or not hasattr(backbone, "blocks") or len(backbone.blocks) == 0:
        raise ValueError("Model does not expose DINOv2 blocks and linear head.")

    with torch.no_grad():
        if hasattr(backbone, "prepare_tokens_with_masks"):
            tokens = backbone.prepare_tokens_with_masks(tensor, None)
        else:
            raise ValueError("DINOv2 backbone does not support prepare_tokens_with_masks.")
        for blk in backbone.blocks[:-1]:
            tokens = blk(tokens)

    total_tokens = int(tokens.size(1))
    num_patches = total_tokens - 1 - int(getattr(backbone, "num_register_tokens", 0))
    grid_side = int(round(math.sqrt(max(1, num_patches))))
    if grid_side * grid_side != num_patches:
        num_patches = grid_side * grid_side

    with torch.enable_grad():
        x_in = tokens.detach().requires_grad_(True)
        x_out = backbone.blocks[-1](x_in)
        x_norm = backbone.norm(x_out) if hasattr(backbone, "norm") else x_out
        cls_token = x_norm[:, 0]
        patch_tokens = x_norm[:, -num_patches:]  # [1, 256, 384]
        logits = head(cls_token)  # [1, num_classes]

        patch_in = x_in[0, -num_patches:, :].detach()  # [256, 384]
        patch_norm_det = patch_tokens[0].detach()  # [256, 384]
        head_weights = head.weight.detach()  # [num_classes, 384]

        results: Dict[int, np.ndarray] = {}
        unique_targets = list(dict.fromkeys(int(i) for i in target_indices))
        for pos, target_idx in enumerate(unique_targets):
            retain = pos < len(unique_targets) - 1
            grad_in = torch.autograd.grad(
                logits[0, target_idx],
                x_in,
                retain_graph=retain,
                allow_unused=True,
            )[0]
            if grad_in is not None:
                grad_patches = grad_in[0, -num_patches:, :].detach()  # [256, 384]
                weights = grad_patches.mean(dim=0, keepdim=True)  # [1, 384]
                grad_cam_1d = torch.relu((patch_in * weights).sum(dim=-1)).cpu().numpy()
            else:
                grad_cam_1d = np.zeros((num_patches,), dtype=np.float32)

            w_c = head_weights[target_idx]  # [384]
            token_cam_1d = torch.relu(torch.mv(patch_norm_det, w_c)).cpu().numpy()

            g_norm = _normalize_map(grad_cam_1d.reshape(grid_side, grid_side))
            t_norm = _normalize_map(token_cam_1d.reshape(grid_side, grid_side))
            if float(g_norm.max()) > 0.0 and float(t_norm.max()) > 0.0:
                blended = _normalize_map(0.55 * g_norm + 0.45 * t_norm)
            elif float(g_norm.max()) > 0.0:
                blended = g_norm
            else:
                blended = t_norm
            results[target_idx] = blended

    return results


def compute_convnext_gradcam_grids(
    model: nn.Module,
    tensor: torch.Tensor,
    target_indices: Sequence[int],
) -> Dict[int, np.ndarray]:
    """Computes class-discriminative 7x7 Stage-3 Grad-CAM grids for a ConvNeXtClassifier."""
    backbone = getattr(model, "backbone", None)
    head = getattr(model, "head", None)
    if backbone is None or head is None or not hasattr(backbone, "features"):
        raise ValueError("Model does not expose ConvNeXt features and linear head.")

    with torch.no_grad():
        feats = backbone.features(tensor)  # [1, 768, 7, 7]

    with torch.enable_grad():
        feats_var = feats.detach().requires_grad_(True)
        pooled = backbone.avgpool(feats_var)
        normed = backbone.classifier[0](pooled)
        flat = torch.flatten(normed, 1)
        logits = head(flat)  # [1, num_classes]

        feats_det = feats_var[0].detach()  # [768, 7, 7]
        results: Dict[int, np.ndarray] = {}
        unique_targets = list(dict.fromkeys(int(i) for i in target_indices))
        for pos, target_idx in enumerate(unique_targets):
            retain = pos < len(unique_targets) - 1
            grad_f = torch.autograd.grad(
                logits[0, target_idx],
                feats_var,
                retain_graph=retain,
                allow_unused=True,
            )[0]
            if grad_f is not None:
                weights = grad_f[0].detach().mean(dim=(1, 2), keepdim=True)  # [768, 1, 1]
                cam = torch.relu((feats_det * weights).sum(dim=0)).cpu().numpy()
            else:
                cam = np.zeros(feats_det.shape[1:], dtype=np.float32)
            results[target_idx] = _normalize_map(cam)

    return results


def select_target_classes(
    predicted_class: str,
    class_probabilities: Dict[str, float],
    risk_flags: Sequence[str],
    class_order: Sequence[str],
) -> Tuple[Tuple[str, int, str], Optional[Tuple[str, int, str]]]:
    """Selects the primary predicted class and an optional secondary contrastive class.

    If a high-risk class (mel, bcc, akiec) different from ``predicted_class`` was flagged,
    it is prioritized as the secondary target (`competing_high_risk`). Otherwise, the #2
    ranked class in ``class_probabilities`` is selected (`competing_differential`).
    """
    order_list = list(class_order)
    pred_idx = order_list.index(predicted_class) if predicted_class in order_list else 0
    primary = (predicted_class, pred_idx, "primary")

    flagged_other = [f for f in risk_flags if f != predicted_class and f in order_list]
    if flagged_other:
        best_flag = max(flagged_other, key=lambda c: float(class_probabilities.get(c, 0.0)))
        return primary, (best_flag, order_list.index(best_flag), "competing_high_risk")

    ranked = sorted(
        ((cls, float(prob)) for cls, prob in class_probabilities.items() if cls in order_list and cls != predicted_class),
        key=lambda kv: kv[1],
        reverse=True,
    )
    if ranked:
        sec_cls = ranked[0][0]
        return primary, (sec_cls, order_list.index(sec_cls), "competing_differential")
    return primary, None


def generate_saliency_report(
    service: Any,
    sanitized_image: Image.Image,
    predicted_class: str,
    class_probabilities: Dict[str, float],
    risk_flags: Sequence[str],
) -> Optional[SaliencyReport]:
    """Generates a single-model or ensemble late-fusion Grad-CAM saliency report."""
    if service is None or sanitized_image is None:
        return None

    bundle = getattr(service, "model_bundle", None)
    class_order = list(getattr(bundle, "class_order", ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")))
    primary_spec, secondary_spec = select_target_classes(
        predicted_class=predicted_class,
        class_probabilities=class_probabilities,
        risk_flags=risk_flags,
        class_order=class_order,
    )
    target_specs = [primary_spec] + ([secondary_spec] if secondary_spec is not None else [])
    target_indices = [spec[1] for spec in target_specs]

    is_ensemble = hasattr(service, "vit_service") and hasattr(service, "cnn_service")
    try:
        if is_ensemble:
            vit_srv = service.vit_service
            cnn_srv = service.cnn_service
            if _preprocessor_signature(vit_srv) != _preprocessor_signature(cnn_srv):
                return None
            vit_tensor = vit_srv.preprocessor.inference_transform(sanitized_image).unsqueeze(0).to(vit_srv.device)
            cnn_tensor = cnn_srv.preprocessor.inference_transform(sanitized_image).unsqueeze(0).to(cnn_srv.device)
            if tuple(vit_tensor.shape[-2:]) != tuple(cnn_tensor.shape[-2:]):
                return None
            crop_image = _unnormalize_tensor_to_pil(
                vit_tensor,
                mean=getattr(vit_srv.preprocessor, "mean", (0.485, 0.456, 0.406)),
                std=getattr(vit_srv.preprocessor, "std", (0.229, 0.224, 0.225)),
            )
            with _model_locks((vit_srv, cnn_srv)):
                vit_grids = compute_dinov2_gradcam_grids(vit_srv.model, vit_tensor, target_indices)
                cnn_grids = compute_convnext_gradcam_grids(cnn_srv.model, cnn_tensor, target_indices)
            w_vit = float(getattr(bundle, "vit_weight", 0.50))
            w_cnn = float(getattr(bundle, "cnn_weight", 0.50))
            out_size = crop_image.width

            maps: List[ClassSaliencyMap] = []
            for cls_name, cls_idx, role_label in target_specs:
                v_grid = vit_grids[cls_idx]
                c_grid = cnn_grids[cls_idx]
                v_up = _upsample_map(v_grid, size=out_size)
                c_up = _upsample_map(c_grid, size=out_size)
                fused = _normalize_map(w_vit * v_up + w_cnn * c_up)
                focus_ratio, peak_xy, spatial_cos, hotspot_iou = _compute_spatial_metrics(fused, v_up, c_up)
                maps.append(
                    ClassSaliencyMap(
                        target_class=cls_name,
                        target_index=cls_idx,
                        target_probability=float(class_probabilities.get(cls_name, 0.0)),
                        role_label=role_label,
                        fused_heatmap=fused,
                        vit_heatmap=v_up,
                        cnn_heatmap=c_up,
                        vit_native_grid=v_grid,
                        cnn_native_grid=c_grid,
                        focus_area_ratio=focus_ratio,
                        peak_xy=peak_xy,
                        spatial_cosine_similarity=spatial_cos,
                        hotspot_iou=hotspot_iou,
                    )
                )
            sample_v = next(iter(vit_grids.values()))
            sample_c = next(iter(cnn_grids.values()))
            return SaliencyReport(
                method="ensemble_late_fusion_gradcam",
                is_ensemble=True,
                vit_grid_size=(int(sample_v.shape[0]), int(sample_v.shape[1])),
                cnn_grid_size=(int(sample_c.shape[0]), int(sample_c.shape[1])),
                crop_image=crop_image,
                primary=maps[0],
                secondary=maps[1] if len(maps) > 1 else None,
            )

        # Single-backbone PredictionService
        preprocessor = getattr(service, "preprocessor", None)
        model = getattr(service, "model", None)
        device = getattr(service, "device", "cpu")
        if preprocessor is None or model is None:
            return None

        tensor = preprocessor.inference_transform(sanitized_image).unsqueeze(0).to(device)
        crop_image = _unnormalize_tensor_to_pil(
            tensor,
            mean=getattr(preprocessor, "mean", (0.485, 0.456, 0.406)),
            std=getattr(preprocessor, "std", (0.229, 0.224, 0.225)),
        )
        out_size = crop_image.width
        backbone_name = str(getattr(bundle, "backbone_name", "dinov2_vits14")).lower()
        is_cnn = "convnext" in backbone_name or hasattr(getattr(model, "backbone", None), "features")

        if is_cnn:
            with _model_locks((service,)):
                cnn_grids = compute_convnext_gradcam_grids(model, tensor, target_indices)
            maps = []
            for cls_name, cls_idx, role_label in target_specs:
                c_grid = cnn_grids[cls_idx]
                c_up = _upsample_map(c_grid, size=out_size)
                focus_ratio, peak_xy, _, _ = _compute_spatial_metrics(c_up, None, c_up)
                maps.append(
                    ClassSaliencyMap(
                        target_class=cls_name,
                        target_index=cls_idx,
                        target_probability=float(class_probabilities.get(cls_name, 0.0)),
                        role_label=role_label,
                        fused_heatmap=c_up,
                        vit_heatmap=None,
                        cnn_heatmap=c_up,
                        vit_native_grid=None,
                        cnn_native_grid=c_grid,
                        focus_area_ratio=focus_ratio,
                        peak_xy=peak_xy,
                        spatial_cosine_similarity=None,
                        hotspot_iou=None,
                    )
                )
            sample_c = next(iter(cnn_grids.values()))
            return SaliencyReport(
                method="convnext_stage3_gradcam",
                is_ensemble=False,
                vit_grid_size=None,
                cnn_grid_size=(int(sample_c.shape[0]), int(sample_c.shape[1])),
                crop_image=crop_image,
                primary=maps[0],
                secondary=maps[1] if len(maps) > 1 else None,
            )

        with _model_locks((service,)):
            vit_grids = compute_dinov2_gradcam_grids(model, tensor, target_indices)
        maps = []
        for cls_name, cls_idx, role_label in target_specs:
            v_grid = vit_grids[cls_idx]
            v_up = _upsample_map(v_grid, size=out_size)
            focus_ratio, peak_xy, _, _ = _compute_spatial_metrics(v_up, v_up, None)
            maps.append(
                ClassSaliencyMap(
                    target_class=cls_name,
                    target_index=cls_idx,
                    target_probability=float(class_probabilities.get(cls_name, 0.0)),
                    role_label=role_label,
                    fused_heatmap=v_up,
                    vit_heatmap=v_up,
                    cnn_heatmap=None,
                    vit_native_grid=v_grid,
                    cnn_native_grid=None,
                    focus_area_ratio=focus_ratio,
                    peak_xy=peak_xy,
                    spatial_cosine_similarity=None,
                    hotspot_iou=None,
                )
            )
        sample_v = next(iter(vit_grids.values()))
        return SaliencyReport(
            method="dinov2_patch_gradcam",
            is_ensemble=False,
            vit_grid_size=(int(sample_v.shape[0]), int(sample_v.shape[1])),
            cnn_grid_size=None,
            crop_image=crop_image,
            primary=maps[0],
            secondary=maps[1] if len(maps) > 1 else None,
        )
    except Exception:
        return None


def render_heatmap_overlay(
    base_image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.50,
    draw_hotspot_contour: bool = True,
    hotspot_threshold: float = 0.55,
) -> Image.Image:
    """Blends a [0, 1] saliency heatmap over an RGB PIL image with intensity-modulated alpha and hotspot contour."""
    rgb = np.asarray(base_image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    normed = _normalize_map(heatmap)
    if normed.shape != (h, w):
        normed = cv2.resize(normed, (w, h), interpolation=cv2.INTER_CUBIC)
        normed = _normalize_map(normed)

    heat_u8 = np.clip(normed * 255.0, 0.0, 255.0).astype(np.uint8)
    color_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Keep low-activation peripheral skin visible while emphasizing high-activation regions.
    weight = np.clip(alpha * (0.15 + 0.85 * (normed ** 1.15)), 0.0, 0.82)[..., None]
    blended = np.clip((1.0 - weight) * rgb.astype(np.float32) + weight * color_rgb, 0.0, 255.0).astype(np.uint8)

    if draw_hotspot_contour:
        mask = (normed >= hotspot_threshold).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(blended, contours, -1, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

    return Image.fromarray(blended, mode="RGB")


def image_to_data_url(image: Image.Image) -> str:
    """Encodes a PIL image as a base64 PNG data URL for zero-round-trip web rendering."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def render_heatmap_layer(heatmap: np.ndarray, size: Optional[int] = None) -> Image.Image:
    """Renders a standalone RGBA turbo layer whose alpha encodes activation strength."""
    normed = _normalize_map(heatmap)
    if size is not None and normed.shape[:2] != (size, size):
        normed = _normalize_map(cv2.resize(normed, (size, size), interpolation=cv2.INTER_CUBIC))
    heat_u8 = np.clip(normed * 255.0, 0.0, 255.0).astype(np.uint8)
    color_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgba = np.dstack([color_rgb, heat_u8])
    return Image.fromarray(rgba, mode="RGBA")


ROI_BRANCHES = ("fused", "vit", "cnn")


def compute_roi_statistics(
    report: Optional[SaliencyReport],
    class_key: str,
    branch: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> Dict[str, Any]:
    """Computes attribution statistics for a normalized rectangle inside the exact model frame."""
    if report is None:
        raise ValueError("Spatial attribution is unavailable for this analysis.")
    if class_key not in ("primary", "secondary"):
        raise ValueError("class_key must be 'primary' or 'secondary'.")
    if branch not in ROI_BRANCHES:
        raise ValueError(f"branch must be one of {list(ROI_BRANCHES)}.")
    bounds = (x0, y0, x1, y1)
    if not all(isinstance(value, (int, float)) and math.isfinite(float(value)) for value in bounds):
        raise ValueError("Region coordinates must be finite numbers.")
    x0, y0, x1, y1 = (float(value) for value in bounds)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError("Region coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")

    cmap = report.secondary if class_key == "secondary" else report.primary
    if cmap is None:
        raise ValueError("The requested class has no attribution map.")
    heat = {"fused": cmap.fused_heatmap, "vit": cmap.vit_heatmap, "cnn": cmap.cnn_heatmap}[branch]
    if heat is None:
        raise ValueError("This branch has no attribution map for the selected class.")

    width, height = report.crop_image.size
    heat = np.asarray(heat, dtype=np.float32)
    if heat.shape[:2] != (height, width):
        heat = cv2.resize(heat, (width, height), interpolation=cv2.INTER_CUBIC)
    px0 = max(0, min(width - 1, int(math.floor(x0 * width))))
    px1 = max(px0 + 1, min(width, int(math.ceil(x1 * width))))
    py0 = max(0, min(height - 1, int(math.floor(y0 * height))))
    py1 = max(py0 + 1, min(height, int(math.ceil(y1 * height))))
    if px1 - px0 < 8 or py1 - py0 < 8:
        raise ValueError("Select a region of at least 8 by 8 pixels.")

    region = heat[py0:py1, px0:px1]
    total = float(heat.sum())
    mass = float(region.sum()) / total if total > 1e-8 else 0.0
    return {
        "class_key": class_key,
        "class": cmap.target_class,
        "branch": branch,
        "rect": {"x0": round(x0, 6), "y0": round(y0, 6), "x1": round(x1, 6), "y1": round(y1, 6)},
        "pixel_rect": {"x0": px0, "y0": py0, "x1": px1, "y1": py1},
        "frame": {"width": width, "height": height},
        "mean_activation": round(float(region.mean()), 4),
        "max_activation": round(float(region.max()), 4),
        "activation_mass": round(max(0.0, min(1.0, mass)), 4),
        "area_ratio": round(float(region.size) / float(width * height), 4),
    }


def _serialize_class_map(cmap: ClassSaliencyMap, report: SaliencyReport) -> Dict[str, Any]:
    size = report.crop_image.width
    payload: Dict[str, Any] = {
        "target_class": cmap.target_class,
        "target_index": cmap.target_index,
        "target_probability": cmap.target_probability,
        "role_label": cmap.role_label,
        "focus_area_ratio": cmap.focus_area_ratio,
        "peak_xy": {"x": cmap.peak_xy[0], "y": cmap.peak_xy[1]},
        "spatial_cosine_similarity": cmap.spatial_cosine_similarity,
        "hotspot_iou": cmap.hotspot_iou,
        "fused_overlay_url": image_to_data_url(render_heatmap_overlay(report.crop_image, cmap.fused_heatmap)),
        "fused_heatmap_url": image_to_data_url(render_heatmap_layer(cmap.fused_heatmap, size)),
        "vit_heatmap_url": (
            image_to_data_url(render_heatmap_layer(cmap.vit_heatmap, size))
            if cmap.vit_heatmap is not None
            else None
        ),
        "cnn_heatmap_url": (
            image_to_data_url(render_heatmap_layer(cmap.cnn_heatmap, size))
            if cmap.cnn_heatmap is not None
            else None
        ),
    }
    payload["vit_overlay_url"] = (
        image_to_data_url(render_heatmap_overlay(report.crop_image, cmap.vit_heatmap))
        if cmap.vit_heatmap is not None
        else None
    )
    payload["cnn_overlay_url"] = (
        image_to_data_url(render_heatmap_overlay(report.crop_image, cmap.cnn_heatmap))
        if cmap.cnn_heatmap is not None
        else None
    )
    return payload


def serialize_saliency_report(
    report: Optional[SaliencyReport],
    frame_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Serializes a SaliencyReport (base64 overlays + independent RGBA layers) for JSON responses."""
    if report is None:
        return {"available": False, "reason": "Grad-CAM spatial attribution is unavailable for this model."}

    return {
        "available": True,
        "method": report.method,
        "is_ensemble": report.is_ensemble,
        "vit_grid_size": list(report.vit_grid_size) if report.vit_grid_size else None,
        "cnn_grid_size": list(report.cnn_grid_size) if report.cnn_grid_size else None,
        "frame": {
            "id": frame_id,
            "width": report.crop_image.width,
            "height": report.crop_image.height,
        },
        "crop_image_url": image_to_data_url(report.crop_image),
        "primary": _serialize_class_map(report.primary, report),
        "secondary": _serialize_class_map(report.secondary, report) if report.secondary is not None else None,
    }
