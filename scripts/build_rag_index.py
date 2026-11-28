"""Builds the HAM10000 Visual RAG embedding index (artifacts/rag/ham10000_rag_index.npz).

Extracts 384-dimensional L2-normalized DINOv2-LoRA embeddings across distinct HAM10000 lesions
and joins each record with clinical metadata (dx, dx_type, age, sex, localization) and held-out
5-fold out-of-fold (OOF) predictions.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image
import torch

from skin_lesion.config.manager import ConfigManager
from skin_lesion.inference.visual_rag import VisualRAGIndex
from skin_lesion.model.bundle import load_bundle

ROOT = Path(__file__).resolve().parents[1]


def _resolve_image_map(image_dirs: List[Path]) -> Dict[str, Path]:
    mapping: Dict[str, Path] = {}
    for d in image_dirs:
        if not d.is_dir():
            continue
        for p in d.glob("*.jpg"):
            mapping[p.stem] = p
        for p in d.glob("*.png"):
            mapping[p.stem] = p
    return mapping


def build_rag_index(
    per_class: int = 60,
    full: bool = False,
    batch_size: int = 32,
    bundle_path: Path | None = None,
    output_path: Path | None = None,
) -> Path:
    cfg = ConfigManager(ROOT / "configs" / "config.yaml").load()
    meta_path = ROOT / cfg["data"]["metadata_path"]
    image_dirs = [ROOT / d for d in cfg["data"]["image_dirs"]]
    if not meta_path.is_file():
        raise FileNotFoundError(f"HAM10000 metadata CSV not found: {meta_path}")

    df = pd.read_csv(meta_path)
    img_map = _resolve_image_map(image_dirs)
    df = df[df["image_id"].isin(img_map.keys())].copy()

    # Join 5-fold OOF predictions from DINOv2-LoRA if available
    oof_candidates = [
        ROOT / "artifacts" / "lora" / "reports" / "oof_predictions.parquet",
        ROOT / "artifacts" / "baseline" / "reports" / "oof_predictions.parquet",
    ]
    oof_df = None
    for cand in oof_candidates:
        if cand.is_file():
            oof_df = pd.read_parquet(cand)
            break

    if oof_df is not None and "image_id" in oof_df.columns:
        prob_cols = [c for c in oof_df.columns if c.startswith("prob_")]
        oof_sub = oof_df[["image_id", "fold_idx", "predicted_class", *prob_cols]].copy()
        if prob_cols:
            oof_sub["oof_confidence"] = oof_sub[prob_cols].max(axis=1)
        else:
            oof_sub["oof_confidence"] = np.nan
        oof_sub = oof_sub.rename(
            columns={"predicted_class": "oof_predicted_class", "fold_idx": "oof_fold"}
        )[["image_id", "oof_predicted_class", "oof_confidence", "oof_fold"]]
        df = df.merge(oof_sub, on="image_id", how="left")
    else:
        df["oof_predicted_class"] = ""
        df["oof_confidence"] = np.nan
        df["oof_fold"] = -1

    # Deduplicate to 1 representative image per lesion_id first when sampling
    if not full:
        dedup_df = df.drop_duplicates(subset=["lesion_id"], keep="first")
        sampled_parts = []
        for _, grp in dedup_df.groupby("dx"):
            n_take = min(len(grp), int(per_class))
            sampled_parts.append(grp.sample(n=n_take, random_state=42))
        df = pd.concat(sampled_parts, ignore_index=True)

    df = df.reset_index(drop=True)

    resolved_bundle = bundle_path
    if resolved_bundle is None:
        for candidate in (
            ROOT / "artifacts" / "lora" / "bundles" / "model_bundle.pth",
            ROOT / "artifacts" / "baseline" / "bundles" / "model_bundle.pth",
        ):
            if candidate.is_file():
                resolved_bundle = candidate
                break
    if resolved_bundle is None or not resolved_bundle.is_file():
        raise FileNotFoundError("No DINOv2 model bundle found in artifacts/lora or artifacts/baseline.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_bundle(resolved_bundle, device=device)
    model = bundle.get_model(device=device)
    model.to(device)
    model.eval()
    preprocessor = bundle.create_preprocessor()

    all_embeddings: List[np.ndarray] = []
    batch_tensors: List[torch.Tensor] = []

    t0 = time.perf_counter()
    for row in df.itertuples(index=False):
        img_path = img_map[row.image_id]
        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            tensor = preprocessor.inference_transform(rgb)
            batch_tensors.append(tensor)
        if len(batch_tensors) >= batch_size:
            batch = torch.stack(batch_tensors, dim=0).to(device)
            with torch.no_grad():
                feats = model.extract_features(batch).detach().cpu().numpy().astype(np.float32)
            all_embeddings.append(feats)
            batch_tensors.clear()

    if batch_tensors:
        batch = torch.stack(batch_tensors, dim=0).to(device)
        with torch.no_grad():
            feats = model.extract_features(batch).detach().cpu().numpy().astype(np.float32)
        all_embeddings.append(feats)
        batch_tensors.clear()

    embeddings = np.concatenate(all_embeddings, axis=0)
    backbone_tag = f"{bundle.backbone_name}_lora" if getattr(bundle, "use_lora", False) else bundle.backbone_name

    index = VisualRAGIndex(
        embeddings=embeddings,
        image_ids=df["image_id"].astype(str).tolist(),
        lesion_ids=df["lesion_id"].astype(str).tolist(),
        dx=df["dx"].astype(str).tolist(),
        dx_type=df["dx_type"].fillna("histo").astype(str).tolist(),
        age=pd.to_numeric(df["age"], errors="coerce").tolist(),
        sex=df["sex"].fillna("unknown").astype(str).tolist(),
        localization=df["localization"].fillna("unknown").astype(str).tolist(),
        oof_predicted_class=df["oof_predicted_class"].fillna("").astype(str).tolist(),
        oof_confidence=pd.to_numeric(df["oof_confidence"], errors="coerce").tolist(),
        oof_fold=pd.to_numeric(df["oof_fold"], errors="coerce").fillna(-1).astype(int).tolist(),
        backbone_id=backbone_tag,
        image_dirs=image_dirs,
    )
    target = output_path or (ROOT / "artifacts" / "rag" / "ham10000_rag_index.npz")
    saved_path = index.save(target)
    elapsed = time.perf_counter() - t0
    print(
        f"Built Visual RAG index ({index.num_records} lesions, {index.embed_dim}-d {backbone_tag}) "
        f"in {elapsed:.1f}s -> {saved_path}"
    )
    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the HAM10000 Visual RAG embedding index.")
    parser.add_argument("--per-class", type=int, default=60, help="Stratified unique lesions per class (default: 60)")
    parser.add_argument("--full", action="store_true", help="Index all 10,015 HAM10000 images")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size")
    args = parser.parse_args()
    build_rag_index(per_class=args.per_class, full=args.full, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
