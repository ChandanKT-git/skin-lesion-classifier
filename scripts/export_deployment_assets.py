"""Packages the git-ignored deployment assets (ConvNeXt bundle + Visual RAG reference JPEGs) for Vultr."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tarfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def export_assets(output_dir: Path, create_tar: bool = True) -> Path:
    """Copies only the required git-ignored runtime assets into ``output_dir`` (and optional .tar.gz)."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy git-ignored ConvNeXt bundle (107 MB) required for ConvNeXt & ViT+CNN Ensemble tracks
    convnext_src = ROOT / "artifacts" / "convnext" / "bundles" / "model_bundle.pth"
    if convnext_src.is_file():
        convnext_dst = output_dir / "artifacts" / "convnext" / "bundles" / "model_bundle.pth"
        convnext_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(convnext_src, convnext_dst)
        print(f"[+] Packaged ConvNeXt bundle: {convnext_src.relative_to(ROOT)} ({convnext_src.stat().st_size / 1e6:.1f} MB)")
    else:
        print(f"[!] Warning: {convnext_src} not found.")

    # 2. Copy only the HAM10000 JPEGs referenced in artifacts/rag/ham10000_rag_index.npz (~25-35 MB instead of 2.6 GB)
    rag_npz = ROOT / "artifacts" / "rag" / "ham10000_rag_index.npz"
    copied_images = 0
    total_img_bytes = 0
    if rag_npz.is_file():
        rag_dst = output_dir / "artifacts" / "rag" / "ham10000_rag_index.npz"
        rag_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rag_npz, rag_dst)

        archive = np.load(rag_npz, allow_pickle=False)
        image_ids = [str(x) for x in archive["image_ids"].tolist()]
        search_dirs = [
            ROOT / "data" / "HAM10000" / "images_part1",
            ROOT / "data" / "HAM10000" / "images_part2",
        ]
        target_img_dir = output_dir / "data" / "HAM10000" / "images_part1"
        target_img_dir.mkdir(parents=True, exist_ok=True)

        for img_id in image_ids:
            for d in search_dirs:
                candidate = d / f"{img_id}.jpg"
                if candidate.is_file():
                    dst = target_img_dir / candidate.name
                    shutil.copy2(candidate, dst)
                    copied_images += 1
                    total_img_bytes += candidate.stat().st_size
                    break
        print(
            f"[+] Packaged {copied_images}/{len(image_ids)} Visual RAG reference JPEGs "
            f"({total_img_bytes / 1e6:.1f} MB vs 2,600 MB full dataset)"
        )
    else:
        print(f"[!] Warning: {rag_npz} not found.")

    if create_tar:
        tar_path = output_dir.parent / "dermaai_vultr_assets.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tar:
            for item in output_dir.iterdir():
                tar.add(item, arcname=item.name)
        print(f"[+] Created deployment archive: {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")
        return tar_path

    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Export git-ignored model & Visual RAG assets for Vultr deployment.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "dist_assets" / "payload",
        help="Staging directory for extracted deployment assets.",
    )
    parser.add_argument(
        "--no-tar",
        action="store_true",
        help="Skip creating dermaai_vultr_assets.tar.gz archive.",
    )
    args = parser.parse_args()
    export_assets(args.output_dir, create_tar=not args.no_tar)


if __name__ == "__main__":
    main()
