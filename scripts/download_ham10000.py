"""Download HAM10000 via kagglehub and place files in data/HAM10000."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEST = PROJECT_ROOT / "data" / "HAM10000"
PART1 = DEST / "images_part1"
PART2 = DEST / "images_part2"


def first_existing(parent: Path, names: list[str]) -> Path | None:
    for name in names:
        candidate = parent / name
        if candidate.exists():
            return candidate
    return None


def copy_jpegs(src: Path, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for jpg in src.glob("*.jpg"):
        target = dest / jpg.name
        if not target.exists():
            shutil.copy2(jpg, target)
        count += 1
    return count


def main() -> None:
    print("Downloading HAM10000 with kagglehub (resumes if a partial archive exists)...")
    cache_path = Path(kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000"))
    print("Path to dataset files:", cache_path)

    DEST.mkdir(parents=True, exist_ok=True)
    PART1.mkdir(parents=True, exist_ok=True)
    PART2.mkdir(parents=True, exist_ok=True)

    metadata = first_existing(
        cache_path,
        ["HAM10000_metadata.csv", "ham10000_metadata.csv"],
    )
    if metadata is None:
        matches = list(cache_path.rglob("*metadata*.csv"))
        metadata = matches[0] if matches else None
    if metadata is None:
        raise FileNotFoundError(f"Could not find HAM10000 metadata CSV under {cache_path}")

    dest_csv = DEST / "HAM10000_metadata.csv"
    shutil.copy2(metadata, dest_csv)
    print(f"Copied metadata -> {dest_csv}")

    src_part1 = first_existing(
        cache_path,
        [
            "HAM10000_images_part_1",
            "ham10000_images_part_1",
            "HAM10000_images_part1",
        ],
    )
    src_part2 = first_existing(
        cache_path,
        [
            "HAM10000_images_part_2",
            "ham10000_images_part_2",
            "HAM10000_images_part2",
        ],
    )

    if src_part1 is None or src_part2 is None:
        jpg_dirs = [p for p in cache_path.iterdir() if p.is_dir() and any(p.glob("*.jpg"))]
        print("Image folders found:", [str(p) for p in jpg_dirs])
        if len(jpg_dirs) >= 2:
            src_part1, src_part2 = jpg_dirs[0], jpg_dirs[1]
        elif len(jpg_dirs) == 1:
            raise RuntimeError(
                "Only one JPEG folder found; expected two HAM10000 image parts."
            )
        else:
            raise FileNotFoundError(f"No JPEG image folders under {cache_path}")

    n1 = copy_jpegs(src_part1, PART1)
    n2 = copy_jpegs(src_part2, PART2)
    total = n1 + n2
    print(f"Copied {n1} images to {PART1}")
    print(f"Copied {n2} images to {PART2}")
    print(f"Total JPEGs: {total} (expected 10015)")
    print("Done.")


if __name__ == "__main__":
    main()
