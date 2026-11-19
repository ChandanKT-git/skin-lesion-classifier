from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.config import CLASSES
from ml.data import GT_CSV, IMG_DIR, META_CSV

# Long-tailed toy counts; 2 images per lesion so grouping matters.
FAKE_COUNTS = (40, 20, 16, 14, 12, 12, 12, 12)


def write_fake_isic(root: Path, counts: tuple[int, ...] = FAKE_COUNTS, size: int = 48) -> Path:
    rng = np.random.default_rng(0)
    (root / IMG_DIR).mkdir(parents=True)
    rows, meta = [], []
    for c, n in enumerate(counts):
        for i in range(n):
            name = f"ISIC_{c}{i:05d}"
            img = rng.integers(150, 255, (size, size, 3), dtype=np.uint8)
            img[size // 4: 3 * size // 4, size // 4: 3 * size // 4] = 30 + 20 * c  # dark "lesion"
            Image.fromarray(img).save(root / IMG_DIR / f"{name}.jpg")
            rows.append({"image": name, **{k: float(k == CLASSES[c]) for k in CLASSES}, "UNK": 0.0})
            meta.append({"image": name, "lesion_id": f"L{c}_{i // 2}" if i % 5 else None})
    pd.DataFrame(rows).to_csv(root / GT_CSV, index=False)
    pd.DataFrame(meta).to_csv(root / META_CSV, index=False)
    return root


@pytest.fixture
def fake_isic(tmp_path: Path) -> Path:
    return write_fake_isic(tmp_path / "isic")
