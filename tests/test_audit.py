from __future__ import annotations

import numpy as np
import pandas as pd

from ml.audit_diagnostics import topology
from ml.audit_sampling import candidates, select_examples


def test_audit_selection_is_reproducible_unique_and_covers_every_class() -> None:
    rows = pd.DataFrame([{"image": f"{c}_{i:03}", "label": c} for c in range(8) for i in range(12)])
    pool = candidates(rows, 21, 10)
    assert pool.equals(candidates(rows.sample(frac=1, random_state=9), 21, 10))
    images = np.random.default_rng(21).integers(0, 256, (len(pool), 32, 32, 3), dtype=np.uint8)
    first = select_examples(pool, images, 21)
    assert first.equals(select_examples(pool, images, 21))
    assert first.groupby("label").size().to_dict() == dict.fromkeys(range(8), 7)
    assert first.image.nunique() == 56
    assert set(first.selection_reason) == {"small_proxy", "large_proxy", "irregular_proxy", "dark_proxy",
                                           "low_contrast_proxy", "random_1", "random_2"}


def test_topology_reports_empty_full_and_fragmented_masks() -> None:
    assert topology(np.zeros((10, 10), np.uint8))["empty"] == 1
    assert topology(np.ones((10, 10), np.uint8))["full"] == 1
    mask = np.zeros((10, 10), np.uint8)
    mask[1:3, 1:3] = 1
    mask[6:8, 6:8] = 1
    result = topology(mask)
    assert result["component_count"] == 2 and result["largest_component_fraction"] == 0.5
