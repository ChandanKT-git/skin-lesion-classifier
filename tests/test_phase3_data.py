"""Data isolation, cycling, deterministic views and downstream ID sampling."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ml.cache import file_digest
from ml.phase3.aid import aid_table
from ml.phase3.config import CLASS_NAMES, Config, detector_seed, seed_for
from ml.phase3.partitions import Partition, read_partition
from ml.phase3.sampling import sample_epoch
from ml.phase3.training import ShuffledCycle
from ml.phase3.transforms import Presentations, scoring_tensor, three_views


def toy_partition():
    frame = pd.DataFrame([{"image": f"{c}{i}", "class": c} for c in CLASS_NAMES for i in range(3)])
    return Partition(0, frame, "a" * 64, "b" * 64)


def test_shuffled_cycle_coverage_wrap_and_resume():
    ids = ["a", "b", "c"]
    cycle = ShuffledCycle(ids, 21)
    entries = cycle.take(20)
    for start in range(0, 18, 3):
        assert {image for image, _ in entries[start : start + 3]} == set(ids)
    assert [index for _, index in entries] == list(range(20))
    state = cycle.state_dict()
    expected = cycle.take(100)
    resumed = ShuffledCycle(ids[::-1], 999)
    resumed.load_state_dict(state)
    assert resumed.take(100) == expected
    # Logical epoch has no reset call; arbitrary call segmentation preserves the stream.
    a, b = ShuffledCycle(ids, 4), ShuffledCycle(ids, 4)
    assert a.take(10) + a.take(11) == b.take(21)
    tiny = ShuffledCycle(["one"], 1)
    assert [name for name, _ in tiny.take(16)] == ["one"] * 16
    with pytest.raises(ValueError):
        ShuffledCycle(["different"], 1).load_state_dict(state)
    with pytest.raises(ValueError):
        ShuffledCycle([], 1)
    with pytest.raises(ValueError):
        ShuffledCycle(["a", "a"], 1)


def test_view_alignment_and_rng_isolation(tmp_path):
    cfg = Config()
    array = np.random.default_rng(3).integers(0, 256, (43, 71, 3), dtype=np.uint8)
    image = Image.fromarray(array)
    state = torch.get_rng_state().clone()
    a = three_views(image, cfg, 17)
    b = three_views(image, cfg, 17)
    assert a.shape == (3, 3, 380, 380) and a.dtype == torch.float32
    assert torch.isfinite(a).all() and torch.equal(a, b)
    assert not torch.equal(a[0], a[1]) and not torch.equal(a[0], a[2])
    assert torch.equal(state, torch.get_rng_state())
    if torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state().clone()
        three_views(image, cfg, 20)
        assert torch.equal(cuda_state, torch.cuda.get_rng_state())
    assert not torch.equal(a, three_views(image, cfg, 18))
    assert scoring_tensor(image, cfg).shape == (3, 380, 380)
    path = tmp_path / "a.png"
    image.save(path)
    dataset = Presentations([("a", 0), ("a", 1)], {"a": path}, cfg, "MEL", 0)
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch["image"] == ["a", "a"]
    assert batch["labels"].tolist() == [[0, 1, 2], [0, 1, 2]]
    assert batch["presentation"].tolist() == [0, 1]


def test_worker_count_independence(tmp_path):
    path = tmp_path / "image.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(path)
    dataset = Presentations([("a", i) for i in range(2)], {"a": path}, Config(), "MEL", 0)
    serial = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    parallel = next(iter(DataLoader(dataset, batch_size=2, num_workers=2)))
    assert torch.equal(serial["views"], parallel["views"])
    assert seed_for(21, "MEL") != seed_for(21, "DF")


def test_sampler_counts_seeds_and_alignment():
    partition = toy_partition()
    expected = partition.frame.loc[partition.frame["class"].ne("NV")]
    weights, _ = aid_table(expected.assign(raw_score=np.tile([0.0, 1.0, 2.0], 7)), expected)
    nv_ids = partition.frame.loc[partition.frame["class"].eq("NV"), "image"].tolist()
    a = sample_epoch(weights.iloc[::-1], nv_ids, partition, 21)
    b = sample_epoch(weights, nv_ids, partition, 21)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 24 and a.groupby("class").size().eq(3).all()
    assert set(a.loc[a["class"].eq("NV"), "image"]) == set(nv_ids)
    assert not a.equals(sample_epoch(weights, nv_ids, partition, 22))
    # Singleton tails force replacement repeats without flaky frequency assertions.
    single = weights.groupby("class").head(1).copy()
    single["raw_AID_weight"] = single["sampling_probability"] = 1.0
    result = sample_epoch(single, nv_ids, partition, 21)
    assert result.loc[result["class"].eq("MEL"), "image"].nunique() == 1
    with pytest.raises(ValueError):
        sample_epoch(single, nv_ids, partition, 21, replacement=False)
    for invalid in (
        weights.iloc[:-3],
        pd.concat([weights, weights.iloc[:1]]),
        weights.assign(raw_AID_weight=0.0),
        weights.assign(sampling_probability=np.nan),
    ):
        with pytest.raises(ValueError):
            sample_epoch(invalid, nv_ids, partition, 21)
    with pytest.raises(ValueError):
        sample_epoch(weights, ["official-test-image"], partition, 21)


def test_manifest_direct_usage_and_forbidden_partitions(fake_isic, tmp_path):
    from ml.data import load_isic

    source = load_isic(fake_isic, check_counts=False)
    # Synthetic approved fixture: known lesion groups share an assignment, no rebuilding function called.
    groups = {g: i % 5 for i, g in enumerate(sorted(source.group.unique()))}
    source["test_fold"] = source.group.map(groups)
    source["sha256"] = [f"hash-{i}" for i in range(len(source))]
    manifest = tmp_path / "folds.csv"
    source.to_csv(manifest, index=False)
    partition = read_partition(manifest, file_digest(manifest), fake_isic, 0)
    assert len(partition.frame) == source.test_fold.ne(0).sum()
    assert set(partition.frame.image) == set(source.loc[source.test_fold.ne(0), "image"])
    assert "AKIEC" in set(partition.frame["class"]) and "AK" not in set(partition.frame["class"])
    heldout = source.loc[source.test_fold.eq(0), "image"].iloc[0]
    with pytest.raises(ValueError):
        partition.select([heldout])
    with pytest.raises(ValueError):
        read_partition(manifest, "0" * 64, fake_isic, 0)
    source.loc[0, "group"] = source.loc[1, "group"]
    source.loc[0, "test_fold"] = (source.loc[1, "test_fold"] + 1) % 5
    source.to_csv(manifest, index=False)
    with pytest.raises(ValueError, match="Leakage"):
        read_partition(manifest, file_digest(manifest), fake_isic, 0)


def test_fixed_method_and_budgets():
    cfg = Config()
    assert detector_seed(cfg, 2, "MEL") == 2121
    from ml.phase3.stages import _require_smoke

    _require_smoke(cfg)
    with pytest.raises(ValueError, match="smoke-only"):
        _require_smoke(Config.research())
    for overrides in ({"resolution": 224}, {"features": 448}, {"mode": "automatic"}, {"microbatch": 1}):
        with pytest.raises(ValueError):
            replace(cfg, **overrides)
