"""Content identities, safe legacy misses, schema persistence and explicit stage bounds."""

import json

import numpy as np
import pandas as pd
import pytest

from ml.cache import identity
from ml.phase3.config import Budget
from ml.phase3.records import cached_artifact, load_scores, save_scores, verify_artifact, write_json
from ml.phase3.stages import stage_s4


def test_keyed_score_roundtrip_and_invalid_inputs(tmp_path):
    table = pd.DataFrame(
        {
            "image": ["a", "b"],
            "class": ["MEL", "MEL"],
            "outer_fold": 0,
            "raw_score": [1 / 3, np.sqrt(2)],
            "role": "smoke_fit",
            **{
                key: "a" * 64
                for key in (
                    "checkpoint_identity",
                    "preprocessing_identity",
                    "scoring_identity",
                    "fit_partition_identity",
                )
            },
        }
    )
    path = tmp_path / "scores.csv"
    save_scores(path, table)
    loaded = load_scores(path)
    np.testing.assert_array_equal(loaded.raw_score, table.raw_score)
    with pytest.raises(FileExistsError):
        save_scores(path, table)
    for invalid in (
        table.assign(raw_score=np.nan),
        table.assign(role="outer_test"),
        pd.concat([table, table.iloc[:1]]),
        table.drop(columns="checkpoint_identity"),
    ):
        with pytest.raises(ValueError):
            save_scores(tmp_path / "bad.csv", invalid)


def test_cache_hits_dependency_invalidation_and_legacy(tmp_path):
    marker, output = tmp_path / ".complete.json", tmp_path / "report.json"
    calls = []

    def build():
        calls.append(1)
        write_json(output, {"stage": "S0", "status": "PASS"})

    deps = {"image": "a", "checkpoint": "b", "implementation": "c", "config": {"x": 1}, "fit": "d"}
    assert not cached_artifact(marker, deps, [output], build)
    assert cached_artifact(marker, dict(reversed(list(deps.items()))), [output], build)
    assert verify_artifact(tmp_path, "S0")["status"] == "PASS"
    for key in deps:
        changed = {**deps, key: "changed"}
        assert not cached_artifact(marker, changed, [output], build)
        assert cached_artifact(marker, changed, [output], build)
    output.write_text("corrupt")
    with pytest.raises((ValueError, json.JSONDecodeError)):
        verify_artifact(tmp_path)
    assert not cached_artifact(marker, deps, [output], build)
    marker.write_text("legacy marker")
    assert not cached_artifact(marker, deps, [output], build)
    assert list((tmp_path / "cache_history").iterdir())
    assert identity({"a": 1, "b": 2}) == identity({"b": 2, "a": 1})


def test_caps_and_no_implicit_s4_training(tmp_path):
    from ml.phase3.config import Config
    from ml.phase3.partitions import Partition

    with pytest.raises(ValueError):
        Budget("all")
    with pytest.raises(ValueError):
        Budget("S2", seconds=99999)
    with pytest.raises(ValueError, match="seven"):
        stage_s4(Config(), Budget("S4"), [], ["NV0"], Partition(0, pd.DataFrame(), "a" * 64, "b" * 64), tmp_path)
