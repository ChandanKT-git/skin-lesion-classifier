"""Artifact-only seven-class integration uses synthetic fixtures, not extra real detectors."""

import numpy as np
import pandas as pd
import pytest

from ml.phase3.config import CLASS_NAMES, TAILS, Budget, Config
from ml.phase3.density import Gaussian
from ml.phase3.partitions import Partition
from ml.phase3.records import (
    cached_artifact,
    implementation_identity,
    load_scores,
    save_scores,
    verify_artifact,
    write_json,
)
from ml.phase3.stages import stage_s4


def test_features_scores_weights_sampler_artifact_integration(tmp_path):
    cfg = Config()
    frame = pd.DataFrame([{"image": f"{name}_{i}", "class": name} for name in CLASS_NAMES for i in range(3)])
    partition = Partition(0, frame, "a" * 64, "b" * 64)
    directories = []
    rng = np.random.default_rng(10)
    for name in TAILS:
        ids = frame.loc[frame["class"].eq(name), "image"].tolist()
        features = rng.normal(size=(3, 10))
        density = Gaussian.fit(features)
        table = pd.DataFrame(
            {
                "image": ids,
                "class": name,
                "outer_fold": 0,
                "raw_score": density.score(features),
                "role": "smoke_fit",
                "checkpoint_identity": "c" * 64,
                "preprocessing_identity": cfg.preprocessing,
                "scoring_identity": "d" * 64,
                "fit_partition_identity": "e" * 64,
            }
        )
        directory = tmp_path / name
        directories.append(directory)

        def build(directory=directory, table=table, name=name, ids=ids):
            save_scores(directory / "scores.csv", table)
            write_json(
                directory / "report.json",
                {
                    "stage": "S3",
                    "status": "PASS",
                    "class_name": name,
                    "config_identity": cfg.key,
                    "parent_fit": partition.parent_identity,
                    "implementation_identity": implementation_identity(),
                    "membership": ids,
                    "fit_identity": "e" * 64,
                },
            )

        cached_artifact(
            directory / ".complete.json",
            {"synthetic_fixture": name},
            [directory / "scores.csv", directory / "report.json"],
            build,
        )
        np.testing.assert_array_equal(load_scores(directory / "scores.csv").raw_score, table.raw_score)
    out = tmp_path / "S4"
    nv = frame.loc[frame["class"].eq("NV"), "image"].tolist()
    assert not stage_s4(cfg, Budget("S4"), directories, nv, partition, out)
    assert stage_s4(cfg, Budget("S4"), directories, nv, partition, out)
    assert verify_artifact(out, "S4")["sample_positions"] == 24
    weights = pd.read_csv(out / "weights.csv", float_precision="round_trip")
    with np.load(out / "raw_weights.npz") as saved:
        np.testing.assert_array_equal(saved["raw_AID_weight"], weights.raw_AID_weight)
        np.testing.assert_array_equal(saved["sampling_probability"], weights.sampling_probability)
    with pytest.raises(ValueError):
        stage_s4(cfg, Budget("S4"), directories, ["heldout"], partition, out)
