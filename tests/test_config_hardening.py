from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from skin_lesion.config.manager import ConfigManager
from skin_lesion.exceptions import ConfigError


@pytest.fixture
def valid_config():
    return yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("section,key,value", [
    ("system", "seed", "42"),
    ("quality_gate", "blur_threshold", float("nan")),
    ("quality_gate", "blur_threshold", float("inf")),
    ("quality_gate", "blur_warning_threshold", 5.0),
    ("quality_gate", "min_resolution", [-1, 224]),
    ("model", "num_classes", -1),
    ("model.preprocessing", "hair_removal", "yes"),
    ("training", "learning_rate", "0.0005"),
    ("training", "imbalance_strategy", "unknown_strategy"),
    ("evaluation", "high_risk_classes", ["unknown_dx"]),
])
def test_config_rejects_invalid_values(valid_config, section, key, value):
    cfg = deepcopy(valid_config)
    target = cfg
    for part in section.split("."):
        target = target[part]
    target[key] = value
    manager = ConfigManager("configs/config.yaml")
    with pytest.raises(ConfigError):
        manager._validate_schema(cfg)


def _hash(cfg):
    manager = ConfigManager("configs/config.yaml")
    manager.config = cfg
    return manager.hash_config()


def test_hash_ignores_mapping_order_and_normalizes_equivalent_defaults(valid_config):
    reordered = dict(reversed(list(valid_config.items())))
    assert _hash(valid_config) == _hash(reordered)

    without_warning = deepcopy(valid_config)
    reordered_without_warning = deepcopy(reordered)
    without_warning["quality_gate"].pop("blur_warning_threshold", None)
    reordered_without_warning["quality_gate"].pop("blur_warning_threshold", None)
    assert _hash(without_warning) == _hash(reordered_without_warning)


def test_hash_changes_when_effective_setting_changes(valid_config):
    changed = deepcopy(valid_config)
    changed["model"]["preprocessing"]["interpolation"] = "bilinear"
    assert _hash(valid_config) != _hash(changed)


def test_hash_reflects_input_size_changes(valid_config):
    updated = deepcopy(valid_config)
    updated["model"]["input_size"] = 112
    assert _hash(valid_config) != _hash(updated)


def test_auth_section_validates_invalid_types(valid_config):
    changed = deepcopy(valid_config)
    changed["auth"]["password_min_length"] = True
    manager = ConfigManager("configs/config.yaml")
    with pytest.raises(ConfigError):
        manager._validate_schema(changed)
