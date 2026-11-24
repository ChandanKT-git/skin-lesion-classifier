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
    ("system", "seed", True),
    ("quality_gate", "blur_threshold", float("nan")),
    ("quality_gate", "blur_threshold", float("inf")),
    ("model.preprocessing", "std", [0.229, 0.0, 0.225]),
    ("quality_gate", "min_resolution", [-1, 224]),
    ("model.preprocessing.augmentation", "rotation_probability", 1.1),
    ("model.preprocessing", "interpolation", "cubic-ish"),
    ("model.preprocessing", "augmentation", "bad-nested-value"),
    ("training", "learning_rate", "0.0005"),
    ("quality_gate", "max_pixels", 100),
])
def test_config_rejects_invalid_values(valid_config, section, key, value):
    cfg = deepcopy(valid_config)
    target = cfg
    for part in section.split("."):
        target = target[part]
    target[key] = value
    with pytest.raises(ConfigError):
        ConfigManager._validate_schema(cfg)


def _hash(cfg):
    manager = ConfigManager("configs/config.yaml")
    manager.config = cfg
    return manager.hash_config()


def test_hash_ignores_mapping_order_and_normalizes_equivalent_defaults(valid_config):
    reordered = dict(reversed(list(valid_config.items())))
    assert _hash(valid_config) == _hash(reordered)

    without_defaults = deepcopy(valid_config)
    with_defaults = deepcopy(valid_config)
    without_defaults["system"].pop("deterministic_algorithms")
    without_defaults["data"].pop("pin_memory")
    without_defaults["data"].pop("allow_unreferenced_images")
    without_defaults["quality_gate"].pop("max_upload_bytes")
    without_defaults["quality_gate"].pop("max_width")
    without_defaults["quality_gate"].pop("max_height")
    without_defaults["quality_gate"].pop("max_pixels")
    with_defaults["system"].pop("deterministic_algorithms")
    with_defaults["data"].pop("pin_memory")
    with_defaults["data"].pop("allow_unreferenced_images")
    with_defaults["quality_gate"].pop("max_upload_bytes")
    with_defaults["quality_gate"].pop("max_width")
    with_defaults["quality_gate"].pop("max_height")
    with_defaults["quality_gate"].pop("max_pixels")
    assert _hash(without_defaults) == _hash(with_defaults)


def test_hash_changes_when_effective_setting_changes(valid_config):
    changed = deepcopy(valid_config)
    changed["model"]["preprocessing"]["interpolation"] = "bilinear"
    assert _hash(valid_config) != _hash(changed)


def test_hash_resolves_resize_default_from_configured_input_size(valid_config):
    implicit = deepcopy(valid_config)
    implicit["model"]["input_size"] = 112
    implicit["model"]["preprocessing"].pop("resize_shortest_edge")
    explicit = deepcopy(implicit)
    explicit["model"]["preprocessing"]["resize_shortest_edge"] = 128
    assert _hash(implicit) == _hash(explicit)


def test_hash_rejects_non_finite_and_unsupported_values(valid_config):
    changed = deepcopy(valid_config)
    changed["training"]["extra"] = float("nan")
    with pytest.raises(ConfigError, match="non-finite"):
        _hash(changed)

    changed = deepcopy(valid_config)
    changed["training"]["extra"] = object()
    with pytest.raises(ConfigError, match="Unsupported configuration value"):
        _hash(changed)
