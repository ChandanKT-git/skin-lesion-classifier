from pathlib import Path
import random
import copy
import numpy as np
import pytest
import torch
import yaml

from skin_lesion.config.manager import ConfigManager
from skin_lesion.exceptions import ConfigError
from skin_lesion.utils.reproducibility import (
    get_environment_metadata,
    get_generator,
    seed_everything,
    seed_worker,
)

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


def test_load_valid_default_config():
    """Verify that configs/config.yaml loads successfully and validates against schema."""
    mgr = ConfigManager(DEFAULT_CONFIG_PATH)
    cfg = mgr.load()
    assert isinstance(cfg, dict)
    assert len(mgr.config_hash) == 64
    assert mgr.config_hash == mgr.hash_config()
    for section in ConfigManager.MANDATORY_SECTIONS:
        assert section in cfg


def test_hash_config_determinism(tmp_path):
    """Verify that identical configurations produce identical SHA-256 hashes."""
    mgr1 = ConfigManager(DEFAULT_CONFIG_PATH)
    hash1 = mgr1.hash_config()

    mgr2 = ConfigManager(DEFAULT_CONFIG_PATH)
    hash2 = mgr2.hash_config()

    assert hash1 == hash2

    # Modify one value in a temp config and verify hash changes
    temp_cfg = copy.deepcopy(mgr1.config)
    temp_cfg["system"]["seed"] = 9999
    temp_path = tmp_path / "modified_config.yaml"
    with open(temp_path, "w") as f:
        yaml.dump(temp_cfg, f)

    mgr_mod = ConfigManager(temp_path)
    hash_mod = mgr_mod.hash_config()
    assert hash_mod != hash1


def test_missing_file_raises_config_error(tmp_path):
    """Verify that attempting to load a non-existent file raises ConfigError."""
    mgr = ConfigManager(tmp_path / "non_existent.yaml")
    with pytest.raises(ConfigError, match="does not exist"):
        mgr.load()


def test_invalid_yaml_syntax_raises_config_error(tmp_path):
    """Verify that invalid YAML syntax raises ConfigError."""
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("system: [unclosed list", encoding="utf-8")
    mgr = ConfigManager(bad_file)
    with pytest.raises(ConfigError, match="Could not parse YAML"):
        mgr.load()


def test_missing_mandatory_section_raises_config_error(tmp_path):
    """Verify that missing any mandatory section raises ConfigError."""
    base_mgr = ConfigManager(DEFAULT_CONFIG_PATH)
    base_cfg = base_mgr.load()

    for section in ConfigManager.MANDATORY_SECTIONS:
        incomplete_cfg = copy.deepcopy(base_cfg)
        del incomplete_cfg[section]

        temp_path = tmp_path / f"missing_{section}.yaml"
        with open(temp_path, "w") as f:
            yaml.dump(incomplete_cfg, f)

        mgr = ConfigManager(temp_path)
        with pytest.raises(ConfigError, match=f"Missing mandatory configuration section: '{section}'"):
            mgr.load()


def test_missing_required_field_raises_config_error(tmp_path):
    """Verify that missing required inner fields raises ConfigError."""
    base_mgr = ConfigManager(DEFAULT_CONFIG_PATH)
    base_cfg = base_mgr.load()

    test_cases = [
        ("system", "seed", "Section 'system' requires integer field 'seed'"),
        ("training", "imbalance_strategy", "Section 'training' is missing required field 'imbalance_strategy'"),
        ("checkpoint", "min_specificity", "Section 'checkpoint' is missing required field 'min_specificity'"),
        ("quality_gate", "blur_threshold", "Section 'quality_gate' is missing required field 'blur_threshold'"),
    ]

    for section, field, match_msg in test_cases:
        bad_cfg = copy.deepcopy(base_cfg)
        del bad_cfg[section][field]

        temp_path = tmp_path / f"missing_{section}_{field}.yaml"
        with open(temp_path, "w") as f:
            yaml.dump(bad_cfg, f)

        mgr = ConfigManager(temp_path)
        with pytest.raises(ConfigError, match=match_msg):
            mgr.load()


def test_invalid_imbalance_strategy_raises_config_error(tmp_path):
    """Verify that an unsupported imbalance strategy raises ConfigError."""
    base_mgr = ConfigManager(DEFAULT_CONFIG_PATH)
    bad_cfg = copy.deepcopy(base_mgr.load())
    bad_cfg["training"]["imbalance_strategy"] = "invalid_strategy"

    temp_path = tmp_path / "bad_strategy.yaml"
    with open(temp_path, "w") as f:
        yaml.dump(bad_cfg, f)

    mgr = ConfigManager(temp_path)
    with pytest.raises(ConfigError, match="Invalid 'training.imbalance_strategy'"):
        mgr.load()


def test_high_risk_classes_validation(tmp_path):
    """Verify that high-risk classes must be a subset of class_order."""
    base_mgr = ConfigManager(DEFAULT_CONFIG_PATH)
    bad_cfg = copy.deepcopy(base_mgr.load())
    bad_cfg["evaluation"]["high_risk_classes"] = ["mel", "unknown_disease"]

    temp_path = tmp_path / "bad_high_risk.yaml"
    with open(temp_path, "w") as f:
        yaml.dump(bad_cfg, f)

    mgr = ConfigManager(temp_path)
    with pytest.raises(ConfigError, match="contains classes not in 'model.class_order'"):
        mgr.load()


def test_seed_everything_determinism():
    """Verify that seed_everything produces deterministic random sequences across packages."""
    seed_everything(123)
    py_val_1 = random.random()
    np_val_1 = np.random.rand()
    torch_val_1 = torch.rand(5).tolist()

    seed_everything(123)
    py_val_2 = random.random()
    np_val_2 = np.random.rand()
    torch_val_2 = torch.rand(5).tolist()

    assert py_val_1 == py_val_2
    assert np_val_1 == np_val_2
    assert torch_val_1 == torch_val_2


def test_reproducibility_generator_and_metadata():
    """Verify generator seeding and environment metadata capture."""
    gen1 = get_generator(42)
    val1 = torch.randn(4, generator=gen1).tolist()

    gen2 = get_generator(42)
    val2 = torch.randn(4, generator=gen2).tolist()

    assert val1 == val2

    meta = get_environment_metadata()
    assert "python_version" in meta
    assert "torch_version" in meta
    assert "cuda_available" in meta

