import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from skin_lesion.exceptions import ConfigError


class ConfigManager:
    """Validates YAML configuration and computes a SHA256 config hash."""

    MANDATORY_SECTIONS = (
        "system",
        "data",
        "model",
        "training",
        "checkpoint",
        "quality_gate",
        "evaluation",
        "persistence",
    )

    VALID_IMBALANCE_STRATEGIES = (
        "plain_ce",
        "weighted_ce",
        "weighted_ce_oversample",
    )

    def __init__(self, config_path: Union[str, Path]):
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self.config_hash: str = ""

    def load(self) -> Dict[str, Any]:
        """Loads YAML, validates all sections/keys, computes hash, and returns config dict."""
        if not self.config_path.is_file():
            raise ConfigError(f"Config file does not exist: {self.config_path}")

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw_config = yaml.safe_load(f)
        except Exception as exc:
            raise ConfigError(f"Could not parse YAML from {self.config_path}: {exc}") from exc

        if not isinstance(raw_config, dict):
            raise ConfigError(f"Configuration root in {self.config_path} must be a dictionary/mapping")

        self._validate_schema(raw_config)
        self.config = raw_config
        self.config_hash = self.hash_config()
        return self.config

    def hash_config(self) -> str:
        """Computes a deterministic SHA256 hex digest of the configuration."""
        if not self.config:
            self.load()
        canonical_json = json.dumps(
            self.config, sort_keys=True, separators=(",", ":"), default=str
        )
        self.config_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        return self.config_hash

    def _validate_schema(self, cfg: Dict[str, Any]) -> None:
        """Validates all mandatory sections and their required fields and types."""
        # 1. Section presence
        for section in self.MANDATORY_SECTIONS:
            if section not in cfg:
                raise ConfigError(f"Missing mandatory configuration section: '{section}'")
            if not isinstance(cfg[section], dict):
                raise ConfigError(f"Configuration section '{section}' must be a dictionary")

        # 2. Section: system
        sys_cfg = cfg["system"]
        if "seed" not in sys_cfg or not isinstance(sys_cfg["seed"], int):
            raise ConfigError("Section 'system' requires integer field 'seed'")
        if "device" not in sys_cfg or not isinstance(sys_cfg["device"], str):
            raise ConfigError("Section 'system' requires string field 'device'")

        # 3. Section: data
        data_cfg = cfg["data"]
        for key in ("metadata_path", "image_dirs", "n_outer_folds", "val_fraction", "num_workers"):
            if key not in data_cfg:
                raise ConfigError(f"Section 'data' is missing required field '{key}'")
        if not isinstance(data_cfg["image_dirs"], list) or len(data_cfg["image_dirs"]) == 0:
            raise ConfigError("Field 'data.image_dirs' must be a non-empty list of paths")
        if not isinstance(data_cfg["n_outer_folds"], int) or data_cfg["n_outer_folds"] < 2:
            raise ConfigError("Field 'data.n_outer_folds' must be an integer >= 2")
        val_frac = data_cfg["val_fraction"]
        if not isinstance(val_frac, (int, float)) or not (0.0 < float(val_frac) < 1.0):
            raise ConfigError("Field 'data.val_fraction' must be a float between 0.0 and 1.0")
        if not isinstance(data_cfg["num_workers"], int) or data_cfg["num_workers"] < 0:
            raise ConfigError("Field 'data.num_workers' must be a non-negative integer")

        # 4. Section: model
        model_cfg = cfg["model"]
        for key in ("backbone_name", "input_size", "num_classes", "class_order", "freeze_backbone"):
            if key not in model_cfg:
                raise ConfigError(f"Section 'model' is missing required field '{key}'")
        if not isinstance(model_cfg["backbone_name"], str) or not model_cfg["backbone_name"].strip():
            raise ConfigError("Field 'model.backbone_name' must be a non-empty string")
        if not isinstance(model_cfg["input_size"], int) or model_cfg["input_size"] <= 0:
            raise ConfigError("Field 'model.input_size' must be a positive integer")
        if not isinstance(model_cfg["num_classes"], int) or model_cfg["num_classes"] <= 0:
            raise ConfigError("Field 'model.num_classes' must be a positive integer")
        if not isinstance(model_cfg["class_order"], list) or len(model_cfg["class_order"]) != model_cfg["num_classes"]:
            raise ConfigError("Field 'model.class_order' must be a list of strings matching 'num_classes'")
        if len(set(model_cfg["class_order"])) != len(model_cfg["class_order"]):
            raise ConfigError("Field 'model.class_order' must not contain duplicates")
        if not isinstance(model_cfg["freeze_backbone"], bool):
            raise ConfigError("Field 'model.freeze_backbone' must be a boolean")
        if "preprocessing" in model_cfg and isinstance(model_cfg["preprocessing"], dict):
            prep_cfg = model_cfg["preprocessing"]
            if "hair_removal" in prep_cfg and not isinstance(prep_cfg["hair_removal"], bool):
                raise ConfigError("Field 'model.preprocessing.hair_removal' must be a boolean")
            if "vignette_crop" in prep_cfg and not isinstance(prep_cfg["vignette_crop"], bool):
                raise ConfigError("Field 'model.preprocessing.vignette_crop' must be a boolean")

        # 5. Section: training
        train_cfg = cfg["training"]
        for key in ("imbalance_strategy", "learning_rate", "weight_decay", "batch_size", "epochs", "early_stopping_patience"):
            if key not in train_cfg:
                raise ConfigError(f"Section 'training' is missing required field '{key}'")
        if train_cfg["imbalance_strategy"] not in self.VALID_IMBALANCE_STRATEGIES:
            raise ConfigError(
                f"Invalid 'training.imbalance_strategy': '{train_cfg['imbalance_strategy']}'. "
                f"Supported options: {list(self.VALID_IMBALANCE_STRATEGIES)}"
            )
        if not isinstance(train_cfg["learning_rate"], (int, float)) or train_cfg["learning_rate"] <= 0:
            raise ConfigError("Field 'training.learning_rate' must be a positive float")
        if not isinstance(train_cfg["weight_decay"], (int, float)) or train_cfg["weight_decay"] < 0:
            raise ConfigError("Field 'training.weight_decay' must be a non-negative float")
        if not isinstance(train_cfg["batch_size"], int) or train_cfg["batch_size"] <= 0:
            raise ConfigError("Field 'training.batch_size' must be a positive integer")
        if not isinstance(train_cfg["epochs"], int) or train_cfg["epochs"] <= 0:
            raise ConfigError("Field 'training.epochs' must be a positive integer")
        if not isinstance(train_cfg["early_stopping_patience"], int) or train_cfg["early_stopping_patience"] <= 0:
            raise ConfigError("Field 'training.early_stopping_patience' must be a positive integer")

        # 6. Section: checkpoint
        chk_cfg = cfg["checkpoint"]
        for key in ("selection_criterion", "min_specificity", "tiebreaker"):
            if key not in chk_cfg:
                raise ConfigError(f"Section 'checkpoint' is missing required field '{key}'")
        min_spec = chk_cfg["min_specificity"]
        if not isinstance(min_spec, (int, float)) or not (0.0 <= float(min_spec) <= 1.0):
            raise ConfigError("Field 'checkpoint.min_specificity' must be a float between 0.0 and 1.0")

        # 7. Section: quality_gate
        qg_cfg = cfg["quality_gate"]
        for key in ("enabled", "supported_formats", "min_resolution", "blur_threshold"):
            if key not in qg_cfg:
                raise ConfigError(f"Section 'quality_gate' is missing required field '{key}'")
        if not isinstance(qg_cfg["enabled"], bool):
            raise ConfigError("Field 'quality_gate.enabled' must be a boolean")
        if not isinstance(qg_cfg["supported_formats"], list) or len(qg_cfg["supported_formats"]) == 0:
            raise ConfigError("Field 'quality_gate.supported_formats' must be a non-empty list of format strings")
        if (
            not isinstance(qg_cfg["min_resolution"], (list, tuple))
            or len(qg_cfg["min_resolution"]) != 2
            or not all(isinstance(dim, int) and dim > 0 for dim in qg_cfg["min_resolution"])
        ):
            raise ConfigError("Field 'quality_gate.min_resolution' must be a list/tuple of two positive integers [width, height]")
        blur_threshold = qg_cfg["blur_threshold"]
        if (isinstance(blur_threshold, bool) or not isinstance(blur_threshold, (int, float))
                or not math.isfinite(float(blur_threshold)) or blur_threshold < 0):
            raise ConfigError("Field 'quality_gate.blur_threshold' must be a finite non-negative float")
        warning_threshold = qg_cfg.get("blur_warning_threshold", max(35.0, float(blur_threshold)))
        if (isinstance(warning_threshold, bool) or not isinstance(warning_threshold, (int, float))
                or not math.isfinite(float(warning_threshold)) or warning_threshold < blur_threshold):
            raise ConfigError("Field 'quality_gate.blur_warning_threshold' must be finite and at least blur_threshold")

        # 8. Section: evaluation
        eval_cfg = cfg["evaluation"]
        for key in ("high_risk_classes", "bootstrap_iterations", "ece_bins"):
            if key not in eval_cfg:
                raise ConfigError(f"Section 'evaluation' is missing required field '{key}'")
        if not isinstance(eval_cfg["high_risk_classes"], list) or len(eval_cfg["high_risk_classes"]) == 0:
            raise ConfigError("Field 'evaluation.high_risk_classes' must be a non-empty list of class strings")
        # Validate that high_risk_classes are a subset of class_order
        invalid_high_risk = set(eval_cfg["high_risk_classes"]) - set(model_cfg["class_order"])
        if invalid_high_risk:
            raise ConfigError(
                f"Field 'evaluation.high_risk_classes' contains classes not in 'model.class_order': {sorted(invalid_high_risk)}"
            )
        if not isinstance(eval_cfg["bootstrap_iterations"], int) or eval_cfg["bootstrap_iterations"] <= 0:
            raise ConfigError("Field 'evaluation.bootstrap_iterations' must be a positive integer")
        if not isinstance(eval_cfg["ece_bins"], int) or eval_cfg["ece_bins"] <= 0:
            raise ConfigError("Field 'evaluation.ece_bins' must be a positive integer")

        # 9. Section: persistence
        pers_cfg = cfg["persistence"]
        for key in ("database_path", "image_storage_dir", "retention_days"):
            if key not in pers_cfg:
                raise ConfigError(f"Section 'persistence' is missing required field '{key}'")
        if not isinstance(pers_cfg["retention_days"], int) or pers_cfg["retention_days"] <= 0:
            raise ConfigError("Field 'persistence.retention_days' must be a positive integer")

        # 10. Optional Section: auth
        if "auth" in cfg:
            auth_cfg = cfg["auth"]
            if not isinstance(auth_cfg, dict):
                raise ConfigError("Configuration section 'auth' must be a dictionary")
            for bool_key in ("demo_accounts_enabled", "self_registration_enabled"):
                if bool_key in auth_cfg and not isinstance(auth_cfg[bool_key], bool):
                    raise ConfigError(f"Field 'auth.{bool_key}' must be a boolean")
            if "self_registration_roles" in auth_cfg:
                roles = auth_cfg["self_registration_roles"]
                if not isinstance(roles, list) or not all(r in ("doctor", "ml_reviewer") for r in roles):
                    raise ConfigError("Field 'auth.self_registration_roles' must be a list of valid roles")
            for int_key, min_val in (
                ("password_min_length", 1),
                ("pbkdf2_iterations", 1000),
                ("max_failed_attempts", 1),
                ("lockout_window_seconds", 1),
                ("cookie_ttl_days", 1),
            ):
                if int_key in auth_cfg:
                    val = auth_cfg[int_key]
                    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                        raise ConfigError(f"Field 'auth.{int_key}' must be an integer >= {min_val}")
            if "cookie_name" in auth_cfg:
                cname = auth_cfg["cookie_name"]
                if not isinstance(cname, str) or not cname.strip():
                    raise ConfigError("Field 'auth.cookie_name' must be a non-empty string")

        # 11. Optional Section: ai
        if "ai" in cfg:
            ai_cfg = cfg["ai"]
            if not isinstance(ai_cfg, dict):
                raise ConfigError("Configuration section 'ai' must be a dictionary")
            if "call_timeout_seconds" in ai_cfg:
                value = ai_cfg["call_timeout_seconds"]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 1:
                    raise ConfigError("Field 'ai.call_timeout_seconds' must be a number >= 1")
            if "max_output_tokens" in ai_cfg:
                value = ai_cfg["max_output_tokens"]
                if isinstance(value, bool) or not isinstance(value, int) or value < 64:
                    raise ConfigError("Field 'ai.max_output_tokens' must be an integer >= 64")
            if "model" in ai_cfg and (not isinstance(ai_cfg["model"], str) or not ai_cfg["model"].strip()):
                raise ConfigError("Field 'ai.model' must be a non-empty string when provided")

        # 12. Optional Section: copilot
        if "copilot" in cfg:
            cop_cfg = cfg["copilot"]
            if not isinstance(cop_cfg, dict):
                raise ConfigError("Configuration section 'copilot' must be a dictionary")
            for bool_key in ("enabled", "auto_trigger", "stream_enabled", "include_image_crop"):
                if bool_key in cop_cfg and not isinstance(cop_cfg[bool_key], bool):
                    raise ConfigError(f"Field 'copilot.{bool_key}' must be a boolean")
            if "provider" in cop_cfg:
                valid_providers = ("auto", "gemini", "groq", "openrouter", "openai", "fallback")
                if cop_cfg["provider"] not in valid_providers:
                    raise ConfigError(
                        f"Field 'copilot.provider' must be one of {list(valid_providers)}"
                    )
            if "model" in cop_cfg and not isinstance(cop_cfg["model"], str):
                raise ConfigError("Field 'copilot.model' must be a string")
            if "timeout_seconds" in cop_cfg:
                ts = cop_cfg["timeout_seconds"]
                if isinstance(ts, bool) or not isinstance(ts, (int, float)) or float(ts) <= 0:
                    raise ConfigError("Field 'copilot.timeout_seconds' must be a positive number")
            if "max_retries" in cop_cfg:
                mr = cop_cfg["max_retries"]
                if isinstance(mr, bool) or not isinstance(mr, int) or mr < 0 or mr > 3:
                    raise ConfigError("Field 'copilot.max_retries' must be an integer between 0 and 3")
            if "js_conflict_threshold" in cop_cfg:
                js_t = cop_cfg["js_conflict_threshold"]
                if isinstance(js_t, bool) or not isinstance(js_t, (int, float)) or float(js_t) < 0:
                    raise ConfigError("Field 'copilot.js_conflict_threshold' must be a non-negative number")
