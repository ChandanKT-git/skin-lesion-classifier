from pathlib import Path
from typing import Any, Dict


class ConfigManager:
    """Validates YAML configuration and computes a SHA256 config hash."""

    def __init__(self, config_path: Path):
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self.config_hash: str = ""

    def load(self) -> Dict[str, Any]:
        raise NotImplementedError

    def hash_config(self) -> str:
        raise NotImplementedError
