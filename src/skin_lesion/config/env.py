"""Lightweight .env loader using Python stdlib so local runs pick up .env automatically."""
from __future__ import annotations

import os
from pathlib import Path


def load_env_file(path: Path | str, *, override: bool = False) -> int:
    """Parse a .env file into os.environ, returning the number of variables set."""
    env_path = Path(path)
    if not env_path.is_file():
        return 0

    loaded = 0
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        if not key or not value:
            continue
        if override or key not in os.environ or not os.environ[key].strip():
            os.environ[key] = value
            loaded += 1
    return loaded
