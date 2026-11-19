"""Authoritative keyed records, immutable publication and verified Phase 3 artifacts."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml.cache import CACHE_SCHEMA, cached_stage, file_digest, file_identities, identity
from ml.phase3.config import ASSUMPTION, TAILS

SCORE_KEYS = (
    "image",
    "class",
    "outer_fold",
    "checkpoint_identity",
    "preprocessing_identity",
    "scoring_identity",
    "fit_partition_identity",
    "role",
)


def write_json(path: Path, record: dict) -> None:
    """Atomic publication without replacing any existing destination."""
    if path.exists():
        raise FileExistsError(f"Refuse overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    temporary.rename(path)


def validate_scores(table: pd.DataFrame) -> None:
    if not set((*SCORE_KEYS, "raw_score")) <= set(table) or len(table) == 0:
        raise ValueError("Missing score schema/records")
    if table[list(SCORE_KEYS)].isna().any().any() or table.image.duplicated().any():
        raise ValueError("Missing/duplicate score keys")
    if not table.role.eq("smoke_fit").all() or not table.outer_fold.isin(range(5)).all():
        raise ValueError("Invalid score partition role")
    if not table["class"].isin(TAILS).all():
        raise ValueError("Only declared tail classes have anomaly scores")
    values = table.raw_score.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid raw distance")
    for key in ("checkpoint_identity", "preprocessing_identity", "scoring_identity", "fit_partition_identity"):
        if not table[key].map(lambda item: isinstance(item, str) and len(item) == 64).all():
            raise ValueError(f"Invalid identity: {key}")


def save_scores(path: Path, table: pd.DataFrame) -> None:
    validate_scores(table)
    if path.exists():
        raise FileExistsError(path)
    table.to_csv(path, index=False, float_format="%.17g")


def load_scores(path: Path) -> pd.DataFrame:
    table = pd.read_csv(path, float_precision="round_trip")
    validate_scores(table)
    return table


def cached_artifact(marker: Path, dependencies: dict, outputs: list[Path], build: Callable[[], None]) -> bool:
    """Reuse authoritative cache logic solely inside the separate Phase 3 output root."""
    return cached_stage(marker, {"phase3_schema": 1, "assumption": ASSUMPTION, **dependencies}, outputs, build)


def verify_artifact(directory: Path, stage: str | None = None) -> dict[str, Any]:
    """Reject missing/legacy/corrupt artifacts rather than trust a config-only marker."""
    record = json.loads((directory / ".complete.json").read_text())
    outputs = [directory / name for name in record.get("outputs", [])]
    if (
        record.get("schema") != CACHE_SCHEMA
        or not outputs
        or any(path.parent != directory or not path.is_file() for path in outputs)
        or record.get("identity") != identity(record.get("dependencies", {}))
        or record.get("sha256") != file_identities(outputs)
    ):
        raise ValueError("Unverified/stale artifact")
    report = json.loads((directory / "report.json").read_text())
    if report.get("status") != "PASS" or (stage and report.get("stage") != stage):
        raise ValueError("Wrong/failed prerequisite stage")
    return report


def implementation_identity() -> str:
    return identity({path.name: file_digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))})
