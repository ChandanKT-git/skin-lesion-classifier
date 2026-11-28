"""Cached application wiring for the Streamlit presentation layer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import streamlit as st

from skin_lesion.config.manager import ConfigManager
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.persistence.history import PersistenceServices, build_persistence

ROOT = Path(__file__).resolve().parents[3]


def artifact_signature(path: Path) -> tuple[str, int, int] | None:
    """Cheap cache key that changes when an artifact is replaced or edited."""
    try:
        stat = path.stat()
        return str(path.resolve()), stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


@st.cache_resource(show_spinner="Initializing privacy, authentication, and retention services…")
def get_persistence() -> PersistenceServices:
    cfg = ConfigManager(ROOT / "configs" / "config.yaml").load()
    services = build_persistence(cfg["persistence"], cfg.get("auth"), ROOT)
    services.history.run_retention_cleanup()
    services.users.purge_expired_sessions()
    return services


def get_history_manager():
    return get_persistence().history


def get_user_repository():
    return get_persistence().users


def get_auth_config() -> dict[str, Any]:
    return dict(get_persistence().auth_config)


def find_bundle() -> Path | None:
    search_dirs = [
        ROOT / "artifacts" / "baseline" / "bundles",
        ROOT / "artifacts" / "bundles",
        ROOT / "artifacts" / "lora" / "bundles",
        ROOT / "artifacts" / "convnext" / "bundles",
    ]
    for d in search_dirs:
        configured = d / "deployed_model.pt"
        if configured.is_file():
            return configured
        if d.is_dir():
            candidates = sorted(d.glob("*.pt")) + sorted(d.glob("*.pth"))
            if candidates:
                return candidates[0]
    return None


@st.cache_resource(show_spinner=False)
def _load_bundle_cached(bundle_path: str, mtime_ns: int, size: int, device: str):
    from skin_lesion.model.bundle import load_bundle

    # Signature fields force a reload if a checkpoint is replaced at the same path.
    return load_bundle(bundle_path, device=device)


def get_model_bundle(bundle_path: str | None = None):
    path = Path(bundle_path) if bundle_path else find_bundle()
    signature = artifact_signature(path) if path else None
    if signature is None:
        return None
    return _load_bundle_cached(signature[0], signature[1], signature[2], "cpu")


@st.cache_resource(show_spinner="Loading DINOv2 model bundle…")
def _get_prediction_service_cached(bundle_path: str, mtime_ns: int, size: int):
    from skin_lesion.inference.prediction_service import PredictionService

    cfg = ConfigManager(ROOT / "configs" / "config.yaml").load()
    device = "cuda" if _cuda_available() else "cpu"
    # Keep one CPU copy of bundle metadata/weights; PredictionService moves its model
    # to the selected device after construction.
    bundle = _load_bundle_cached(bundle_path, mtime_ns, size, "cpu")
    gate_cfg = cfg["quality_gate"]
    min_width, min_height = gate_cfg.get("min_resolution", [224, 224])
    gate = QualityGate(
        blur_threshold=gate_cfg.get("blur_threshold", 20.0),
        blur_warning_threshold=gate_cfg.get("blur_warning_threshold", 35.0),
        min_width=min_width,
        min_height=min_height,
        supported_formats=gate_cfg.get("supported_formats", ["JPEG", "PNG"]),
    )
    service = PredictionService(bundle, quality_gate=gate, device=device)
    get_history_manager().register_model_bundle(bundle, bundle_path)
    return service


def get_prediction_service(bundle_path: str):
    signature = artifact_signature(Path(bundle_path))
    if signature is None:
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
    return _get_prediction_service_cached(*signature)


def _cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


@st.cache_data(show_spinner=False)
def _read_json_artifact(path: str, mtime_ns: int, size: int) -> dict[str, Any] | None:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def load_json_artifact(path: Path) -> dict[str, Any] | None:
    signature = artifact_signature(path)
    return _read_json_artifact(*signature) if signature else None


def load_evaluation_report() -> dict[str, Any] | None:
    for candidate in [
        ROOT / "artifacts" / "baseline" / "reports" / "oof_evaluation.json",
        ROOT / "artifacts" / "reports" / "oof_evaluation.json",
    ]:
        result = load_json_artifact(candidate)
        if result is not None:
            return result
    return None


def load_cv_summary() -> dict[str, Any] | None:
    for candidate in [
        ROOT / "artifacts" / "baseline" / "reports" / "cv_summary.json",
        ROOT / "artifacts" / "reports" / "cv_summary.json",
    ]:
        result = load_json_artifact(candidate)
        if result is not None:
            return result
    return None


@st.cache_data(show_spinner=False)
def _read_text_artifact(path: str, mtime_ns: int, size: int) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def load_model_card() -> str | None:
    for candidate in [
        ROOT / "artifacts" / "baseline" / "model_cards" / "model_card.md",
        ROOT / "artifacts" / "model_cards" / "model_card.md",
    ]:
        signature = artifact_signature(candidate)
        if signature:
            text = _read_text_artifact(*signature)
            if text:
                return text
    return None
