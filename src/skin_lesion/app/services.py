"""Cached application wiring, multi-model track registry, and ensemble inference for Streamlit."""
from __future__ import annotations

from dataclasses import dataclass, replace
import contextlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from skin_lesion.config.manager import ConfigManager
from skin_lesion.dataclasses import PredictionResult, Role
from skin_lesion.inference.decision_policy import DecisionPolicy
from skin_lesion.inference.prediction_service import PredictionEvidence
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.persistence.history import PersistenceServices, build_persistence

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ModelTrack:
    track_id: str
    display_name: str
    short_label: str
    doctor_label: str
    architecture: str
    artifact_dir: str
    config_file: str
    version_tag: str
    is_ensemble: bool = False
    vit_weight: float = 0.50
    cnn_weight: float = 0.50


MODEL_TRACKS: Dict[str, ModelTrack] = {
    "ensemble": ModelTrack(
        track_id="ensemble",
        display_name="ViT + CNN Ensemble · DINOv2-LoRA + ConvNeXt-Tiny (SOTA · 73.3% Acc)",
        short_label="ViT + CNN Ensemble (73.3% Acc · SOTA)",
        doctor_label="Consensus Ensemble · ViT + CNN (Recommended)",
        architecture="0.50 × DINOv2-LoRA (r=8) + 0.50 × ConvNeXt-Tiny Late Fusion",
        artifact_dir="ensemble",
        config_file="configs/config_ensemble.yaml",
        version_tag="0.1.0-ensemble",
        is_ensemble=True,
        vit_weight=0.50,
        cnn_weight=0.50,
    ),
    "lora": ModelTrack(
        track_id="lora",
        display_name="DINOv2-LoRA · ViT-S/14 Fine-Tuned (r=8, α=16 · 70.0% Acc)",
        short_label="DINOv2-LoRA · ViT-S/14 (70.0% Acc)",
        doctor_label="Fast Single-Model · DINOv2-LoRA (ViT-S/14)",
        architecture="dinov2_vits14 + LoRA (r=8, α=16, top-4 blocks)",
        artifact_dir="lora",
        config_file="configs/config_lora.yaml",
        version_tag="0.1.0-lora",
    ),
    "convnext": ModelTrack(
        track_id="convnext",
        display_name="ConvNeXt-Tiny · Modern 7×7 Depthwise CNN (69.3% Acc)",
        short_label="ConvNeXt-Tiny · 7×7 CNN (69.3% Acc)",
        doctor_label="ConvNeXt-Tiny · Convolutional Triage Model",
        architecture="convnext_tiny (7×7 depthwise conv + LayerNorm)",
        artifact_dir="convnext",
        config_file="configs/config_convnext.yaml",
        version_tag="0.1.0-convnext",
    ),
    "baseline": ModelTrack(
        track_id="baseline",
        display_name="DINOv2-S/14 Baseline · Frozen Backbone + Linear Head (65.5% Acc)",
        short_label="DINOv2-S/14 Baseline · Frozen (65.5% Acc)",
        doctor_label="DINOv2-S/14 Baseline (Frozen Backbone Reference)",
        architecture="dinov2_vits14 (frozen backbone + 7-class linear head)",
        artifact_dir="baseline",
        config_file="configs/config.yaml",
        version_tag="0.1.0-baseline",
    ),
}

DOCTOR_TRACK_IDS: List[str] = ["ensemble", "lora"]
REVIEWER_TRACK_IDS: List[str] = ["ensemble", "lora", "convnext", "baseline"]


def get_track(track_id: Optional[str] = None) -> ModelTrack:
    if track_id and track_id in MODEL_TRACKS:
        return MODEL_TRACKS[track_id]
    return MODEL_TRACKS["baseline"]


def get_available_tracks(role: Role = "ml_reviewer") -> List[ModelTrack]:
    order = DOCTOR_TRACK_IDS if role == "doctor" else REVIEWER_TRACK_IDS
    available: List[ModelTrack] = []
    for tid in order:
        track = MODEL_TRACKS[tid]
        if is_track_bundle_available(tid):
            available.append(track)
    if not available:
        return [MODEL_TRACKS[tid] for tid in order]
    return available


def default_track_id_for_role(role: Role = "doctor") -> str:
    tracks = get_available_tracks(role)
    return tracks[0].track_id if tracks else "baseline"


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
    if services.auth_config.get("demo_accounts_enabled", True) and not os.environ.get("DERMAAI_DB_PATH"):
        try:
            from scripts.seed_demo_data import seed_demo_cases_if_empty

            seed_demo_cases_if_empty(services)
        except Exception:
            pass
    return services


def get_history_manager():
    return get_persistence().history


def get_user_repository():
    return get_persistence().users


def get_auth_config() -> dict[str, Any]:
    return dict(get_persistence().auth_config)


def find_bundle(track_id: Optional[str] = None) -> Path | None:
    """Finds the deployment checkpoint for ``track_id`` (or falls back across tracks if omitted)."""
    if track_id and track_id in MODEL_TRACKS:
        track = MODEL_TRACKS[track_id]
        if track.is_ensemble:
            lora_p = find_bundle("lora")
            conv_p = find_bundle("convnext")
            return lora_p if (lora_p and conv_p) else None
        search_dirs = [ROOT / "artifacts" / track.artifact_dir / "bundles"]
    else:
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


def is_track_bundle_available(track_id: str) -> bool:
    track = get_track(track_id)
    if track.is_ensemble:
        return find_bundle("lora") is not None and find_bundle("convnext") is not None
    return find_bundle(track_id) is not None


@st.cache_resource(show_spinner=False)
def _load_bundle_cached(bundle_path: str, mtime_ns: int, size: int, device: str):
    from skin_lesion.model.bundle import load_bundle

    # Signature fields force a reload if a checkpoint is replaced at the same path.
    return load_bundle(bundle_path, device=device)


@dataclass
class EnsembleBundleMetadata:
    """Synthetic bundle descriptor representing the ViT-LoRA + ConvNeXt-Tiny late-fusion ensemble."""

    model_version: str
    config_hash: str
    backbone_name: str
    input_size: int
    class_order: List[str]
    preprocessing_config: Dict[str, Any]
    temperature: float
    global_confidence_threshold: float
    high_risk_thresholds: Dict[str, float]
    metadata: Dict[str, Any]
    use_lora: bool = True
    lora_rank: int = 8
    lora_alpha: float = 16.0
    is_ensemble: bool = True
    vit_weight: float = 0.50
    cnn_weight: float = 0.50


def _build_ensemble_bundle_metadata(vit_bundle: Any, cnn_bundle: Any, track: ModelTrack) -> EnsembleBundleMetadata:
    w_vit, w_cnn = float(track.vit_weight), float(track.cnn_weight)
    blended_high_risk = {
        cls: w_vit * float(vit_bundle.high_risk_thresholds.get(cls, 0.20))
        + w_cnn * float(cnn_bundle.high_risk_thresholds.get(cls, 0.20))
        for cls in ("mel", "bcc", "akiec")
    }
    blended_global = (
        w_vit * float(vit_bundle.global_confidence_threshold)
        + w_cnn * float(cnn_bundle.global_confidence_threshold)
    )
    blended_temp = w_vit * float(vit_bundle.temperature) + w_cnn * float(cnn_bundle.temperature)
    combined_hash = f"ensemble({vit_bundle.config_hash[:12]}+{cnn_bundle.config_hash[:12]})"
    return EnsembleBundleMetadata(
        model_version=track.version_tag,
        config_hash=combined_hash,
        backbone_name="dinov2_vits14_lora+convnext_tiny",
        input_size=int(vit_bundle.input_size),
        class_order=list(vit_bundle.class_order),
        preprocessing_config=dict(vit_bundle.preprocessing_config),
        temperature=blended_temp,
        global_confidence_threshold=blended_global,
        high_risk_thresholds=blended_high_risk,
        metadata={
            "deployment_fold": f"ViT fold {vit_bundle.metadata.get('deployment_fold')} + CNN fold {cnn_bundle.metadata.get('deployment_fold')}",
            "vit_temperature": float(vit_bundle.temperature),
            "cnn_temperature": float(cnn_bundle.temperature),
            "vit_weight": w_vit,
            "cnn_weight": w_cnn,
        },
        vit_weight=w_vit,
        cnn_weight=w_cnn,
    )


def get_model_bundle(bundle_path: str | None = None, track_id: Optional[str] = None):
    if track_id == "ensemble":
        vit_p, cnn_p = find_bundle("lora"), find_bundle("convnext")
        if not vit_p or not cnn_p:
            return None
        vit_b = get_model_bundle(str(vit_p), track_id="lora")
        cnn_b = get_model_bundle(str(cnn_p), track_id="convnext")
        if not vit_b or not cnn_b:
            return None
        return _build_ensemble_bundle_metadata(vit_b, cnn_b, MODEL_TRACKS["ensemble"])

    path = Path(bundle_path) if bundle_path else find_bundle(track_id)
    signature = artifact_signature(path) if path else None
    if signature is None:
        return None
    raw_bundle = _load_bundle_cached(signature[0], signature[1], signature[2], "cpu")
    if track_id and track_id in MODEL_TRACKS:
        track = MODEL_TRACKS[track_id]
        if raw_bundle.model_version != track.version_tag:
            return replace(raw_bundle, model_version=track.version_tag)
    return raw_bundle


class EnsemblePredictionService:
    """Late-fusion soft-voting inference coordinator combining DINOv2-LoRA and ConvNeXt-Tiny live."""

    def __init__(
        self,
        vit_service: Any,
        cnn_service: Any,
        ensemble_bundle: EnsembleBundleMetadata,
    ):
        self.vit_service = vit_service
        self.cnn_service = cnn_service
        self.model_bundle = ensemble_bundle
        self.quality_gate = vit_service.quality_gate
        self.device = vit_service.device
        self.decision_policy = DecisionPolicy()
        self.last_member_breakdown: Optional[Dict[str, Any]] = None
        self.last_embedding: Optional[Any] = None

    @staticmethod
    def _js_divergence(p_dict: Dict[str, float], q_dict: Dict[str, float]) -> float:
        classes = list(p_dict.keys())
        eps = 1e-12
        js = 0.0
        for c in classes:
            p = max(eps, float(p_dict.get(c, 0.0)))
            q = max(eps, float(q_dict.get(c, 0.0)))
            m = 0.5 * (p + q)
            js += 0.5 * p * math.log2(p / m) + 0.5 * q * math.log2(q / m)
        return max(0.0, float(js))

    @contextlib.contextmanager
    def _ensemble_model_lock(self):
        """Acquires both shared constituent-model locks in a stable order."""
        locks = sorted(
            {
                service.model_lock
                for service in (self.vit_service, self.cnn_service)
                if hasattr(service, "model_lock")
            },
            key=id,
        )
        for lock in locks:
            lock.acquire()
        try:
            yield
        finally:
            for lock in reversed(locks):
                lock.release()

    def predict(self, image_input: Any, bypass_quality_gate: bool = False) -> PredictionResult:
        return self.predict_with_evidence(image_input, bypass_quality_gate=bypass_quality_gate).result

    def predict_with_evidence(self, image_input: Any, bypass_quality_gate: bool = False) -> PredictionEvidence:
        with self._ensemble_model_lock():
            vit_ev = self.vit_service.predict_with_evidence(
                image_input, bypass_quality_gate=bypass_quality_gate
            )
            cnn_ev = self.cnn_service.predict_with_evidence(image_input, bypass_quality_gate=True)
            vit_res = vit_ev.result
            cnn_res = cnn_ev.result

            w_vit = float(self.model_bundle.vit_weight)
            w_cnn = float(self.model_bundle.cnn_weight)
            fused_probs: Dict[str, float] = {}
            for cls in self.model_bundle.class_order:
                p_v = float(vit_res.class_probabilities.get(cls, 0.0))
                p_c = float(cnn_res.class_probabilities.get(cls, 0.0))
                fused_probs[cls] = w_vit * p_v + w_cnn * p_c

            js_div = self._js_divergence(vit_res.class_probabilities, cnn_res.class_probabilities)
            breakdown = {
                "vit_track": "DINOv2-LoRA (ViT-S/14, r=8)",
                "cnn_track": "ConvNeXt-Tiny (7×7 Depthwise CNN)",
                "vit_weight": w_vit,
                "cnn_weight": w_cnn,
                "vit_predicted_class": vit_res.predicted_class,
                "vit_confidence": vit_res.confidence,
                "vit_probabilities": dict(vit_res.class_probabilities),
                "cnn_predicted_class": cnn_res.predicted_class,
                "cnn_confidence": cnn_res.confidence,
                "cnn_probabilities": dict(cnn_res.class_probabilities),
                "top1_agreement": vit_res.predicted_class == cnn_res.predicted_class,
                "js_divergence_bits": js_div,
            }
            self.last_member_breakdown = breakdown
            self.last_embedding = vit_ev.embedding

            result = self.decision_policy.apply_decision_logic(
                probs=fused_probs,
                global_thresh=self.model_bundle.global_confidence_threshold,
                risk_thresh=self.model_bundle.high_risk_thresholds,
                class_order=self.model_bundle.class_order,
                model_version=self.model_bundle.model_version,
                config_hash=self.model_bundle.config_hash,
                quality_gate_passed=vit_res.quality_gate_passed,
                blur_score=vit_res.blur_score,
            )

            geometry_matched = (
                vit_ev.preprocessing == cnn_ev.preprocessing
                and vit_ev.model_image is not None
                and cnn_ev.model_image is not None
                and vit_ev.model_image.size == cnn_ev.model_image.size
            )
            frame_id = f"{vit_ev.frame_id}:{cnn_ev.frame_id}"
            return PredictionEvidence(
                result=result,
                sanitized_image=vit_ev.sanitized_image,
                model_image=vit_ev.model_image if geometry_matched else None,
                embedding=vit_ev.embedding,
                branch_results={"vit": vit_res, "cnn": cnn_res},
                member_breakdown=breakdown,
                frame_id=frame_id,
                preprocessing=vit_ev.preprocessing,
                geometry_matched=geometry_matched,
            )


def _build_quality_gate(cfg: Dict[str, Any]) -> QualityGate:
    gate_cfg = cfg["quality_gate"]
    min_width, min_height = gate_cfg.get("min_resolution", [224, 224])
    return QualityGate(
        blur_threshold=gate_cfg.get("blur_threshold", 20.0),
        blur_warning_threshold=gate_cfg.get("blur_warning_threshold", 35.0),
        min_width=min_width,
        min_height=min_height,
        supported_formats=gate_cfg.get("supported_formats", ["JPEG", "PNG"]),
    )


@st.cache_resource(show_spinner="Loading model bundle…")
def _get_prediction_service_cached(
    bundle_path: str,
    mtime_ns: int,
    size: int,
    version_tag: str = "",
):
    from skin_lesion.inference.prediction_service import PredictionService

    cfg = ConfigManager(ROOT / "configs" / "config.yaml").load()
    device = "cuda" if _cuda_available() else "cpu"
    raw_bundle = _load_bundle_cached(bundle_path, mtime_ns, size, "cpu")
    bundle = (
        replace(raw_bundle, model_version=version_tag)
        if (version_tag and raw_bundle.model_version != version_tag)
        else raw_bundle
    )
    gate = _build_quality_gate(cfg)
    service = PredictionService(bundle, quality_gate=gate, device=device)
    get_history_manager().register_model_bundle(bundle, bundle_path)
    return service


def get_prediction_service(bundle_path: str | None = None, track_id: Optional[str] = None):
    if track_id == "ensemble":
        vit_path = find_bundle("lora")
        cnn_path = find_bundle("convnext")
        if vit_path is None or cnn_path is None:
            raise FileNotFoundError("ViT-LoRA and ConvNeXt-Tiny bundles are required for ensemble inference.")
        vit_srv = get_prediction_service(str(vit_path), track_id="lora")
        cnn_srv = get_prediction_service(str(cnn_path), track_id="convnext")
        ens_bundle = _build_ensemble_bundle_metadata(
            vit_srv.model_bundle,
            cnn_srv.model_bundle,
            MODEL_TRACKS["ensemble"],
        )
        get_history_manager().register_model_bundle(ens_bundle, f"{vit_path.name}+{cnn_path.name}")
        return EnsemblePredictionService(vit_srv, cnn_srv, ens_bundle)

    resolved_path = Path(bundle_path) if bundle_path else find_bundle(track_id)
    if resolved_path is None:
        raise FileNotFoundError(f"Model bundle not found for track {track_id!r}")
    signature = artifact_signature(resolved_path)
    if signature is None:
        raise FileNotFoundError(f"Model bundle not found: {resolved_path}")
    version_tag = MODEL_TRACKS[track_id].version_tag if (track_id and track_id in MODEL_TRACKS) else ""
    return _get_prediction_service_cached(*signature, version_tag=version_tag)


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


def evaluation_report_path(track_id: Optional[str] = None) -> Path:
    track = get_track(track_id)
    candidate = ROOT / "artifacts" / track.artifact_dir / "reports" / "oof_evaluation.json"
    if candidate.is_file():
        return candidate
    fallback = ROOT / "artifacts" / "baseline" / "reports" / "oof_evaluation.json"
    if fallback.is_file():
        return fallback
    return ROOT / "artifacts" / "reports" / "oof_evaluation.json"


def load_evaluation_report(track_id: Optional[str] = None) -> dict[str, Any] | None:
    track = get_track(track_id)
    candidates = [
        ROOT / "artifacts" / track.artifact_dir / "reports" / "oof_evaluation.json",
        ROOT / "artifacts" / "baseline" / "reports" / "oof_evaluation.json",
        ROOT / "artifacts" / "reports" / "oof_evaluation.json",
    ]
    for candidate in candidates:
        result = load_json_artifact(candidate)
        if result is not None:
            return result
    return None


def load_all_track_evaluations() -> Dict[str, dict[str, Any]]:
    """Loads OOF evaluation reports for all 4 tracks (Baseline, ConvNeXt, LoRA, Ensemble)."""
    reports: Dict[str, dict[str, Any]] = {}
    for tid, track in MODEL_TRACKS.items():
        path = ROOT / "artifacts" / track.artifact_dir / "reports" / "oof_evaluation.json"
        rep = load_json_artifact(path)
        if rep is not None:
            reports[tid] = rep
    return reports


def load_cv_summary(track_id: Optional[str] = None) -> dict[str, Any] | None:
    track = get_track(track_id)
    if track.is_ensemble:
        # Ensemble fuses 5-fold LoRA and 5-fold ConvNeXt OOF predictions
        lora_cv = load_json_artifact(ROOT / "artifacts" / "lora" / "reports" / "cv_summary.json") or {}
        return {
            "oof_run_scope": "5-fold ViT-LoRA + 5-fold ConvNeXt-Tiny late fusion",
            "n_folds_executed": lora_cv.get("n_folds_executed", 5),
            "deployed_fold_idx": "ensemble (ViT + CNN)",
        }
    candidates = [
        ROOT / "artifacts" / track.artifact_dir / "reports" / "cv_summary.json",
        ROOT / "artifacts" / "baseline" / "reports" / "cv_summary.json",
        ROOT / "artifacts" / "reports" / "cv_summary.json",
    ]
    for candidate in candidates:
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


def load_model_card(track_id: Optional[str] = None) -> str | None:
    track = get_track(track_id)
    candidates = [
        ROOT / "artifacts" / track.artifact_dir / "model_cards" / "model_card.md",
        ROOT / "artifacts" / "baseline" / "model_cards" / "model_card.md",
        ROOT / "artifacts" / "model_cards" / "model_card.md",
    ]
    for candidate in candidates:
        signature = artifact_signature(candidate)
        if signature:
            text = _read_text_artifact(*signature)
            if text:
                return text
    return None


@st.cache_resource(show_spinner=False)
def _load_visual_rag_cached(path: str, mtime_ns: int, size: int):
    from skin_lesion.inference.visual_rag import VisualRAGIndex

    cfg = ConfigManager(ROOT / "configs" / "config.yaml").load()
    img_dirs = [ROOT / d for d in cfg["data"]["image_dirs"]]
    return VisualRAGIndex.load(path, image_dirs=img_dirs)


def get_visual_rag_index():
    """Returns the cached VisualRAGIndex if artifacts/rag/ham10000_rag_index.npz exists."""
    rag_path = ROOT / "artifacts" / "rag" / "ham10000_rag_index.npz"
    sig = artifact_signature(rag_path)
    if sig is None:
        return None
    try:
        return _load_visual_rag_cached(*sig)
    except Exception:
        return None


def extract_dinov2_query_embedding(image: Any, active_service: Any = None, embedding: Any = None):
    """Returns a 384-d DINOv2 query vector from supplied evidence, ``last_embedding``, or a cached fallback service."""
    emb = embedding if embedding is not None else getattr(active_service, "last_embedding", None)
    if emb is not None and len(emb) == 384:
        return emb
    for fallback_track in ("lora", "baseline"):
        if is_track_bundle_available(fallback_track):
            try:
                srv = get_prediction_service(track_id=fallback_track)
                srv.predict(image, bypass_quality_gate=True)
                emb = getattr(srv, "last_embedding", None)
                if emb is not None and len(emb) == 384:
                    return emb
            except Exception:
                continue
    return None


def resolve_track_id_for_model_version(model_version: Optional[str] = None) -> str:
    """Maps a persisted model_version string back to a configured track_id."""
    if model_version:
        mv = model_version.lower()
        for tid, track in MODEL_TRACKS.items():
            if mv == track.version_tag.lower() or tid in mv:
                if is_track_bundle_available(tid):
                    return tid
    for fallback in ("ensemble", "lora", "convnext", "baseline"):
        if is_track_bundle_available(fallback):
            return fallback
    return "baseline"


def compute_case_saliency_report(
    image: Any,
    result: PredictionResult,
    active_service: Any = None,
    model_version: Optional[str] = None,
):
    """Computes a SaliencyReport for ``image`` using ``active_service`` or the track matching ``model_version``."""
    from skin_lesion.inference.saliency import generate_saliency_report

    if image is None or result is None:
        return None
    srv = active_service
    if srv is None:
        tid = resolve_track_id_for_model_version(model_version or getattr(result, "model_version", None))
        if not is_track_bundle_available(tid):
            return None
        try:
            srv = get_prediction_service(track_id=tid)
        except Exception:
            return None
    return generate_saliency_report(
        service=srv,
        sanitized_image=image,
        predicted_class=result.predicted_class,
        class_probabilities=dict(result.class_probabilities),
        risk_flags=list(result.risk_flags),
    )
