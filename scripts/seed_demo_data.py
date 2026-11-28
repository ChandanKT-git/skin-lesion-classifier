"""Idempotently seeds realistic demo cases, clinical notes, and ML reviews for Demo Doctor & Demo ML Reviewer."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from PIL import Image

from skin_lesion.config.manager import ConfigManager
from skin_lesion.dataclasses import PredictionResult
from skin_lesion.persistence.history import PersistenceServices, build_persistence

ROOT = Path(__file__).resolve().parents[1]

DEMO_CASE_SPECS: List[Dict[str, object]] = [
    {
        "dx": "mel",
        "model_version": "0.1.0-ensemble",
        "backbone_id": "dinov2_vits14_lora+convnext_tiny",
        "config_hash": "ensemble(lora_r8+convnext_tiny)",
        "predicted_class": "mel",
        "confidence": 0.784,
        "inconclusive": False,
        "risk_flags": ["mel"],
        "probabilities": {
            "mel": 0.784,
            "nv": 0.121,
            "bkl": 0.042,
            "bcc": 0.023,
            "akiec": 0.015,
            "df": 0.008,
            "vasc": 0.007,
        },
        "blur_score": 68.4,
        "latency_s": 0.412,
        "clinical_note": (
            "58yo male, posterior right shoulder. Asymmetric hyperpigmented macule (8mm) with irregular "
            "peripheral streaks and blue-white veil on polarized dermoscopy. Excisional biopsy scheduled."
        ),
        "ml_review": {
            "review_status": "confirmed",
            "reviewer_label": "mel",
            "failure_mode_tags": [],
            "failure_mode_notes": (
                "Both ViT-LoRA and ConvNeXt-Tiny branches agreed on melanoma (p_mel=0.784 > tau_mel). "
                "Visual RAG Top-3 neighbors are histopathology-confirmed superficial spreading melanomas."
            ),
        },
    },
    {
        "dx": "mel",
        "model_version": "0.1.0-lora",
        "backbone_id": "dinov2_vits14",
        "config_hash": "lora_r8_alpha16_sha256",
        "predicted_class": "nv",
        "confidence": 0.521,
        "inconclusive": False,
        "risk_flags": ["mel"],
        "probabilities": {
            "nv": 0.521,
            "mel": 0.289,
            "bkl": 0.094,
            "bcc": 0.038,
            "akiec": 0.026,
            "df": 0.018,
            "vasc": 0.014,
        },
        "blur_score": 29.8,
        "latency_s": 0.285,
        "clinical_note": (
            "44yo female, upper back. Borderline-focus scan due to fine terminal hairs; independent "
            "melanoma high-risk flag triggered despite nevus ranking first. Referring for short-term digital monitoring."
        ),
        "ml_review": {
            "review_status": "disagree",
            "reviewer_label": "mel",
            "failure_mode_tags": ["mel_nv_confusion", "hair_occlusion", "borderline_focus"],
            "failure_mode_notes": (
                "Classic mel-vs-nv boundary case with hair artifact. Independent high-risk threshold "
                "caught melanoma at p=28.9% even though top-1 rank was nv."
            ),
        },
    },
    {
        "dx": "bcc",
        "model_version": "0.1.0-ensemble",
        "backbone_id": "dinov2_vits14_lora+convnext_tiny",
        "config_hash": "ensemble(lora_r8+convnext_tiny)",
        "predicted_class": "bcc",
        "confidence": 0.842,
        "inconclusive": False,
        "risk_flags": ["bcc"],
        "probabilities": {
            "bcc": 0.842,
            "akiec": 0.068,
            "bkl": 0.039,
            "mel": 0.021,
            "nv": 0.014,
            "vasc": 0.009,
            "df": 0.007,
        },
        "blur_score": 81.2,
        "latency_s": 0.394,
        "clinical_note": (
            "71yo male, left nasal alar crease. Pearly translucent nodule with arborizing telangiectasias "
            "and focal ulceration. Shave biopsy ordered to rule out nodular BCC."
        ),
        "ml_review": None,  # Left unreviewed so the Review Queue has an immediate high-risk unreviewed item
    },
    {
        "dx": "akiec",
        "model_version": "0.1.0-convnext",
        "backbone_id": "convnext_tiny",
        "config_hash": "convnext_tiny_stage3_sha256",
        "predicted_class": "akiec",
        "confidence": 0.318,
        "inconclusive": True,
        "risk_flags": ["akiec"],
        "probabilities": {
            "akiec": 0.318,
            "bkl": 0.274,
            "bcc": 0.178,
            "mel": 0.095,
            "nv": 0.072,
            "df": 0.038,
            "vasc": 0.025,
        },
        "blur_score": 26.4,
        "latency_s": 0.241,
        "clinical_note": (
            "67yo male, sun-exposed scalp. Erythematous hyperkeratotic plaque with surface scale; "
            "model flagged inconclusive with AKIEC risk alert."
        ),
        "ml_review": {
            "review_status": "uncertain",
            "reviewer_label": "indeterminate",
            "failure_mode_tags": ["low_contrast_lesion", "borderline_focus"],
            "failure_mode_notes": (
                "Hyperkeratotic surface scale reduces contrast between AKIEC and solar lentigo/BKL. "
                "Global confidence gate properly triggered inconclusive referral."
            ),
        },
    },
    {
        "dx": "nv",
        "model_version": "0.1.0-ensemble",
        "backbone_id": "dinov2_vits14_lora+convnext_tiny",
        "config_hash": "ensemble(lora_r8+convnext_tiny)",
        "predicted_class": "nv",
        "confidence": 0.934,
        "inconclusive": False,
        "risk_flags": [],
        "probabilities": {
            "nv": 0.934,
            "bkl": 0.028,
            "mel": 0.016,
            "df": 0.011,
            "bcc": 0.005,
            "akiec": 0.003,
            "vasc": 0.003,
        },
        "blur_score": 94.7,
        "latency_s": 0.378,
        "clinical_note": (
            "29yo female, left forearm. Symmetric reticular pigment network with uniform light-brown "
            "globules, stable over 2 years. Routine annual follow-up."
        ),
        "ml_review": None,  # Left unreviewed for reviewer queue testing
    },
]


def _pick_ham10000_images_by_dx() -> Dict[str, Image.Image]:
    """Loads one real HAM10000 image per class from the Visual RAG index (or creates a fallback image)."""
    from skin_lesion.app.services import get_visual_rag_index

    images: Dict[str, Image.Image] = {}
    rag_idx = get_visual_rag_index()
    if rag_idx is not None:
        used_ids = set()
        for spec in DEMO_CASE_SPECS:
            dx = str(spec["dx"])
            key = f"{dx}_{len([k for k in images if k.startswith(dx)])}"
            for i in range(len(rag_idx.image_ids)):
                img_id = str(rag_idx.image_ids[i])
                if str(rag_idx.dx[i]) == dx and img_id not in used_ids:
                    pil_img = rag_idx.load_neighbor_image(img_id)
                    if pil_img is not None:
                        used_ids.add(img_id)
                        images[key] = pil_img
                        break
    return images


def seed_demo_cases_if_empty(services: PersistenceServices) -> int:
    """Seeds 5 realistic clinical cases for Demo Doctor & Demo ML Reviewer if the DB has 0 predictions."""
    if services.history.repository.count_predictions() > 0:
        return 0

    demos = services.users.ensure_demo_users()
    doctor = demos["doctor"]
    reviewer = demos["ml_reviewer"]

    sample_images = _pick_ham10000_images_by_dx()
    dx_counters: Dict[str, int] = {}
    seeded = 0

    for spec in DEMO_CASE_SPECS:
        dx = str(spec["dx"])
        idx = dx_counters.get(dx, 0)
        dx_counters[dx] = idx + 1
        img = sample_images.get(f"{dx}_{idx}") or Image.new("RGB", (256, 256), color=(140, 105, 95))

        services.history.repository.register_model_version({
            "model_version": str(spec["model_version"]),
            "backbone_id": str(spec["backbone_id"]),
            "config_hash": str(spec["config_hash"]),
            "bundle_path": f"artifacts/{spec['model_version']}/model_bundle.pth",
            "temperature": 1.21,
        })

        pred = PredictionResult(
            predicted_class=str(spec["predicted_class"]),
            confidence=float(spec["confidence"]),
            class_probabilities=dict(spec["probabilities"]),  # type: ignore[arg-type]
            is_inconclusive=bool(spec["inconclusive"]),
            risk_flags=list(spec["risk_flags"]),  # type: ignore[arg-type]
            model_version=str(spec["model_version"]),
            config_hash=str(spec["config_hash"]),
            quality_gate_passed=True,
            blur_score=float(spec["blur_score"]),
        )
        record = services.history.save_prediction(
            pred,
            img,
            consent_given=True,
            actor=doctor,
            latency_s=float(spec["latency_s"]),
            clinical_note=str(spec["clinical_note"]),
        )
        if record is not None:
            seeded += 1
            ml_rev = spec.get("ml_review")
            if isinstance(ml_rev, dict):
                services.history.submit_review(
                    actor=reviewer,
                    prediction_id=record.prediction_id,
                    review_status=str(ml_rev["review_status"]),
                    reviewer_label=str(ml_rev["reviewer_label"]),
                    failure_mode_tags=list(ml_rev.get("failure_mode_tags") or []),
                    failure_mode_notes=str(ml_rev.get("failure_mode_notes") or ""),
                )
    return seeded


def main() -> None:
    cfg = ConfigManager(ROOT / "configs" / "config.yaml").load()
    services = build_persistence(cfg["persistence"], cfg.get("auth"), ROOT)
    try:
        n = seed_demo_cases_if_empty(services)
        total = services.history.repository.count_predictions()
        print(f"Demo database seed complete: {n} new case(s) inserted ({total} total in database).")
    finally:
        services.db.close()


if __name__ == "__main__":
    main()
