"""Visual RAG (Reference Atlas & Nearest-Neighbor Retrieval) over L2-normalized DINOv2 embeddings.

Enforces three domain invariants:
1. L2-normalized cosine similarity retrieval (inner product on unit hypersphere).
2. Strict ``lesion_id`` deduplication so multiple serial photos of the same lesion never flood Top-K.
3. Counterfactual / contrastive neighbor lookup (nearest neighbor from a competing class) + OOD density gating.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image

HIGH_RISK_CLASSES = ("mel", "bcc", "akiec")

DX_TYPE_LABELS: Dict[str, str] = {
    "histo": "Histopathology confirmed",
    "follow_up": "1.5-year follow-up confirmed",
    "consensus": "Expert dermatologist consensus",
    "confocal": "Reflectance confocal microscopy",
}


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalizes 1D or 2D float arrays to unit L2 norm along the last axis."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


@dataclass
class RAGNeighbor:
    """A single retrieved reference lesion from the HAM10000 embedding index."""

    rank: int
    image_id: str
    lesion_id: str
    dx: str
    cosine_similarity: float
    l2_distance: float
    dx_type: str = "histo"
    age: Optional[float] = None
    sex: str = "unknown"
    localization: str = "unknown"
    oof_predicted_class: Optional[str] = None
    oof_confidence: Optional[float] = None
    oof_fold: Optional[int] = None

    @property
    def dx_type_label(self) -> str:
        return DX_TYPE_LABELS.get(str(self.dx_type).lower(), str(self.dx_type))

    @property
    def oof_correct(self) -> Optional[bool]:
        if not self.oof_predicted_class:
            return None
        return self.oof_predicted_class == self.dx

    @property
    def similarity_tier(self) -> str:
        if self.cosine_similarity >= 0.82:
            return "High visual match"
        if self.cosine_similarity >= 0.68:
            return "Moderate visual match"
        return "Low visual match"


@dataclass
class RAGQueryResult:
    """Structured result of a Visual RAG query including Top-K neighbors, consensus, and counterfactual."""

    neighbors: List[RAGNeighbor]
    predicted_class: str
    top_similarity: float
    mean_similarity: float
    agreement_count: int
    agreement_ratio: float
    weighted_class_votes: Dict[str, float] = field(default_factory=dict)
    has_high_risk_neighbor: bool = False
    high_risk_neighbor_classes: List[str] = field(default_factory=list)
    is_ood_low_density: bool = False
    counterfactual_neighbor: Optional[RAGNeighbor] = None
    counterfactual_target_class: Optional[str] = None


class VisualRAGIndex:
    """In-memory L2-normalized embedding index with lesion-level deduplication and OOF provenance."""

    def __init__(
        self,
        embeddings: np.ndarray,
        image_ids: Sequence[str],
        lesion_ids: Sequence[str],
        dx: Sequence[str],
        dx_type: Optional[Sequence[str]] = None,
        age: Optional[Sequence[float]] = None,
        sex: Optional[Sequence[str]] = None,
        localization: Optional[Sequence[str]] = None,
        oof_predicted_class: Optional[Sequence[str]] = None,
        oof_confidence: Optional[Sequence[float]] = None,
        oof_fold: Optional[Sequence[int]] = None,
        backbone_id: str = "dinov2_vits14_lora",
        image_dirs: Optional[Sequence[Union[str, Path]]] = None,
        ood_similarity_floor: float = 0.55,
    ):
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] == 0:
            raise ValueError(f"embeddings must be a non-empty 2D array [N, D], got shape {emb.shape}")
        n = emb.shape[0]
        if len(image_ids) != n or len(lesion_ids) != n or len(dx) != n:
            raise ValueError("image_ids, lesion_ids, and dx must match embeddings row count N.")

        self.embeddings = l2_normalize(emb)
        self.num_records, self.embed_dim = self.embeddings.shape
        self.image_ids = np.asarray([str(x) for x in image_ids])
        self.lesion_ids = np.asarray([str(x) for x in lesion_ids])
        self.dx = np.asarray([str(x) for x in dx])
        self.dx_type = np.asarray([str(x) for x in (dx_type if dx_type is not None else ["histo"] * n)])
        self.age = np.asarray(
            [float(x) if (x is not None and not math.isnan(float(x))) else np.nan for x in (age if age is not None else [np.nan] * n)],
            dtype=np.float32,
        )
        self.sex = np.asarray([str(x) for x in (sex if sex is not None else ["unknown"] * n)])
        self.localization = np.asarray(
            [str(x) for x in (localization if localization is not None else ["unknown"] * n)]
        )
        self.oof_predicted_class = np.asarray(
            [str(x) if x is not None else "" for x in (oof_predicted_class if oof_predicted_class is not None else [""] * n)]
        )
        self.oof_confidence = np.asarray(
            [float(x) if (x is not None and not math.isnan(float(x))) else np.nan for x in (oof_confidence if oof_confidence is not None else [np.nan] * n)],
            dtype=np.float32,
        )
        self.oof_fold = np.asarray(
            [int(x) if (x is not None and int(x) >= 0) else -1 for x in (oof_fold if oof_fold is not None else [-1] * n)],
            dtype=np.int32,
        )
        self.backbone_id = str(backbone_id)
        self.image_dirs = [Path(p) for p in (image_dirs or [])]
        self.ood_similarity_floor = float(ood_similarity_floor)

    # ------------------------------------------------------------------ serialization
    def save(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            embeddings=self.embeddings,
            image_ids=self.image_ids,
            lesion_ids=self.lesion_ids,
            dx=self.dx,
            dx_type=self.dx_type,
            age=self.age,
            sex=self.sex,
            localization=self.localization,
            oof_predicted_class=self.oof_predicted_class,
            oof_confidence=self.oof_confidence,
            oof_fold=self.oof_fold,
            backbone_id=np.asarray([self.backbone_id]),
        )
        return target

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        image_dirs: Optional[Sequence[Union[str, Path]]] = None,
    ) -> "VisualRAGIndex":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Visual RAG index not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            backbone_arr = data["backbone_id"] if "backbone_id" in data else np.asarray(["dinov2_vits14_lora"])
            return cls(
                embeddings=data["embeddings"],
                image_ids=data["image_ids"].tolist(),
                lesion_ids=data["lesion_ids"].tolist(),
                dx=data["dx"].tolist(),
                dx_type=data["dx_type"].tolist() if "dx_type" in data else None,
                age=data["age"].tolist() if "age" in data else None,
                sex=data["sex"].tolist() if "sex" in data else None,
                localization=data["localization"].tolist() if "localization" in data else None,
                oof_predicted_class=data["oof_predicted_class"].tolist() if "oof_predicted_class" in data else None,
                oof_confidence=data["oof_confidence"].tolist() if "oof_confidence" in data else None,
                oof_fold=data["oof_fold"].tolist() if "oof_fold" in data else None,
                backbone_id=str(backbone_arr[0]),
                image_dirs=image_dirs,
            )

    # ------------------------------------------------------------------ image lookup
    def resolve_image_path(self, image_id: str) -> Optional[Path]:
        for d in self.image_dirs:
            for ext in (".jpg", ".jpeg", ".png"):
                candidate = d / f"{image_id}{ext}"
                if candidate.is_file():
                    return candidate
        return None

    def load_neighbor_image(self, image_id: str) -> Optional[Image.Image]:
        path = self.resolve_image_path(image_id)
        if path is None:
            return None
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except Exception:
            return None

    # ------------------------------------------------------------------ neighbor construction
    def _build_neighbor(self, idx: int, rank: int, sim: float) -> RAGNeighbor:
        clamped_sim = max(-1.0, min(1.0, float(sim)))
        # For unit vectors u, v: ||u - v||_2 = sqrt(max(0, 2 - 2 * cos(u, v)))
        l2_dist = math.sqrt(max(0.0, 2.0 - 2.0 * clamped_sim))
        age_val = float(self.age[idx])
        oof_conf = float(self.oof_confidence[idx])
        oof_fold_val = int(self.oof_fold[idx])
        oof_pred = str(self.oof_predicted_class[idx]) or None
        return RAGNeighbor(
            rank=rank,
            image_id=str(self.image_ids[idx]),
            lesion_id=str(self.lesion_ids[idx]),
            dx=str(self.dx[idx]),
            cosine_similarity=clamped_sim,
            l2_distance=l2_dist,
            dx_type=str(self.dx_type[idx]),
            age=None if math.isnan(age_val) else age_val,
            sex=str(self.sex[idx]),
            localization=str(self.localization[idx]),
            oof_predicted_class=oof_pred,
            oof_confidence=None if math.isnan(oof_conf) else oof_conf,
            oof_fold=None if oof_fold_val < 0 else oof_fold_val,
        )

    # ------------------------------------------------------------------ retrieval
    def query(
        self,
        query_embedding: np.ndarray,
        predicted_class: str = "",
        class_probabilities: Optional[Dict[str, float]] = None,
        k: int = 3,
        class_filter: Optional[str] = None,
        deduplicate_lesions: bool = True,
        exclude_exact_self_match: bool = False,
    ) -> RAGQueryResult:
        """Finds Top-K lesion-deduplicated neighbors and the closest counterfactual neighbor."""
        if k <= 0:
            raise ValueError("k must be positive.")
        q = np.asarray(query_embedding, dtype=np.float32).flatten()
        if q.shape[0] != self.embed_dim:
            raise ValueError(f"Query embedding dim {q.shape[0]} does not match index dim {self.embed_dim}.")
        q_norm = l2_normalize(q)

        similarities = self.embeddings @ q_norm
        sorted_indices = np.argsort(-similarities)

        neighbors: List[RAGNeighbor] = []
        seen_lesions: set[str] = set()

        for idx_raw in sorted_indices:
            idx = int(idx_raw)
            sim = float(similarities[idx])
            if exclude_exact_self_match and sim >= 0.9998:
                continue
            if class_filter and str(self.dx[idx]) != class_filter:
                continue
            lid = str(self.lesion_ids[idx])
            if deduplicate_lesions and lid in seen_lesions:
                continue
            seen_lesions.add(lid)
            neighbors.append(self._build_neighbor(idx, rank=len(neighbors) + 1, sim=sim))
            if len(neighbors) >= k:
                break

        if not neighbors:
            return RAGQueryResult(
                neighbors=[],
                predicted_class=predicted_class,
                top_similarity=0.0,
                mean_similarity=0.0,
                agreement_count=0,
                agreement_ratio=0.0,
                is_ood_low_density=True,
            )

        top_sim = neighbors[0].cosine_similarity
        mean_sim = float(np.mean([n.cosine_similarity for n in neighbors]))
        agree_count = sum(1 for n in neighbors if n.dx == predicted_class) if predicted_class else 0
        agree_ratio = (agree_count / len(neighbors)) if predicted_class else 0.0

        # Similarity-weighted class voting across retrieved neighbors
        vote_weights: Dict[str, float] = {}
        total_w = 0.0
        for n in neighbors:
            w = max(0.0, n.cosine_similarity)
            vote_weights[n.dx] = vote_weights.get(n.dx, 0.0) + w
            total_w += w
        if total_w > 0:
            vote_weights = {
                cls: val / total_w
                for cls, val in sorted(vote_weights.items(), key=lambda kv: kv[1], reverse=True)
            }

        hr_classes = sorted({n.dx for n in neighbors if n.dx in HIGH_RISK_CLASSES})

        # Counterfactual lookup: closest neighbor from the top competing class (or highest-prob high-risk class)
        cf_target: Optional[str] = None
        if class_probabilities and predicted_class:
            competing = [
                cls
                for cls, _ in sorted(class_probabilities.items(), key=lambda kv: float(kv[1]), reverse=True)
                if cls != predicted_class
            ]
            if competing:
                cf_target = competing[0]
        elif predicted_class:
            cf_target = "mel" if predicted_class != "mel" else "nv"

        cf_neighbor: Optional[RAGNeighbor] = None
        for idx_raw in sorted_indices:
            idx = int(idx_raw)
            cls_name = str(self.dx[idx])
            if predicted_class and cls_name == predicted_class:
                continue
            if cf_target and cls_name != cf_target:
                continue
            cf_neighbor = self._build_neighbor(idx, rank=1, sim=float(similarities[idx]))
            break

        return RAGQueryResult(
            neighbors=neighbors,
            predicted_class=predicted_class,
            top_similarity=top_sim,
            mean_similarity=mean_sim,
            agreement_count=agree_count,
            agreement_ratio=agree_ratio,
            weighted_class_votes=vote_weights,
            has_high_risk_neighbor=bool(hr_classes),
            high_risk_neighbor_classes=hr_classes,
            is_ood_low_density=bool(top_sim < self.ood_similarity_floor),
            counterfactual_neighbor=cf_neighbor,
            counterfactual_target_class=cf_target,
        )
