"""Out-of-Distribution (OOD) Dermoscopy Domain Gate.

Rejects non-dermoscopic uploads (e.g., animals, everyday objects, landscapes, screenshots)
before presenting 7-class predictions or persisting cases by measuring cosine similarity
against the HAM10000 DINOv2-LoRA reference manifold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from skin_lesion.inference.visual_rag import VisualRAGIndex, l2_normalize

DEFAULT_OOD_SIMILARITY_THRESHOLD = 0.45


@dataclass(frozen=True)
class OODGateResult:
    """Result of checking whether an uploaded image lies on the dermoscopy embedding manifold."""

    is_in_domain: bool
    top_similarity: float
    mean_top5_similarity: float
    threshold: float
    reason: Optional[str] = None


def check_dermoscopy_domain(
    query_embedding: Optional[np.ndarray],
    rag_index: Optional[VisualRAGIndex],
    threshold: float = DEFAULT_OOD_SIMILARITY_THRESHOLD,
) -> Optional[OODGateResult]:
    """Checks whether ``query_embedding`` is consistent with HAM10000 dermoscopic lesions.

    Returns ``None`` when either the embedding or reference index is unavailable (fail-open
    for environments or mocked tests without the RAG index).
    """
    if query_embedding is None or rag_index is None:
        return None

    vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    if vec.size != rag_index.embed_dim or not np.isfinite(vec).all():
        return None

    normed = l2_normalize(vec)
    sims = rag_index.embeddings @ normed
    if sims.size == 0:
        return None

    k = min(5, int(sims.size))
    top_k = np.partition(sims, -k)[-k:]
    top_sim = float(np.max(top_k))
    mean_top5 = float(np.mean(top_k))

    thresh = float(threshold)
    if top_sim < thresh:
        return OODGateResult(
            is_in_domain=False,
            top_similarity=round(top_sim, 4),
            mean_top5_similarity=round(mean_top5, 4),
            threshold=thresh,
            reason=(
                "Non-dermoscopic or out-of-distribution image detected: this upload does not match "
                f"clinical dermoscopy patterns (reference similarity {top_sim:.0%}, minimum required {thresh:.0%}). "
                "Please upload a close-up dermoscopic skin lesion image."
            ),
        )

    return OODGateResult(
        is_in_domain=True,
        top_similarity=round(top_sim, 4),
        mean_top5_similarity=round(mean_top5, 4),
        threshold=thresh,
        reason=None,
    )
