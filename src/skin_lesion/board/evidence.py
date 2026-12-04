"""Owner-scoped, memory-only analysis evidence retention for board and canvas workflows."""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from skin_lesion.dataclasses import PredictionResult

DEFAULT_TTL_SECONDS = 900
DEFAULT_MAX_ENTRIES = 200
DEFAULT_MAX_BYTES = 256 * 1024 * 1024


@dataclass
class AnalysisEvidence:
    evidence_id: str
    user_id: str
    role: str
    track_id: str
    created: float
    expires_at: float
    result: PredictionResult
    sanitized_image: Image.Image
    model_image: Optional[Image.Image]
    saliency: Any
    saliency_payload: Dict[str, Any]
    embedding: Optional[np.ndarray]
    branch_results: Dict[str, PredictionResult]
    member_breakdown: Optional[Dict[str, Any]]
    frame_id: str
    model_version: str
    config_hash: str
    class_order: tuple
    ai_consent: bool = False
    source_bytes: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)

    def size_bytes(self) -> int:
        total = int(self.source_bytes)
        if self.sanitized_image is not None:
            total += self.sanitized_image.width * self.sanitized_image.height * 4
        if self.model_image is not None:
            total += self.model_image.width * self.model_image.height * 4
        if self.embedding is not None:
            total += int(getattr(self.embedding, "nbytes", 0))
        report = self.saliency
        for attribute in ("primary", "secondary"):
            cmap = getattr(report, attribute, None)
            if cmap is None:
                continue
            for map_name in ("fused_heatmap", "vit_heatmap", "cnn_heatmap", "vit_native_grid", "cnn_native_grid"):
                array = getattr(cmap, map_name, None)
                if array is not None:
                    total += int(getattr(array, "nbytes", 0))
        for payload_name in ("crop_image_url",):
            total += len(str(self.saliency_payload.get(payload_name, "")))
        return total

    def expired(self, now: Optional[float] = None) -> bool:
        return (now if now is not None else time.monotonic()) >= self.expires_at


class AnalysisEvidenceStore:
    """Bounded TTL store; admission failure never affects the analysis response itself."""

    def __init__(
        self,
        *,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int = DEFAULT_MAX_BYTES,
    ):
        self.ttl_seconds = max(1, int(ttl_seconds))
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1, int(max_bytes))
        self._items: Dict[str, AnalysisEvidence] = {}
        self._lock = threading.Lock()

    def put(self, evidence: AnalysisEvidence) -> bool:
        with self._lock:
            self._expire_locked()
            if evidence.evidence_id in self._items:
                return True
            if len(self._items) >= self.max_entries:
                return False
            used = sum(item.size_bytes() for item in self._items.values())
            if used + evidence.size_bytes() > self.max_bytes:
                return False
            self._items[evidence.evidence_id] = evidence
            return True

    def get(self, evidence_id: str, user_id: str) -> Optional[AnalysisEvidence]:
        with self._lock:
            self._expire_locked()
            evidence = self._items.get(evidence_id)
            if evidence is None or evidence.user_id != user_id:
                return None
            return evidence

    def remove(self, evidence_id: str) -> None:
        with self._lock:
            self._items.pop(evidence_id, None)

    def cancel_owner(self, user_id: str) -> None:
        with self._lock:
            for key in [key for key, item in self._items.items() if item.user_id == user_id]:
                self._items.pop(key, None)

    def cleanup(self, now: Optional[float] = None) -> int:
        with self._lock:
            return self._expire_locked(now)

    def _expire_locked(self, now: Optional[float] = None) -> int:
        current = now if now is not None else time.monotonic()
        expired = [key for key, item in self._items.items() if item.expired(current)]
        for key in expired:
            self._items.pop(key, None)
        return len(expired)
