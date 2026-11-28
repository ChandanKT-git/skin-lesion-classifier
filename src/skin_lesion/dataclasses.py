from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

Role = Literal["doctor", "ml_reviewer"]
VALID_ROLES: Tuple[Role, ...] = ("doctor", "ml_reviewer")


@dataclass(frozen=True)
class UserRecord:
    """Safe, password-hash-free representation of a registered or demo user."""

    user_id: str
    username: str
    role: Role
    display_name: Optional[str] = None
    is_demo: bool = False
    created_at: Optional[datetime] = None
    last_login_at: Optional[datetime] = None


@dataclass
class CaseReview:
    """An append-only clinical note (doctor) or model audit review (ml_reviewer)."""

    review_id: int
    prediction_id: str
    author_user_id: str
    author_role: Role
    review_kind: Literal["clinical_note", "ml_review"]
    created_at: datetime
    author_username: Optional[str] = None
    clinical_notes: Optional[str] = None
    review_status: Optional[str] = None
    reviewer_label: Optional[str] = None
    failure_mode_tags: List[str] = field(default_factory=list)
    failure_mode_notes: Optional[str] = None


@dataclass
class ImageRecord:
    """Represents a single verified HAM10000 dataset image."""

    image_id: str
    lesion_id: str
    dx: str
    image_path: Path
    fold_assignment: Optional[int] = None
    split: Optional[str] = None


@dataclass
class PredictionResult:
    """Structured output of the inference pipeline."""

    predicted_class: str
    confidence: float
    class_probabilities: Dict[str, float]
    is_inconclusive: bool
    risk_flags: List[str] = field(default_factory=list)
    model_version: str = ""
    config_hash: str = ""
    quality_gate_passed: bool = True
    blur_score: float = 0.0


@dataclass
class FoldMetrics:
    """Evaluation metrics for a single cross-validation fold or pooled OOF."""

    fold_idx: int
    per_class_precision: Dict[str, float]
    per_class_recall: Dict[str, float]
    per_class_recall_ci: Dict[str, Tuple[float, float]]
    per_class_f1: Dict[str, float]
    macro_f1: float
    high_risk_recall_mean: float
    high_risk_specificity_mean: float
    confusion_matrix: np.ndarray
    roc_curves: Dict[str, Dict[str, np.ndarray]]
    pr_curves: Dict[str, Dict[str, np.ndarray]]
    ece_before_calibration: float
    ece_after_calibration: float


@dataclass
class CheckpointMetadata:
    """Metadata saved with each model bundle."""

    checkpoint_path: Path
    config_hash: str
    fold_idx: int
    epoch: int
    temperature: float
    global_confidence_threshold: float
    high_risk_thresholds: Dict[str, float]
    validation_metrics: Dict[str, float]
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class HistoryRecord:
    """A saved prediction case for clinical audit."""

    prediction_id: str
    model_version: str
    created_at: datetime
    predicted_class: str
    confidence: float
    inconclusive: bool
    risk_flags: List[str]
    quality_gate_passed: bool
    probabilities: Dict[str, float]
    image_storage_key: Optional[str] = None
    retention_expires_at: Optional[datetime] = None
    user_id: Optional[str] = None
    owner_username: Optional[str] = None
    blur_score: Optional[float] = None
    config_hash: Optional[str] = None
    latency_ms: Optional[float] = None
    review_status: Optional[str] = None
    reviewer_label: Optional[str] = None
    clinical_note_preview: Optional[str] = None
