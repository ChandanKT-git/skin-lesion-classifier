from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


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
