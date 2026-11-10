from typing import Dict, List, Optional

import numpy as np


class ThresholdOptimizer:
    def __init__(self, high_risk_classes: Optional[List[str]] = None):
        self.high_risk_classes = high_risk_classes or ["mel", "bcc", "akiec"]

    def fit_global_threshold(self, probs: np.ndarray, labels: np.ndarray) -> float:
        raise NotImplementedError

    def fit_high_risk_thresholds(
        self, probs: np.ndarray, labels: np.ndarray, class_names: List[str]
    ) -> Dict[str, float]:
        raise NotImplementedError
