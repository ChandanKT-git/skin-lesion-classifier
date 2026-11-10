from typing import Dict, List

from skin_lesion.dataclasses import PredictionResult


class DecisionPolicy:
    def apply_decision_logic(
        self,
        probs: Dict[str, float],
        global_thresh: float,
        risk_thresh: Dict[str, float],
    ) -> PredictionResult:
        raise NotImplementedError
