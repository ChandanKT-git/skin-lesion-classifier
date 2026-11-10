import numpy as np
import torch


class TemperatureScaler:
    """Post-hoc temperature scaling fitted by NLL minimization on validation logits."""

    def __init__(self):
        self.temperature: float = 1.0

    def fit(self, val_logits: np.ndarray, val_labels: np.ndarray) -> float:
        raise NotImplementedError

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def get_calibrated_probs(self, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_ece(
        self, probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
    ) -> float:
        raise NotImplementedError
