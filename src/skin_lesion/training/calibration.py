from typing import Optional, Union

import numpy as np
from scipy.optimize import minimize
import torch


class TemperatureScaler:
    """Post-hoc temperature scaling fitted by NLL minimization on validation logits."""

    def __init__(self, temperature: float = 1.0):
        if temperature <= 0.0:
            raise ValueError(f"Temperature must be strictly positive, got {temperature}")
        self.temperature: float = float(temperature)

    def fit(
        self,
        val_logits: Union[np.ndarray, torch.Tensor],
        val_labels: Union[np.ndarray, torch.Tensor],
    ) -> float:
        """Fits optimal scalar temperature T > 0 by minimizing negative log-likelihood (NLL)

        on validation logits using L-BFGS-B.
        """
        if isinstance(val_logits, torch.Tensor):
            logits_np = val_logits.detach().cpu().numpy()
        else:
            logits_np = np.asarray(val_logits, dtype=np.float64)

        if isinstance(val_labels, torch.Tensor):
            labels_np = val_labels.detach().cpu().numpy()
        else:
            labels_np = np.asarray(val_labels, dtype=np.int64)

        if len(logits_np) == 0 or len(labels_np) == 0:
            raise ValueError("Cannot fit TemperatureScaler on empty logits or labels.")

        if logits_np.shape[0] != labels_np.shape[0]:
            raise ValueError(
                f"Sample count mismatch: logits has {logits_np.shape[0]} samples, "
                f"labels has {labels_np.shape[0]} samples."
            )

        if np.isnan(logits_np).any() or np.isinf(logits_np).any():
            raise ValueError("Validation logits contain non-finite (NaN or Inf) values.")

        num_samples = len(labels_np)

        def nll_objective(t_val: np.ndarray) -> float:
            t = float(t_val[0])
            scaled = logits_np / t
            # Numerically stable log-softmax
            shift = scaled - np.max(scaled, axis=1, keepdims=True)
            log_sum_exp = np.log(np.sum(np.exp(shift), axis=1, keepdims=True) + 1e-12)
            log_probs = shift - log_sum_exp
            nll = -np.mean(log_probs[np.arange(num_samples), labels_np])
            return float(nll)

        res = minimize(
            nll_objective,
            x0=[1.0],
            bounds=[(0.05, 10.0)],
            method="L-BFGS-B",
        )

        self.temperature = float(res.x[0])
        return self.temperature

    def apply(
        self, logits: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Scales logits by 1/T."""
        if self.temperature <= 0.0:
            raise ValueError(f"Invalid temperature: {self.temperature}")
        return logits / self.temperature

    def get_calibrated_probs(
        self, logits: Union[torch.Tensor, np.ndarray]
    ) -> Union[torch.Tensor, np.ndarray]:
        """Applies softmax to temperature-scaled logits."""
        scaled = self.apply(logits)
        if isinstance(scaled, torch.Tensor):
            return torch.softmax(scaled, dim=-1)
        shift = scaled - np.max(scaled, axis=-1, keepdims=True)
        exps = np.exp(shift)
        return exps / np.sum(exps, axis=-1, keepdims=True)

    def compute_ece(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        n_bins: int = 15,
    ) -> float:
        """Calculates multi-class Expected Calibration Error (ECE) across equal-width confidence bins."""
        if isinstance(probs, torch.Tensor):
            probs_np = probs.detach().cpu().numpy()
        else:
            probs_np = np.asarray(probs, dtype=np.float64)

        if isinstance(labels, torch.Tensor):
            labels_np = labels.detach().cpu().numpy()
        else:
            labels_np = np.asarray(labels, dtype=np.int64)

        if len(probs_np) == 0 or len(labels_np) == 0:
            return 0.0

        if probs_np.shape[0] != labels_np.shape[0]:
            raise ValueError(
                f"Sample count mismatch: probs has {probs_np.shape[0]} samples, "
                f"labels has {labels_np.shape[0]} samples."
            )

        confidences = np.max(probs_np, axis=1)
        predictions = np.argmax(probs_np, axis=1)
        accuracies = (predictions == labels_np).astype(np.float64)

        bin_limits = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        total_samples = len(labels_np)

        for i in range(n_bins):
            lower = bin_limits[i]
            upper = bin_limits[i + 1]
            if i == 0:
                mask = (confidences >= lower) & (confidences <= upper)
            else:
                mask = (confidences > lower) & (confidences <= upper)
            bin_count = np.sum(mask)

            if bin_count > 0:
                bin_acc = np.mean(accuracies[mask])
                bin_conf = np.mean(confidences[mask])
                ece += (bin_count / total_samples) * np.abs(bin_acc - bin_conf)

        return float(ece)
