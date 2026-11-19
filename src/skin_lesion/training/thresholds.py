from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch


class ThresholdOptimizer:
    """Tuning engine for global confidence cutoffs and per-class high-risk decision thresholds

    enforcing hard per-class specificity constraints.
    """

    DEFAULT_HIGH_RISK_TARGETS = {
        "mel": 0.85,
        "bcc": 0.85,
        "akiec": 0.70,
    }

    def __init__(
        self,
        high_risk_classes: Optional[List[str]] = None,
        min_specificity: float = 0.80,
        recall_targets: Optional[Dict[str, float]] = None,
    ):
        self.high_risk_classes = list(high_risk_classes or ["mel", "bcc", "akiec"])
        self.min_specificity = float(min_specificity)
        self.recall_targets = dict(recall_targets or self.DEFAULT_HIGH_RISK_TARGETS)
        self.high_risk_metadata: Dict[str, Dict[str, Any]] = {}
        self.global_threshold_metadata: Dict[str, Any] = {}

    def _to_numpy(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Converts inputs to verified NumPy arrays."""
        if isinstance(probs, torch.Tensor):
            probs_np = probs.detach().cpu().numpy()
        else:
            probs_np = np.asarray(probs, dtype=np.float64)

        if isinstance(labels, torch.Tensor):
            labels_np = labels.detach().cpu().numpy()
        else:
            labels_np = np.asarray(labels, dtype=np.int64)

        if len(probs_np) == 0 or len(labels_np) == 0:
            raise ValueError("Cannot fit thresholds on empty probabilities or labels.")

        if probs_np.shape[0] != labels_np.shape[0]:
            raise ValueError(
                f"Sample count mismatch: probs has {probs_np.shape[0]} rows, "
                f"labels has {labels_np.shape[0]} entries."
            )

        if np.isnan(probs_np).any() or np.isinf(probs_np).any():
            raise ValueError("Input probabilities contain non-finite (NaN or Inf) values.")

        return probs_np, labels_np

    def fit_combined_high_risk_threshold(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        class_names: List[str],
        min_specificity: float = 0.90,
    ) -> Dict[str, Any]:
        """Fit a pooled high-risk score threshold on validation data only.

        Select maximum sensitivity among thresholds meeting the specificity floor;
        ties prefer higher specificity, then the higher threshold. When there are no
        negatives, specificity is undefined and the maximum-sensitivity threshold is
        returned with ``specificity_feasible=False``.
        """
        raw_labels = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
        if raw_labels.ndim != 1 or not np.issubdtype(raw_labels.dtype, np.integer):
            raise ValueError("Validation labels must be a one-dimensional integer sequence.")
        probs_np, labels_np = self._to_numpy(probs, labels)
        if probs_np.ndim != 2 or labels_np.ndim != 1 or len(class_names) != probs_np.shape[1]:
            raise ValueError("class_names must match the probability columns.")
        if np.any((probs_np < 0.0) | (probs_np > 1.0)) or not np.allclose(
            probs_np.sum(axis=1), 1.0, atol=1e-3
        ):
            raise ValueError("Validation probabilities must be in [0, 1] and sum to 1 per row.")
        if not np.issubdtype(labels_np.dtype, np.integer) or np.any(
            (labels_np < 0) | (labels_np >= probs_np.shape[1])
        ):
            raise ValueError("Validation labels must be valid integer class indices.")
        if not 0.0 <= min_specificity <= 1.0:
            raise ValueError("min_specificity must be in [0, 1].")
        indices = [class_names.index(name) for name in self.high_risk_classes if name in class_names]
        if len(indices) != len(self.high_risk_classes):
            raise ValueError("Every high-risk class must appear in class_names.")

        y_true = np.isin(labels_np, indices)
        scores = probs_np[:, indices].sum(axis=1)
        positives = int(y_true.sum())
        negatives = len(y_true) - positives
        if len(y_true) == 0:
            raise ValueError("Cannot fit a high-risk threshold on empty validation data.")

        # nextafter(max_score, +inf) is a finite, deterministic all-negative cutoff.
        thresholds = np.unique(np.r_[scores, np.nextafter(float(scores.max()), np.inf)])
        candidates = []
        for threshold in thresholds:
            predicted = scores >= threshold
            sensitivity = float((predicted & y_true).sum() / positives) if positives else None
            specificity = float((~predicted & ~y_true).sum() / negatives) if negatives else None
            candidates.append((float(threshold), sensitivity, specificity))

        if negatives:
            feasible = [item for item in candidates if item[2] is not None and item[2] >= min_specificity]
        else:
            feasible = []
        if feasible:
            threshold, sensitivity, specificity = max(
                feasible,
                key=lambda item: (
                    -1.0 if item[1] is None else item[1],
                    -1.0 if item[2] is None else item[2],
                    item[0],
                ),
            )
            specificity_feasible = True
        else:
            threshold, sensitivity, specificity = max(
                candidates,
                key=lambda item: (
                    -1.0 if item[1] is None else item[1],
                    -1.0 if item[2] is None else item[2],
                    item[0],
                ),
            )
            specificity_feasible = False
        return {
            "threshold": threshold,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "min_specificity": float(min_specificity),
            "specificity_feasible": specificity_feasible,
            "positive_count": positives,
            "negative_count": negatives,
        }

    def fit_high_risk_thresholds(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        class_names: List[str],
    ) -> Dict[str, float]:
        """Optimizes individual decision thresholds for high-risk classes.

        Enforces a hard constraint of specificity >= min_specificity (default 0.80).
        If the target recall is infeasible at specificity >= min_specificity,
        the threshold that maximizes recall subject to specificity >= min_specificity
        is selected, and constraint_violated=True is recorded.
        """
        probs_np, labels_np = self._to_numpy(probs, labels)
        num_classes = probs_np.shape[1]

        if len(class_names) != num_classes:
            raise ValueError(
                f"class_names length ({len(class_names)}) does not match "
                f"probability column count ({num_classes})."
            )

        thresholds: Dict[str, float] = {}
        self.high_risk_metadata.clear()

        # 99 evaluation threshold candidates between 0.01 and 0.99
        candidate_thresholds = np.linspace(0.01, 0.99, 99)

        for class_name in self.high_risk_classes:
            if class_name not in class_names:
                raise ValueError(
                    f"High-risk class '{class_name}' not found in class_names: {class_names}"
                )

            class_idx = class_names.index(class_name)
            target_recall = float(self.recall_targets.get(class_name, 0.80))
            y_true = (labels_np == class_idx).astype(int)
            scores = probs_np[:, class_idx]

            pos_count = int(np.sum(y_true == 1))
            neg_count = int(np.sum(y_true == 0))

            if pos_count == 0 or neg_count == 0:
                # Degenerate fold without both positive and negative cases
                thresholds[class_name] = 0.5
                self.high_risk_metadata[class_name] = {
                    "threshold": 0.5,
                    "recall": 0.0,
                    "specificity": 1.0,
                    "target_recall": target_recall,
                    "constraint_violated": True,
                    "reason": "Degenerate fold: no positive or negative samples present",
                }
                continue

            # Compute recall and specificity across all candidate thresholds
            curve_data = []
            for tau in candidate_thresholds:
                y_pred = (scores >= tau).astype(int)
                tp = int(np.sum((y_pred == 1) & (y_true == 1)))
                tn = int(np.sum((y_pred == 0) & (y_true == 0)))
                recall = tp / pos_count
                specificity = tn / neg_count
                curve_data.append((tau, recall, specificity))

            # Filter candidates satisfying specificity >= min_specificity
            valid_spec_candidates = [
                (t, r, s) for (t, r, s) in curve_data if s >= self.min_specificity
            ]

            selected_tau: float
            selected_recall: float
            selected_specificity: float
            constraint_violated: bool

            if valid_spec_candidates:
                # Check for candidates meeting target recall as well
                meeting_target = [
                    (t, r, s) for (t, r, s) in valid_spec_candidates if r >= target_recall
                ]

                if meeting_target:
                    # Ideal: target recall met with specificity >= min_specificity.
                    # Pick highest threshold (maximum specificity among viable points).
                    meeting_target.sort(key=lambda x: (x[2], x[0]), reverse=True)
                    selected_tau, selected_recall, selected_specificity = meeting_target[0]
                    constraint_violated = False
                else:
                    # Target recall infeasible at >= min_specificity.
                    # Pick threshold that maximizes recall subject to spec >= min_specificity.
                    valid_spec_candidates.sort(key=lambda x: (x[1], x[2]), reverse=True)
                    selected_tau, selected_recall, selected_specificity = valid_spec_candidates[0]
                    constraint_violated = True
            else:
                # Extreme edge case: no candidate has specificity >= min_specificity
                # Pick candidate maximizing balanced accuracy (recall + specificity)
                curve_data.sort(key=lambda x: (x[1] + x[2]), reverse=True)
                selected_tau, selected_recall, selected_specificity = curve_data[0]
                constraint_violated = True

            selected_tau_clean = round(float(selected_tau), 4)
            thresholds[class_name] = selected_tau_clean
            self.high_risk_metadata[class_name] = {
                "threshold": selected_tau_clean,
                "recall": round(float(selected_recall), 4),
                "specificity": round(float(selected_specificity), 4),
                "target_recall": target_recall,
                "min_specificity": self.min_specificity,
                "constraint_violated": constraint_violated,
            }

        return thresholds

    def fit_global_threshold(
        self,
        probs: Union[np.ndarray, torch.Tensor],
        labels: Union[np.ndarray, torch.Tensor],
        max_inconclusive_rate: float = 0.20,
    ) -> float:
        """Finds confidence threshold tau_global below which predictions are flagged inconclusive.

        Calibrated on validation data where confidence falls into the low-accuracy regime,
        subject to an upper bound on inconclusive triage referral rate.
        """
        probs_np, labels_np = self._to_numpy(probs, labels)
        num_classes = probs_np.shape[1]
        confidences = np.max(probs_np, axis=1)
        predictions = np.argmax(probs_np, axis=1)
        accuracies = (predictions == labels_np).astype(float)

        # Baseline uniform floor is 1 / num_classes (e.g. ~0.14 for 7 classes)
        floor_confidence = 1.0 / float(num_classes)
        candidate_cutoffs = np.linspace(floor_confidence, 0.65, 51)

        best_tau = float(np.percentile(confidences, 5))  # Default fallback: 5th percentile
        best_separation = -1.0

        for tau in candidate_cutoffs:
            inconclusive_mask = confidences < tau
            inconclusive_rate = float(np.mean(inconclusive_mask))

            if inconclusive_rate > max_inconclusive_rate:
                continue

            if np.sum(inconclusive_mask) > 0 and np.sum(~inconclusive_mask) > 0:
                acc_inconclusive = float(np.mean(accuracies[inconclusive_mask]))
                acc_conclusive = float(np.mean(accuracies[~inconclusive_mask]))

                # Accuracy separation: conclusive predictions should be more accurate
                separation = acc_conclusive - acc_inconclusive
                if acc_inconclusive < 0.50 and separation > best_separation:
                    best_separation = separation
                    best_tau = float(tau)

        # Bound global threshold between floor and 0.60
        selected_tau = float(np.clip(best_tau, floor_confidence, 0.60))
        selected_tau_clean = round(selected_tau, 4)

        inconclusive_final = confidences < selected_tau_clean
        self.global_threshold_metadata = {
            "global_threshold": selected_tau_clean,
            "inconclusive_rate": round(float(np.mean(inconclusive_final)), 4),
            "conclusive_accuracy": round(
                float(np.mean(accuracies[~inconclusive_final]))
                if np.sum(~inconclusive_final) > 0
                else 0.0,
                4,
            ),
            "inconclusive_accuracy": round(
                float(np.mean(accuracies[inconclusive_final]))
                if np.sum(inconclusive_final) > 0
                else 0.0,
                4,
            ),
        }

        return selected_tau_clean
