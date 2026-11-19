"""Architecture-independent metrics and lesion-clustered intervals for OOF predictions."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from skin_lesion.exceptions import TrainingError
from skin_lesion.training.calibration import TemperatureScaler
from skin_lesion.training.oof_recorder import DEFAULT_CLASS_ORDER, OOFRecorder


class OOFEvaluator:
    """Evaluate schema-validated OOF rows without access to a model or test labels for fitting."""

    PRIORITY_CLASSES = ("mel", "bcc", "akiec")

    def __init__(
        self,
        class_order: Optional[Sequence[str]] = None,
        high_risk_classes: Optional[Sequence[str]] = None,
        ece_bins: int = 15,
        seed: int = 42,
    ):
        self.class_order = tuple(class_order or DEFAULT_CLASS_ORDER)
        self.high_risk_classes = tuple(high_risk_classes or self.PRIORITY_CLASSES)
        self.ece_bins = int(ece_bins)
        self.seed = int(seed)
        if len(self.class_order) != 7 or len(set(self.class_order)) != 7:
            raise ValueError("OOFEvaluator requires seven unique class names.")
        if not set(self.high_risk_classes).issubset(self.class_order):
            raise ValueError("high_risk_classes must be present in class_order.")
        if self.ece_bins <= 0:
            raise ValueError("ece_bins must be positive.")

        self.report_class_order = tuple(
            [c for c in self.PRIORITY_CLASSES if c in self.class_order]
            + [c for c in self.class_order if c not in self.PRIORITY_CLASSES]
        )
        self._recorder = OOFRecorder(class_order=self.class_order)
        self._calibrator = TemperatureScaler()

    def _encode_labels(self, labels: Union[Sequence[str], Sequence[int], np.ndarray]) -> np.ndarray:
        values = np.asarray(labels)
        if values.ndim != 1:
            raise ValueError("labels must be a one-dimensional sequence.")
        if values.size == 0:
            raise ValueError("labels cannot be empty.")
        if np.issubdtype(values.dtype, np.integer):
            encoded = values.astype(np.int64)
        else:
            lookup = {name: idx for idx, name in enumerate(self.class_order)}
            try:
                encoded = np.asarray([lookup[str(label)] for label in values], dtype=np.int64)
            except KeyError as exc:
                raise ValueError(f"Invalid class label: {exc.args[0]}") from exc
        if np.any((encoded < 0) | (encoded >= len(self.class_order))):
            raise ValueError("labels contain class indices outside class_order.")
        return encoded

    def _validate_probabilities(self, probs: Any, n_rows: int) -> np.ndarray:
        values = np.asarray(probs, dtype=np.float64)
        if values.shape != (n_rows, len(self.class_order)):
            raise ValueError(
                f"Expected probability shape ({n_rows}, {len(self.class_order)}), got {values.shape}."
            )
        if not np.isfinite(values).all():
            raise ValueError("Probabilities contain non-finite values.")
        if np.any((values < 0.0) | (values > 1.0)):
            raise ValueError("Probabilities must be in [0, 1].")
        if not np.allclose(values.sum(axis=1), 1.0, atol=1e-3):
            raise ValueError("Probability rows must sum to 1.0.")
        return values

    def _validated_oof(self, frame: pd.DataFrame) -> pd.DataFrame:
        try:
            validated = self._recorder.validate(frame)
        except (TrainingError, TypeError, ValueError) as exc:
            raise TrainingError(f"Invalid OOF predictions: {exc}") from exc
        probs = validated[[f"prob_{c}" for c in self.class_order]].to_numpy(dtype=np.float64)
        if np.any((probs < 0.0) | (probs > 1.0)):
            raise TrainingError("OOF probabilities must be in [0, 1].")
        logits = validated[[f"logits_{c}" for c in self.class_order]].to_numpy(dtype=np.float64)
        temperatures = validated["temperature"].to_numpy(dtype=np.float64)
        scaled = logits / temperatures[:, None]
        scaled -= scaled.max(axis=1, keepdims=True)
        expected_probs = np.exp(scaled)
        expected_probs /= expected_probs.sum(axis=1, keepdims=True)
        if not np.allclose(probs, expected_probs, rtol=1e-5, atol=1e-6):
            raise TrainingError("OOF calibrated probabilities do not match logits and fold temperatures.")
        return validated

    def _ordered_metric_dict(self, values: Dict[str, Any]) -> Dict[str, Any]:
        return {name: values[name] for name in self.report_class_order}

    def _recall_values_from_oof_rows(self, frame: pd.DataFrame) -> Dict[str, Optional[float]]:
        """Compute recalls on an already validated/resampled OOF frame (duplicate IDs allowed)."""
        y = self._encode_labels(frame["dx"].tolist())
        probs = frame[[f"prob_{c}" for c in self.class_order]].to_numpy(dtype=np.float64)
        predictions = probs.argmax(axis=1)
        values: Dict[str, Optional[float]] = {}
        for class_idx, name in enumerate(self.class_order):
            support = int(np.sum(y == class_idx))
            values[name] = (
                float(np.sum((y == class_idx) & (predictions == class_idx)) / support)
                if support
                else None
            )
        return self._ordered_metric_dict(values)

    def _metrics_from_arrays(
        self,
        labels: np.ndarray,
        probs: np.ndarray,
        raw_probs: Optional[np.ndarray] = None,
        oof_frame: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        predictions = probs.argmax(axis=1)
        labels_report = [self.class_order.index(c) for c in self.report_class_order]
        recall: Dict[str, Optional[float]] = {}
        precision: Dict[str, Optional[float]] = {}
        per_class_f1: Dict[str, Optional[float]] = {}
        support: Dict[str, int] = {}

        for class_idx, class_name in enumerate(self.class_order):
            actual = labels == class_idx
            predicted = predictions == class_idx
            n_actual = int(actual.sum())
            tp = int(np.logical_and(actual, predicted).sum())
            fp = int(np.logical_and(~actual, predicted).sum())
            class_recall = (tp / n_actual) if n_actual else None
            class_precision = (tp / (tp + fp)) if (tp + fp) else 0.0
            class_f1 = (
                2.0 * class_precision * class_recall / (class_precision + class_recall)
                if class_recall is not None and class_precision + class_recall > 0
                else (0.0 if class_recall is not None else None)
            )
            recall[class_name] = class_recall
            precision[class_name] = class_precision
            per_class_f1[class_name] = class_f1
            support[class_name] = n_actual

        matrix = confusion_matrix(labels, predictions, labels=list(range(len(self.class_order))))
        matrix = matrix[np.ix_(labels_report, labels_report)]
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros(matrix.shape, dtype=np.float64),
            where=row_totals != 0,
        )

        roc: Dict[str, Any] = {}
        pr: Dict[str, Any] = {}
        for class_idx, class_name in enumerate(self.class_order):
            binary_labels = (labels == class_idx).astype(np.int64)
            scores = probs[:, class_idx]
            if binary_labels.min() == binary_labels.max():
                roc[class_name] = {"fpr": [], "tpr": [], "thresholds": [], "auc": None}
            else:
                fpr, tpr, thresholds = roc_curve(binary_labels, scores, drop_intermediate=False)
                roc[class_name] = {
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist(),
                    "thresholds": [
                        float(value) if np.isfinite(value) else None for value in thresholds
                    ],
                    "auc": float(roc_auc_score(binary_labels, scores)),
                }
            if not binary_labels.any():
                pr[class_name] = {"precision": [], "recall": [], "thresholds": [], "auc": None}
            else:
                class_precision_curve, class_recall_curve, thresholds = precision_recall_curve(
                    binary_labels, scores
                )
                pr[class_name] = {
                    "precision": class_precision_curve.tolist(),
                    "recall": class_recall_curve.tolist(),
                    "thresholds": thresholds.tolist(),
                    "auc": float(average_precision_score(binary_labels, scores)),
                }

        high_risk_idx = [self.class_order.index(c) for c in self.high_risk_classes]
        is_high_risk = np.isin(labels, high_risk_idx)
        high_risk_score = probs[:, high_risk_idx].sum(axis=1)
        if oof_frame is None:
            sensitivity_at_90 = {
                "aggregation_method": "unavailable_without_fold_validation_policy",
                "threshold_source": None,
                "sensitivity": None,
                "specificity": None,
                "folds": [],
            }
        else:
            thresholds = oof_frame["high_risk_threshold"].to_numpy(dtype=np.float64)
            decisions = high_risk_score >= thresholds

            def binary_metrics(mask: np.ndarray) -> Dict[str, Optional[float]]:
                actual = is_high_risk[mask]
                predicted = decisions[mask]
                positives = int(actual.sum())
                negatives = len(actual) - positives
                tp = int(np.logical_and(actual, predicted).sum())
                tn = int(np.logical_and(~actual, ~predicted).sum())
                return {
                    "sensitivity": tp / positives if positives else None,
                    "specificity": tn / negatives if negatives else None,
                    "high_risk_support": positives,
                    "benign_support": negatives,
                }

            fold_reports = []
            for fold_idx, fold in oof_frame.groupby("fold_idx", sort=True):
                mask = oof_frame["fold_idx"].to_numpy() == fold_idx
                fold_metrics = binary_metrics(mask)
                fold_reports.append({
                    "fold_idx": int(fold_idx),
                    "threshold": float(fold["high_risk_threshold"].iloc[0]),
                    "temperature": float(fold["temperature"].iloc[0]),
                    "validation_sensitivity": fold["high_risk_val_sensitivity"].iloc[0],
                    "validation_specificity": fold["high_risk_val_specificity"].iloc[0],
                    "specificity_constraint_feasible": bool(
                        fold["high_risk_specificity_feasible"].iloc[0]
                    ),
                    **fold_metrics,
                })
            sensitivity_at_90 = {
                "aggregation_method": (
                    "pool outer-test OOF decisions after applying each row's fold-specific "
                    "inner-validation-selected threshold; fold metrics are also reported"
                ),
                "threshold_source": "corresponding fold inner-validation predictions and labels",
                "specificity_constraint": 0.90,
                "pooled_outer_test": binary_metrics(np.ones(len(labels), dtype=bool)),
                "folds": fold_reports,
            }

        mel_idx = self.class_order.index("mel") if "mel" in self.class_order else None
        nv_idx = self.class_order.index("nv") if "nv" in self.class_order else None
        if mel_idx is None or nv_idx is None:
            mel_nv = {"rate": None, "mel_to_nv_rate": None, "nv_to_mel_rate": None}
        else:
            mel_support = int(np.sum(labels == mel_idx))
            nv_support = int(np.sum(labels == nv_idx))
            mel_to_nv = int(np.sum((labels == mel_idx) & (predictions == nv_idx)))
            nv_to_mel = int(np.sum((labels == nv_idx) & (predictions == mel_idx)))
            pair_support = mel_support + nv_support
            mel_nv = {
                "rate": (mel_to_nv + nv_to_mel) / pair_support if pair_support else None,
                "mel_to_nv_rate": mel_to_nv / mel_support if mel_support else None,
                "nv_to_mel_rate": nv_to_mel / nv_support if nv_support else None,
                "mel_to_nv_count": mel_to_nv,
                "nv_to_mel_count": nv_to_mel,
                "mel_support": mel_support,
                "nv_support": nv_support,
            }

        before = raw_probs if raw_probs is not None else probs
        return {
            "class_order": list(self.report_class_order),
            "sample_count": int(len(labels)),
            "per_class_recall": self._ordered_metric_dict(recall),
            "per_class_precision": self._ordered_metric_dict(precision),
            "per_class_f1": self._ordered_metric_dict(per_class_f1),
            "per_class_support": self._ordered_metric_dict(support),
            "metric_definitions": {
                "roc_auc": "one-vs-rest ROC AUC calculated per image",
                "pr_auc": "one-vs-rest average precision (stepwise PR AUC) calculated per image",
                "mel_nv_confusion_rate": "(true mel predicted nv + true nv predicted mel) / (true mel + true nv); directional rates are also reported",
                "high_risk_sensitivity_at_90_specificity": (
                    "For each fold, choose a threshold on inner-validation data maximizing "
                    "sensitivity subject to specificity >= 0.90; ties prefer higher specificity, "
                    "then higher threshold. Apply that fixed threshold to the fold's outer-test "
                    "rows. Positive=dx in high_risk_classes, negative=all other dx, score=sum of "
                    "calibrated high-risk probabilities. Pool outer-test decisions image-wise; "
                    "outer-test specificity is measured and is not constrained to equal 0.90."
                ),
                "ece": "top-label expected calibration error with equal-width confidence bins",
            },
            "macro_f1": float(f1_score(labels, predictions, labels=list(range(7)), average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(labels, predictions, labels=list(range(7)), average="weighted", zero_division=0)),
            "confusion_matrix": matrix.tolist(),
            "row_normalized_confusion_matrix": normalized.tolist(),
            "mel_nv_confusion": mel_nv,
            "roc_curves": self._ordered_metric_dict(roc),
            "pr_curves": self._ordered_metric_dict(pr),
            "high_risk_vs_benign_sensitivity_at_90_specificity": sensitivity_at_90,
            "ece_before_temperature_scaling": self._calibrator.compute_ece(before, labels, self.ece_bins),
            "ece_after_temperature_scaling": self._calibrator.compute_ece(probs, labels, self.ece_bins),
        }

    def compute_metrics(self, labels: Any, probs: Optional[Any] = None) -> Dict[str, Any]:
        """Compute the report from an OOF frame, or basic metrics from labels and probabilities.

        OOF frames use raw logits for pre-temperature ECE and their saved calibrated
        probabilities for post-temperature metrics. This method never fits calibration.
        """
        if isinstance(labels, pd.DataFrame):
            frame = self._validated_oof(labels)
            y = self._encode_labels(frame["dx"].tolist())
            calibrated = frame[[f"prob_{c}" for c in self.class_order]].to_numpy(dtype=np.float64)
            raw_logits = frame[[f"logits_{c}" for c in self.class_order]].to_numpy(dtype=np.float64)
            shifted = raw_logits - raw_logits.max(axis=1, keepdims=True)
            exponentials = np.exp(shifted)
            raw = exponentials / exponentials.sum(axis=1, keepdims=True)
            return self._metrics_from_arrays(y, calibrated, raw, frame)

        if probs is None:
            raise ValueError("probs is required when labels is not an OOF DataFrame.")
        y = self._encode_labels(labels)
        values = self._validate_probabilities(probs, len(y))
        return self._metrics_from_arrays(y, values)

    def compute_bootstrap_ci(
        self,
        df: pd.DataFrame,
        metric_func: Optional[Callable[[pd.DataFrame], Any]] = None,
        n_iter: int = 1000,
    ) -> Dict[str, Dict[str, Any]]:
        """Percentile CIs from lesion-cluster bootstrap, retaining all sampled-lesion images.

        Replicates without a given class omit that class's recall for that replicate.
        Their finite replicate estimates alone form that class's percentile interval.
        """
        if n_iter <= 0:
            raise ValueError("n_iter must be positive.")
        frame = self._validated_oof(df)
        y = self._encode_labels(frame["dx"].tolist())
        p = frame[[f"prob_{c}" for c in self.class_order]].to_numpy(dtype=np.float64)
        lesion_ids = frame["lesion_id"].astype(str).to_numpy()
        unique_lesions = pd.unique(lesion_ids)
        if len(unique_lesions) == 0:
            raise TrainingError("OOF predictions contain no lesion groups for bootstrap.")

        row_indices = {
            lesion: np.flatnonzero(lesion_ids == lesion) for lesion in unique_lesions
        }
        rng = np.random.default_rng(self.seed)
        collected: Dict[str, List[float]] = {}
        for _ in range(n_iter):
            sampled_lesions = rng.choice(unique_lesions, size=len(unique_lesions), replace=True)
            sampled_rows = np.concatenate([row_indices[lesion] for lesion in sampled_lesions])
            if metric_func is None:
                predictions = p[sampled_rows].argmax(axis=1)
                values = {}
                for class_idx, class_name in enumerate(self.class_order):
                    support = int(np.sum(y[sampled_rows] == class_idx))
                    values[class_name] = (
                        float(np.sum((y[sampled_rows] == class_idx) & (predictions == class_idx)) / support)
                        if support
                        else None
                    )
            else:
                sampled_frame = frame.iloc[sampled_rows].reset_index(drop=True)
                values = metric_func(sampled_frame)
                if not isinstance(values, dict):
                    values = {"metric": values}

            for name, value in values.items():
                if value is None or not np.isfinite(value):
                    continue
                collected.setdefault(str(name), []).append(float(value))

        result: Dict[str, Dict[str, Any]] = {}
        for name in self.report_class_order:
            observations = collected.get(name, [])
            result[name] = {
                "lower": float(np.quantile(observations, 0.025)) if observations else None,
                "upper": float(np.quantile(observations, 0.975)) if observations else None,
                "valid_replicates": len(observations),
            }
        if metric_func is not None and "metric" in collected:
            observations = collected["metric"]
            result["metric"] = {
                "lower": float(np.quantile(observations, 0.025)),
                "upper": float(np.quantile(observations, 0.975)),
                "valid_replicates": len(observations),
            }
        return result
