import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


class CheckpointSelector:
    """Selects the optimal inner-validation checkpoint maximizing high-risk recall

    subject to mean high-risk specificity >= min_specificity (default 0.80),
    with macro-F1 tie-breaking and logged constraint violation fallback.
    """

    DEFAULT_HIGH_RISK_CLASSES = ("mel", "bcc", "akiec")

    def __init__(
        self,
        min_specificity: float = 0.80,
        high_risk_classes: Optional[Sequence[str]] = None,
        tiebreaker: str = "macro_f1",
    ):
        self.min_specificity = float(min_specificity)
        self.high_risk_classes = tuple(high_risk_classes or self.DEFAULT_HIGH_RISK_CLASSES)
        self.tiebreaker = tiebreaker
        self.best_checkpoint: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []

    def compute_metrics(
        self,
        y_true: Union[np.ndarray, Sequence[int]],
        y_pred: Union[np.ndarray, Sequence[int]],
        class_names: Sequence[str],
    ) -> Dict[str, Any]:
        """Calculates per-class recall, specificity, F1, macro-F1, and mean high-risk metrics."""
        y_t = np.asarray(y_true, dtype=np.int64)
        y_p = np.asarray(y_pred, dtype=np.int64)

        if len(y_t) == 0 or len(y_p) == 0:
            raise ValueError("Cannot compute metrics on empty true or predicted labels.")
        if len(y_t) != len(y_p):
            raise ValueError(
                f"Length mismatch: y_true has {len(y_t)} samples, y_pred has {len(y_p)}."
            )

        recalls: Dict[str, float] = {}
        specificities: Dict[str, float] = {}
        f1s: Dict[str, float] = {}

        for idx, c in enumerate(class_names):
            tp = int(np.sum((y_p == idx) & (y_t == idx)))
            fp = int(np.sum((y_p == idx) & (y_t != idx)))
            fn = int(np.sum((y_p != idx) & (y_t == idx)))
            tn = int(np.sum((y_p != idx) & (y_t != idx)))

            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

            recalls[c] = round(float(rec), 4)
            specificities[c] = round(float(spec), 4)
            f1s[c] = round(float(f1), 4)

        macro_f1 = round(float(np.mean(list(f1s.values()))), 4)

        hr_rec_vals = [recalls[c] for c in self.high_risk_classes if c in recalls]
        hr_spec_vals = [specificities[c] for c in self.high_risk_classes if c in specificities]

        hr_rec_mean = round(float(np.mean(hr_rec_vals)), 4) if hr_rec_vals else 0.0
        hr_spec_mean = round(float(np.mean(hr_spec_vals)), 4) if hr_spec_vals else 0.0

        accuracy = round(float(np.mean(y_p == y_t)), 4)
        balanced_acc = round(float(np.mean(list(recalls.values()))), 4)

        return {
            "per_class_recall": recalls,
            "per_class_specificity": specificities,
            "per_class_f1": f1s,
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "high_risk_recall_mean": hr_rec_mean,
            "high_risk_specificity_mean": hr_spec_mean,
        }

    def _extract_scores(self, record: Dict[str, Any]) -> Tuple[float, float, float]:
        """Extracts (high_risk_recall_mean, high_risk_specificity_mean, macro_f1) from a candidate record."""
        metrics = record.get("metrics", record)
        rec_mean = float(metrics.get("high_risk_recall_mean", 0.0))
        spec_mean = float(metrics.get("high_risk_specificity_mean", 0.0))
        macro_f1 = float(metrics.get("macro_f1", 0.0))

        # If summary means not present, attempt derivation from per_class dicts
        if "high_risk_recall_mean" not in metrics and "per_class_recall" in metrics:
            p_rec = metrics["per_class_recall"]
            rec_vals = [p_rec[c] for c in self.high_risk_classes if c in p_rec]
            rec_mean = float(np.mean(rec_vals)) if rec_vals else 0.0

        if "high_risk_specificity_mean" not in metrics and "per_class_specificity" in metrics:
            p_spec = metrics["per_class_specificity"]
            spec_vals = [p_spec[c] for c in self.high_risk_classes if c in p_spec]
            spec_mean = float(np.mean(spec_vals)) if spec_vals else 0.0

        return rec_mean, spec_mean, macro_f1

    def _is_better(
        self, candidate: Dict[str, Any], current: Optional[Dict[str, Any]]
    ) -> bool:
        """Compares candidate against current best according to the constrained decision rule."""
        if current is None:
            return True

        c_rec, c_spec, c_f1 = self._extract_scores(candidate)
        b_rec, b_spec, b_f1 = self._extract_scores(current)

        c_valid = c_spec >= self.min_specificity
        b_valid = b_spec >= self.min_specificity

        if c_valid and not b_valid:
            # Qualifying candidate always beats a non-qualifying checkpoint
            return True
        if not c_valid and b_valid:
            return False

        if c_valid and b_valid:
            # Both qualify: compare high-risk recall first, break ties by macro-F1
            if abs(c_rec - b_rec) > 1e-4:
                return c_rec > b_rec
            return c_f1 > b_f1

        # Fallback (neither qualifies): pick higher macro-F1, then higher recall
        if abs(c_f1 - b_f1) > 1e-4:
            return c_f1 > b_f1
        return c_rec > b_rec

    def update(
        self,
        epoch: int,
        metrics: Dict[str, Any],
        checkpoint_path: Optional[Any] = None,
        state_dict: Optional[Any] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Evaluates an epoch's metrics and updates current best if it wins."""
        rec_mean, spec_mean, macro_f1 = self._extract_scores({"metrics": metrics})
        satisfies_constraint = spec_mean >= self.min_specificity

        record: Dict[str, Any] = {
            "epoch": epoch,
            "metrics": metrics,
            "high_risk_recall_mean": rec_mean,
            "high_risk_specificity_mean": spec_mean,
            "macro_f1": macro_f1,
            "satisfies_constraint": satisfies_constraint,
            "checkpoint_path": checkpoint_path,
            "state_dict": state_dict,
        }
        if extra:
            record.update(extra)

        self.history.append(record)

        if self._is_better(record, self.best_checkpoint):
            self.best_checkpoint = record
            return True
        return False

    def select(
        self,
        validation_outputs: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Selects the best checkpoint from a list of epoch validation records.

        Selection Rule:
            1. Maximize mean high-risk recall subject to mean high-risk specificity >= 0.80.
            2. Break ties with macro-F1 score.
            3. Fallback if no checkpoint meets the specificity constraint: select highest macro-F1
               and log constraint violation warning.
        """
        if not validation_outputs:
            raise ValueError("validation_outputs candidate list is empty.")

        candidates = list(validation_outputs)

        # Separate qualifying vs non-qualifying
        qualifying = []
        for cand in candidates:
            rec, spec, f1 = self._extract_scores(cand)
            if spec >= self.min_specificity:
                qualifying.append((cand, rec, f1, spec))

        if qualifying:
            # Sort by recall (descending), then macro-F1 (descending), then epoch (ascending)
            qualifying.sort(
                key=lambda x: (x[1], x[2], -int(x[0].get("epoch", 0))),
                reverse=True,
            )
            winner = qualifying[0][0].copy()
            winner["constraint_violated"] = False
            self.best_checkpoint = winner
            return winner

        # Fallback when no epoch satisfies specificity >= min_specificity
        logger.warning(
            "No validation checkpoint satisfied mean high-risk specificity >= %.2f. "
            "Falling back to highest macro-F1 checkpoint.",
            self.min_specificity,
        )
        scored_all = []
        for cand in candidates:
            rec, spec, f1 = self._extract_scores(cand)
            scored_all.append((cand, f1, rec, spec))

        # Sort by macro-F1 (descending), then recall (descending)
        scored_all.sort(key=lambda x: (x[1], x[2]), reverse=True)
        winner = scored_all[0][0].copy()
        winner["constraint_violated"] = True
        self.best_checkpoint = winner
        return winner
