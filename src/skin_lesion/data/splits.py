from typing import Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from skin_lesion.dataclasses import ImageRecord
from skin_lesion.exceptions import SplitIntegrityError


class GroupedSplitGenerator:
    """5-fold StratifiedGroupKFold on lesion_id plus inner validation (~15%)."""

    def __init__(
        self,
        n_outer_folds: int = 5,
        val_fraction: float = 0.15,
        random_state: int = 42,
    ):
        self.n_outer_folds = n_outer_folds
        self.val_fraction = val_fraction
        self.random_state = random_state

    def _frame(self, records: Any) -> pd.DataFrame:
        if isinstance(records, pd.DataFrame):
            frame = records.reset_index(drop=True)
        else:
            frame = pd.DataFrame([vars(record) for record in records])
        if not {"dx", "lesion_id"}.issubset(frame.columns) or frame.empty:
            raise ValueError("Splitting requires nonempty records with dx and lesion_id columns")
        if frame[["dx", "lesion_id"]].isna().any().any():
            raise ValueError("Splitting requires non-null dx and lesion_id values")
        return frame

    def generate_outer_folds(self, df: Any) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return train/test row indices for each stratified lesion-grouped fold."""
        frame = self._frame(df)
        if self.n_outer_folds < 2:
            raise ValueError("n_outer_folds must be at least 2")
        splitter = StratifiedGroupKFold(
            n_splits=self.n_outer_folds, shuffle=True, random_state=self.random_state
        )
        return [
            (train_idx, test_idx)
            for train_idx, test_idx in splitter.split(
                np.zeros(len(frame)), frame["dx"], groups=frame["lesion_id"]
            )
        ]

    def generate_inner_validation(
        self, train_df: Any
    ) -> Tuple[Any, Any]:
        """Carve an approximately configured, stratified lesion-grouped validation set."""
        frame = self._frame(train_df)
        if not 0 < self.val_fraction < 1:
            raise ValueError("val_fraction must be between 0 and 1")
        n_splits = max(2, round(1 / self.val_fraction))
        if frame["lesion_id"].nunique() < n_splits:
            raise ValueError(f"At least {n_splits} lesion groups are needed for inner validation")
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=self.random_state
        )
        train_idx, val_idx = next(splitter.split(
            np.zeros(len(frame)), frame["dx"], groups=frame["lesion_id"]
        ))
        if isinstance(train_df, pd.DataFrame):
            return frame.iloc[train_idx].copy(), frame.iloc[val_idx].copy()
        return [train_df[i] for i in train_idx], [train_df[i] for i in val_idx]

    def validate_split_integrity(
        self,
        train_df: Any,
        val_df: Any,
        test_df: Any,
    ) -> bool:
        """Raise on any lesion-group overlap; return true for disjoint partitions."""
        partitions = [self._frame(part) for part in (train_df, val_df, test_df)]
        group_sets = [set(part["lesion_id"]) for part in partitions]
        if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i + 1, 3)):
            raise SplitIntegrityError("lesion_id leakage detected across train, validation, or test")
        return True
