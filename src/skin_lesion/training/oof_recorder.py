"""Out-of-fold (OOF) prediction recorder, validator, and Parquet/CSV serializer."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from skin_lesion.exceptions import TrainingError

DEFAULT_CLASS_ORDER = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
EXPECTED_HAM10000_RECORDS = 10_015


class OOFRecorder:
    """Collects out-of-fold predictions across CV folds, validates schema and coverage,

    and serializes to Parquet and CSV.
    """

    def __init__(
        self,
        class_order: Optional[Sequence[str]] = None,
        model_version: str = "0.1.0",
        expected_records: Optional[int] = None,
    ):
        self.class_order = tuple(class_order or DEFAULT_CLASS_ORDER)
        self.model_version = model_version
        self.expected_records = expected_records
        self.records: List[Dict[str, Any]] = []

    @property
    def required_columns(self) -> List[str]:
        cols = ["image_id", "lesion_id", "dx", "fold_idx"]
        cols += [f"logits_{c}" for c in self.class_order]
        cols += [f"prob_{c}" for c in self.class_order]
        cols += ["predicted_class", "model_version"]
        return cols

    def add_predictions(
        self,
        predictions: Union[pd.DataFrame, Sequence[Dict[str, Any]]],
        fold_idx: Optional[int] = None,
    ) -> None:
        """Appends prediction records from an evaluation fold."""
        if isinstance(predictions, pd.DataFrame):
            pred_list = predictions.to_dict(orient="records")
        else:
            pred_list = [dict(r) for r in predictions]

        for row in pred_list:
            if fold_idx is not None and "fold_idx" not in row:
                row["fold_idx"] = fold_idx
            if "model_version" not in row:
                row["model_version"] = self.model_version
            self.records.append(row)

    def to_dataframe(self) -> pd.DataFrame:
        """Returns collected records as a structured DataFrame with required columns."""
        if not self.records:
            return pd.DataFrame(columns=self.required_columns)
        df = pd.DataFrame(self.records)
        # Ensure model_version is populated
        if "model_version" not in df.columns:
            df["model_version"] = self.model_version
        return df

    def validate(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Validates schema, null-freedom, duplicate absence, coverage count, and probability invariants.

        Raises:
            TrainingError: If any validation rule fails.
        """
        frame = self.to_dataframe() if df is None else df.copy()

        if frame.empty:
            raise TrainingError("OOF predictions table is empty.")

        # 1. Required columns
        missing_cols = set(self.required_columns) - set(frame.columns)
        if missing_cols:
            raise TrainingError(f"OOF predictions missing required columns: {sorted(missing_cols)}")

        # 2. No null or NaN values in mandatory fields
        if frame[self.required_columns].isna().any().any():
            null_cols = frame[self.required_columns].columns[frame[self.required_columns].isna().any()].tolist()
            raise TrainingError(f"OOF predictions contain null or NaN values in columns: {null_cols}")

        # 3. Exactly zero duplicate image_ids
        duplicate_ids = frame[frame["image_id"].duplicated()]["image_id"].tolist()
        if duplicate_ids:
            raise TrainingError(
                f"Duplicate image_id entries ({len(duplicate_ids)}) detected in OOF predictions: {duplicate_ids[:10]}"
            )

        # 4. Exact coverage validation
        if self.expected_records is not None and len(frame) != self.expected_records:
            raise TrainingError(
                f"Expected exactly {self.expected_records} OOF prediction rows, found {len(frame)}."
            )

        # 5. Non-finite values in logits and probabilities
        logit_cols = [f"logits_{c}" for c in self.class_order]
        prob_cols = [f"prob_{c}" for c in self.class_order]

        for col in logit_cols + prob_cols:
            vals = frame[col].to_numpy(dtype=np.float64)
            if np.isinf(vals).any() or np.isnan(vals).any():
                raise TrainingError(f"Column '{col}' contains non-finite (NaN or Inf) values.")

        # 6. Probabilities must sum to ~1.0 per row
        prob_matrix = frame[prob_cols].to_numpy(dtype=np.float64)
        sums = np.sum(prob_matrix, axis=1)
        if not np.allclose(sums, 1.0, atol=1e-3):
            bad_indices = np.where(~np.isclose(sums, 1.0, atol=1e-3))[0]
            raise TrainingError(
                f"Calibrated probabilities do not sum to 1.0 for {len(bad_indices)} rows. "
                f"Example sum: {sums[bad_indices[0]]:.4f}"
            )

        # 7. predicted_class must match argmax(prob_*)
        top_indices = np.argmax(prob_matrix, axis=1)
        expected_preds = [self.class_order[i] for i in top_indices]
        mismatches = (frame["predicted_class"].astype(str) != expected_preds).sum()
        if mismatches > 0:
            raise TrainingError(
                f"predicted_class does not match highest probability for {mismatches} rows."
            )

        # 8. dx values must be within valid classes
        invalid_dx = set(frame["dx"]) - set(self.class_order)
        if invalid_dx:
            raise TrainingError(f"Invalid diagnostic class labels in dx: {sorted(invalid_dx)}")

        return frame

    def save(self, path: Union[str, Path], save_csv: bool = True) -> Path:
        """Validates and serializes OOF predictions to Parquet (and CSV)."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        validated_df = self.validate()
        ordered_df = validated_df[self.required_columns]

        # Write Parquet
        ordered_df.to_parquet(target_path, index=False)

        # Write CSV companion
        if save_csv:
            csv_path = target_path.with_suffix(".csv")
            ordered_df.to_csv(csv_path, index=False)

        return target_path

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        class_order: Optional[Sequence[str]] = None,
        expected_records: Optional[int] = None,
        validate_schema: bool = True,
    ) -> pd.DataFrame:
        """Loads and optionally validates OOF predictions from Parquet (or CSV)."""
        target_path = Path(path)
        if not target_path.is_file():
            # Try alternate extension if not found
            if target_path.suffix == ".parquet" and target_path.with_suffix(".csv").is_file():
                target_path = target_path.with_suffix(".csv")
            elif target_path.suffix == ".csv" and target_path.with_suffix(".parquet").is_file():
                target_path = target_path.with_suffix(".parquet")
            else:
                raise FileNotFoundError(f"OOF predictions file not found: {path}")

        if target_path.suffix == ".parquet":
            df = pd.read_parquet(target_path)
        else:
            df = pd.read_csv(target_path)

        if validate_schema:
            recorder = cls(
                class_order=class_order,
                expected_records=expected_records,
            )
            df = recorder.validate(df)

        return df

