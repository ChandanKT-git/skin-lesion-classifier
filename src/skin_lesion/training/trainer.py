from typing import Any, Dict, Tuple

import torch.nn as nn
from torch.utils.data import DataLoader


class DINOv2Trainer:
    """Trains the linear head (and optional imbalance ablations) on training folds."""

    def initialize_model(self, backbone_name: str, num_classes: int = 7) -> nn.Module:
        raise NotImplementedError

    def train_fold(
        self, train_loader: DataLoader, val_loader: DataLoader, fold_idx: int
    ) -> Tuple[Any, Any]:
        raise NotImplementedError

    def compute_class_weights(self, train_df) -> Any:
        raise NotImplementedError

    def run_imbalance_ablation(self, fold_data) -> Dict[str, float]:
        raise NotImplementedError
