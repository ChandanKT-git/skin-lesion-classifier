"""DINOv2 linear head trainer with class imbalance handling, validation gating, and ablation support."""

import copy
import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from skin_lesion.exceptions import TrainingError
from skin_lesion.model.classifier import DINOv2Classifier
from skin_lesion.training.checkpoint import CheckpointSelector

logger = logging.getLogger(__name__)

DEFAULT_CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
MINORITY_CLASSES = ("df", "vasc", "akiec")
HIGH_RISK_CLASSES = ("mel", "bcc", "akiec")


def compute_class_weights(
    train_data: Union[pd.DataFrame, Sequence[str], Sequence[int], np.ndarray],
    class_order: Optional[Sequence[str]] = None,
    label_col: str = "dx",
    smoothing: float = 0.0,
) -> torch.FloatTensor:
    """Computes inverse-frequency class weights: w_c = N / (C * (N_c + smoothing)).

    Normalized such that mean(w) == 1.0.

    Args:
        train_data: DataFrame containing metadata or sequence of string/integer labels.
        class_order: Canonical list of class names (default: 7 HAM10000 classes).
        label_col: Column name if train_data is a DataFrame.
        smoothing: Additive smoothing factor to prevent division by zero.

    Returns:
        torch.FloatTensor of length C.
    """
    classes = list(class_order or DEFAULT_CLASS_ORDER)
    num_classes = len(classes)

    if isinstance(train_data, pd.DataFrame):
        if label_col not in train_data.columns:
            raise ValueError(f"Column '{label_col}' not found in DataFrame columns: {list(train_data.columns)}")
        raw_labels = train_data[label_col].tolist()
    elif isinstance(train_data, (list, tuple, np.ndarray, pd.Series)):
        raw_labels = list(train_data)
    else:
        raise TypeError(f"Unsupported train_data type: {type(train_data)}")

    if len(raw_labels) == 0:
        raise ValueError("Cannot compute class weights from empty dataset.")

    # Determine counts per class
    counts = np.zeros(num_classes, dtype=np.float64)
    if isinstance(raw_labels[0], (int, np.integer)):
        for lbl in raw_labels:
            idx = int(lbl)
            if 0 <= idx < num_classes:
                counts[idx] += 1
    else:
        label_to_idx = {c: i for i, c in enumerate(classes)}
        for lbl in raw_labels:
            str_lbl = str(lbl)
            if str_lbl in label_to_idx:
                counts[label_to_idx[str_lbl]] += 1

    total_samples = float(len(raw_labels))
    weights = np.zeros(num_classes, dtype=np.float32)

    for i in range(num_classes):
        effective_count = counts[i] + float(smoothing)
        if effective_count > 0:
            weights[i] = total_samples / (num_classes * effective_count)
        else:
            weights[i] = 1.0

    # Normalize weights so that mean(weights) == 1.0
    mean_w = np.mean(weights)
    if mean_w > 0:
        weights = weights / mean_w

    return torch.FloatTensor(weights)


def log_class_distribution(
    train_data: Union[pd.DataFrame, Sequence[str], Sequence[int]],
    class_order: Optional[Sequence[str]] = None,
    split_name: str = "train",
    label_col: str = "dx",
    warn_threshold: int = 10,
) -> Dict[str, int]:
    """Logs per-class sample counts and warns if minority classes fall below safe threshold."""
    classes = list(class_order or DEFAULT_CLASS_ORDER)
    if isinstance(train_data, pd.DataFrame):
        raw_labels = train_data[label_col].tolist()
    else:
        raw_labels = list(train_data)

    counts: Dict[str, int] = {c: 0 for c in classes}
    if raw_labels and isinstance(raw_labels[0], (int, np.integer)):
        for idx in raw_labels:
            if 0 <= int(idx) < len(classes):
                counts[classes[int(idx)]] += 1
    else:
        for lbl in raw_labels:
            s_lbl = str(lbl)
            if s_lbl in counts:
                counts[s_lbl] += 1

    logger.info(f"[{split_name.upper()} SPLIT] Class distribution: {counts}")

    for minority_c in MINORITY_CLASSES:
        c_count = counts.get(minority_c, 0)
        if c_count < warn_threshold:
            logger.warning(
                f"[{split_name.upper()} SPLIT] Minority class '{minority_c}' count ({c_count}) "
                f"is below safe threshold ({warn_threshold})."
            )

    return counts


def create_oversampling_sampler(
    labels: Sequence[Union[int, str]],
    class_order: Optional[Sequence[str]] = None,
) -> WeightedRandomSampler:
    """Creates a WeightedRandomSampler that samples minority classes proportionally to 1/N_c."""
    classes = list(class_order or DEFAULT_CLASS_ORDER)
    num_classes = len(classes)
    label_values = list(labels)
    if not label_values:
        raise ValueError("Cannot create an oversampling sampler from empty labels.")

    if isinstance(label_values[0], (int, np.integer)):
        int_labels = [int(y) for y in label_values]
    else:
        c2idx = {c: i for i, c in enumerate(classes)}
        int_labels = [c2idx[str(y)] for y in label_values]

    class_counts = np.bincount(int_labels, minlength=num_classes)
    class_weights = 1.0 / np.maximum(class_counts, 1).astype(np.float64)

    sample_weights = [class_weights[y] for y in int_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )
    return sampler


class DINOv2Trainer:
    """Trains the linear head (and runs imbalance ablations) using cross-entropy, validation gating, and early stopping."""

    def __init__(
        self,
        config: Optional[Mapping[str, Any]] = None,
        learning_rate: float = 0.0005,
        weight_decay: float = 0.01,
        epochs: int = 40,
        patience: int = 8,
        batch_size: int = 32,
        imbalance_strategy: str = "weighted_ce",
        backbone_name: str = "dinov2_vits14",
        class_order: Optional[Sequence[str]] = None,
        min_specificity: float = 0.80,
        device: Optional[Union[str, torch.device]] = None,
    ):
        cfg = config or {}
        tr_cfg = cfg.get("training", {})
        md_cfg = cfg.get("model", {})
        ck_cfg = cfg.get("checkpoint", {})
        sys_cfg = cfg.get("system", {})

        self.config = dict(cfg)
        self.learning_rate = float(tr_cfg.get("learning_rate", learning_rate))
        self.weight_decay = float(tr_cfg.get("weight_decay", weight_decay))
        self.epochs = int(tr_cfg.get("epochs", epochs))
        self.patience = int(tr_cfg.get("early_stopping_patience", patience))
        self.batch_size = int(tr_cfg.get("batch_size", batch_size))
        self.imbalance_strategy = str(tr_cfg.get("imbalance_strategy", imbalance_strategy))

        self.backbone_name = str(md_cfg.get("backbone_name", backbone_name))
        self.class_order = list(md_cfg.get("class_order", class_order or DEFAULT_CLASS_ORDER))
        self.min_specificity = float(ck_cfg.get("min_specificity", min_specificity))
        self.fine_tune_last_stage = bool(md_cfg.get("fine_tune_last_stage", False))

        # LoRA adaptation parameters
        self.use_lora = bool(md_cfg.get("use_lora", False))
        self.lora_rank = int(md_cfg.get("lora_rank", 8))
        self.lora_alpha = float(md_cfg.get("lora_alpha", 16.0))
        self.lora_dropout = float(md_cfg.get("lora_dropout", 0.0))
        self.lora_target_blocks = int(md_cfg.get("lora_target_blocks", 4))

        dev_setting = device if device is not None else sys_cfg.get("device")
        if dev_setting is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(dev_setting)

    def initialize_model(
        self,
        backbone_name: Optional[str] = None,
        num_classes: Optional[int] = None,
        freeze_backbone: bool = True,
        pretrained: bool = True,
    ) -> nn.Module:
        """Initializes DINOv2Classifier or ConvNeXtClassifier with configured backbone and linear head."""
        name = backbone_name or self.backbone_name
        n_cls = num_classes or len(self.class_order)
        if name.startswith("convnext"):
            from skin_lesion.model.classifier import ConvNeXtClassifier

            fine_tune_last = self.fine_tune_last_stage
            model = ConvNeXtClassifier(
                backbone_name=name,
                num_classes=n_cls,
                freeze_backbone=freeze_backbone,
                pretrained=pretrained,
                fine_tune_last_stage=fine_tune_last,
            )
        else:
            model = DINOv2Classifier(
                backbone_name=name,
                num_classes=n_cls,
                freeze_backbone=freeze_backbone,
                pretrained=pretrained,
                use_lora=self.use_lora,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                lora_target_blocks=self.lora_target_blocks,
            )
        return model.to(self.device)

    def compute_class_weights(
        self,
        train_data: Union[pd.DataFrame, Sequence[str], Sequence[int], np.ndarray],
    ) -> torch.FloatTensor:
        """Convenience method delegating to module-level compute_class_weights."""
        return compute_class_weights(train_data, class_order=self.class_order)

    def _train_one_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """Runs one forward-backward training epoch over the train_loader."""
        model.train()
        total_loss = 0.0
        total_batches = 0

        for batch in train_loader:
            if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                images, labels = batch[0], batch[1]
            elif isinstance(batch, dict):
                images, labels = batch["image"], batch["label"]
            else:
                raise ValueError(f"Unrecognized batch structure: {type(batch)}")

            images = images.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()
            logits = model(images)

            if torch.isnan(logits).any() or torch.isinf(logits).any():
                raise TrainingError("Non-finite logits encountered during training epoch.")

            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_batches += 1

        return total_loss / max(total_batches, 1)

    def _evaluate(
        self,
        model: nn.Module,
        val_loader: DataLoader,
        criterion: nn.Module,
    ) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        """Runs evaluation over val_loader returning mean loss, logits, probabilities, and labels."""
        model.eval()
        total_loss = 0.0
        total_batches = 0
        all_logits: List[torch.Tensor] = []
        all_labels: List[torch.Tensor] = []

        with torch.no_grad():
            for batch in val_loader:
                if isinstance(batch, (tuple, list)) and len(batch) >= 2:
                    images, labels = batch[0], batch[1]
                elif isinstance(batch, dict):
                    images, labels = batch["image"], batch["label"]
                else:
                    raise ValueError(f"Unrecognized batch structure: {type(batch)}")

                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = model(images)
                loss = criterion(logits, labels)

                total_loss += float(loss.item())
                total_batches += 1

                all_logits.append(logits.detach().cpu())
                all_labels.append(labels.detach().cpu())

        val_loss = total_loss / max(total_batches, 1)
        cat_logits = torch.cat(all_logits, dim=0).numpy()
        cat_labels = torch.cat(all_labels, dim=0).numpy()
        cat_probs = torch.softmax(torch.from_numpy(cat_logits), dim=-1).numpy()

        return val_loss, cat_logits, cat_probs, cat_labels

    def train_fold(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        fold_idx: int = 0,
        model: Optional[DINOv2Classifier] = None,
        train_df: Optional[pd.DataFrame] = None,
        imbalance_strategy: Optional[str] = None,
        epochs: Optional[int] = None,
        pretrained: bool = True,
    ) -> Tuple[DINOv2Classifier, Dict[str, Any]]:
        """Trains linear head on train_loader, gates on val_loader with CheckpointSelector and early stopping.

        Returns:
            Tuple of (best_model_with_restored_weights, best_checkpoint_record).
        """
        strategy = imbalance_strategy or self.imbalance_strategy
        total_epochs = epochs or self.epochs

        # Initialize model if not provided
        if model is None:
            model = self.initialize_model(pretrained=pretrained)
        else:
            model = model.to(self.device)

        # Configure loss criterion
        if strategy in ("weighted_ce", "weighted_ce_oversample"):
            if train_df is not None:
                if "dx" not in train_df.columns:
                    raise TrainingError("Weighted loss requires training labels in train_df['dx'].")
                train_labels = train_df["dx"]
            else:
                train_labels = getattr(train_loader.dataset, "labels", None)
                if train_labels is None:
                    raise TrainingError(
                        f"{strategy} requires training labels via train_df['dx'] "
                        "or train_loader.dataset.labels."
                    )
            try:
                weights = self.compute_class_weights(train_labels).to(self.device)
            except (TypeError, ValueError, KeyError) as exc:
                raise TrainingError(f"Could not compute training-only class weights: {exc}") from exc
            criterion = nn.CrossEntropyLoss(weight=weights)
            if strategy == "weighted_ce_oversample" and not isinstance(
                train_loader.sampler, WeightedRandomSampler
            ):
                raise TrainingError(
                    "weighted_ce_oversample requires a training-only WeightedRandomSampler."
                )
        elif strategy == "plain_ce":
            criterion = nn.CrossEntropyLoss()
        else:
            raise ValueError(f"Unknown imbalance_strategy '{strategy}'. Supported: plain_ce, weighted_ce, weighted_ce_oversample")

        # AdamW optimizer on trainable head parameters
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        selector = CheckpointSelector(
            min_specificity=self.min_specificity,
            high_risk_classes=HIGH_RISK_CLASSES,
        )

        best_state_dict: Optional[Dict[str, Any]] = None
        best_record: Optional[Dict[str, Any]] = None
        best_val_logits: Optional[np.ndarray] = None
        best_val_probs: Optional[np.ndarray] = None
        best_val_labels: Optional[np.ndarray] = None
        epochs_without_improvement = 0

        logger.info(f"Starting training on fold {fold_idx} ({total_epochs} epochs max, strategy={strategy})")

        for ep in range(1, total_epochs + 1):
            train_loss = self._train_one_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_logits, val_probs, val_labels = self._evaluate(model, val_loader, criterion)

            preds = np.argmax(val_probs, axis=-1)
            metrics = selector.compute_metrics(val_labels, preds, self.class_order)
            metrics["train_loss"] = round(train_loss, 4)
            metrics["val_loss"] = round(val_loss, 4)

            is_best = selector.update(
                epoch=ep,
                metrics=metrics,
                state_dict=None,  # avoid keeping all state_dicts in selector history
                extra={"val_loss": val_loss},
            )

            if is_best:
                best_state_dict = copy.deepcopy(model.state_dict())
                best_record = copy.deepcopy(selector.best_checkpoint)
                best_val_logits = val_logits
                best_val_probs = val_probs
                best_val_labels = val_labels
                epochs_without_improvement = 0
                logger.info(
                    f"[Fold {fold_idx} Epoch {ep}] *New Best* - "
                    f"Acc: {metrics.get('accuracy', 0.0):.4f}, "
                    f"HR Recall: {metrics['high_risk_recall_mean']:.4f}, "
                    f"HR Spec: {metrics['high_risk_specificity_mean']:.4f}, "
                    f"Macro F1: {metrics['macro_f1']:.4f}"
                )
            else:
                epochs_without_improvement += 1
                logger.info(
                    f"[Fold {fold_idx} Epoch {ep}] - "
                    f"Acc: {metrics.get('accuracy', 0.0):.4f}, "
                    f"HR Recall: {metrics['high_risk_recall_mean']:.4f}, "
                    f"HR Spec: {metrics['high_risk_specificity_mean']:.4f}, "
                    f"Macro F1: {metrics['macro_f1']:.4f} "
                    f"(patience: {epochs_without_improvement}/{self.patience})"
                )

            if epochs_without_improvement >= self.patience:
                logger.info(f"[Fold {fold_idx}] Early stopping triggered at epoch {ep} (patience={self.patience}).")
                break

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        if best_record is None and selector.history:
            best_record = selector.history[-1]

        # Attach artifacts required for downstream temperature scaling and threshold fitting
        if best_record is not None:
            best_record["val_logits"] = best_val_logits
            best_record["val_probs"] = best_val_probs
            best_record["val_labels"] = best_val_labels
            best_record["fold_idx"] = fold_idx
            best_record["imbalance_strategy"] = strategy
            best_record["epoch_history"] = [
                {
                    "epoch": entry["epoch"],
                    "train_loss": entry["metrics"].get("train_loss", 0.0),
                    "val_loss": entry["metrics"].get("val_loss", 0.0),
                    "val_accuracy": entry["metrics"].get("accuracy", 0.0),
                    "val_balanced_accuracy": np.mean(list(entry["metrics"].get("per_class_recall", {}).values())) if entry["metrics"].get("per_class_recall") else 0.0,
                    "high_risk_recall": entry["metrics"].get("high_risk_recall_mean", 0.0),
                    "high_risk_specificity": entry["metrics"].get("high_risk_specificity_mean", 0.0),
                    "macro_f1": entry["metrics"].get("macro_f1", 0.0),
                }
                for entry in selector.history
            ]

        return model, (best_record or {})

    def run_imbalance_ablation(
        self,
        train_loader_factory: Any,
        val_loader: DataLoader,
        train_df: pd.DataFrame,
        fold_idx: int = 0,
        epochs: int = 2,
        pretrained: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        """Runs ablation comparing plain_ce, weighted_ce, and weighted_ce_oversample on fold 0.

        Args:
            train_loader_factory: Callable taking (strategy: str) -> DataLoader.
            val_loader: Inner validation DataLoader.
            train_df: DataFrame with training split metadata.
            fold_idx: Evaluation fold index (default: 0).
            epochs: Number of epochs per ablation run.
            pretrained: Whether to download pretrained backbone or use cached architecture.

        Returns:
            Dictionary mapping strategy -> metrics summary.
        """
        strategies = ["plain_ce", "weighted_ce", "weighted_ce_oversample"]
        results: Dict[str, Dict[str, Any]] = {}

        for strat in strategies:
            logger.info(f"--- Running Imbalance Ablation: {strat} on Fold {fold_idx} ---")
            train_loader = train_loader_factory(strat)
            model = self.initialize_model(pretrained=pretrained)

            _, record = self.train_fold(
                train_loader=train_loader,
                val_loader=val_loader,
                fold_idx=fold_idx,
                model=model,
                train_df=train_df,
                imbalance_strategy=strat,
                epochs=epochs,
                pretrained=pretrained,
            )

            metrics = record.get("metrics", {})
            results[strat] = {
                "high_risk_recall_mean": record.get("high_risk_recall_mean", 0.0),
                "high_risk_specificity_mean": record.get("high_risk_specificity_mean", 0.0),
                "macro_f1": record.get("macro_f1", 0.0),
                "satisfies_constraint": record.get("satisfies_constraint", False),
                "val_loss": record.get("val_loss", 0.0),
                "per_class_recall": metrics.get("per_class_recall", {}),
            }
            logger.info(f"Ablation result for {strat}: {results[strat]}")

        return results
