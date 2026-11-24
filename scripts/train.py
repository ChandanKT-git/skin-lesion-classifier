"""Offline ML pipeline: load HAM10000, grouped 5-fold CV, train DINOv2, export deployment bundle."""

import argparse
import copy
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from skin_lesion.config.manager import ConfigManager
from skin_lesion.data.dataset import HAM10000Dataset
from skin_lesion.data.loader import HAM10000Loader
from skin_lesion.data.splits import GroupedSplitGenerator
from skin_lesion.exceptions import TrainingError
from skin_lesion.model.bundle import ModelBundle, save_bundle
from skin_lesion.model.classifier import DINOv2Classifier
from skin_lesion.model.preprocessor import DINOv2Preprocessor
from skin_lesion.training.calibration import TemperatureScaler
from skin_lesion.training.checkpoint import CheckpointSelector
from skin_lesion.training.oof_recorder import OOFRecorder
from skin_lesion.training.thresholds import ThresholdOptimizer
from skin_lesion.training.trainer import (
    DEFAULT_CLASS_ORDER,
    DINOv2Trainer,
    create_oversampling_sampler,
    log_class_distribution,
)
from skin_lesion.utils.reproducibility import seed_everything, seed_worker, get_generator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("train_pipeline")


def _build_data_loader(
    dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    sampler=None,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: Optional[int] = None,
    drop_last: bool = False,
) -> DataLoader:
    generator = None
    worker_init = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    if num_workers > 0:
        worker_init = seed_worker
    if sampler is not None:
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=worker_init,
        drop_last=drop_last,
    )



def evaluate_test_fold(
    model: nn.Module,
    test_loader: DataLoader,
    scaler: TemperatureScaler,
    device: torch.device,
    class_order: Sequence[str],
    fold_idx: int,
    high_risk_policy: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Evaluates held-out outer test fold, returning raw logits, calibrated probabilities, and metadata."""
    model.eval()
    results: List[Dict[str, Any]] = []

    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, dict):
                images = batch["image"].to(device)
                labels = batch["label"]
                image_ids = batch["image_id"]
                lesion_ids = batch["lesion_id"]
                dx_list = batch["dx"]
            else:
                images, labels = batch[0].to(device), batch[1]
                image_ids = [f"img_{i}" for i in range(len(labels))]
                lesion_ids = [f"lesion_{i}" for i in range(len(labels))]
                dx_list = [class_order[int(l)] for l in labels]

            images = images.to(device)
            logits = model(images)
            scaled_logits = scaler.apply(logits)
            probs = torch.softmax(scaled_logits, dim=-1)

            logits_np = logits.cpu().numpy()
            probs_np = probs.cpu().numpy()

            for i in range(len(labels)):
                pred_idx = int(np.argmax(probs_np[i]))
                row_dict: Dict[str, Any] = {
                    "image_id": image_ids[i],
                    "lesion_id": lesion_ids[i],
                    "dx": dx_list[i],
                    "fold_idx": fold_idx,
                    "temperature": float(scaler.temperature),
                    "high_risk_threshold": float(high_risk_policy["threshold"]),
                    "high_risk_val_sensitivity": high_risk_policy["sensitivity"],
                    "high_risk_val_specificity": high_risk_policy["specificity"],
                    "high_risk_specificity_feasible": bool(high_risk_policy["specificity_feasible"]),
                    "predicted_class": class_order[pred_idx],
                }
                for c_idx, c_name in enumerate(class_order):
                    row_dict[f"logits_{c_name}"] = float(logits_np[i, c_idx])
                    row_dict[f"prob_{c_name}"] = float(probs_np[i, c_idx])
                results.append(row_dict)

    return results


def run_training_pipeline(
    config_path: Union[str, Path] = "configs/config.yaml",
    dataset_df: Optional[pd.DataFrame] = None,
    output_dir: Union[str, Path] = "artifacts",
    n_folds_override: Optional[int] = None,
    fold_override: Optional[int] = None,
    val_fraction_override: Optional[float] = None,
    epochs_override: Optional[int] = None,
    device_override: Optional[str] = None,
    run_ablation_only: bool = False,
    pretrained: bool = True,
    resume: bool = False,
) -> Dict[str, Any]:
    """Executes the complete cross-validation training, calibration, and bundle export pipeline."""
    cfg_path = Path(config_path)
    cfg_manager = ConfigManager(cfg_path)
    config = cfg_manager.load()
    config_hash = cfg_manager.hash_config()

    seed = int(config["system"]["seed"])
    seed_everything(seed)

    # Use output_dir from config if caller left default None/'artifacts' and config specified an explicit output_dir
    training_cfg = config.get("training", {})
    if (output_dir is None or output_dir == "artifacts") and "output_dir" in training_cfg:
        out_dir = Path(training_cfg["output_dir"])
    elif output_dir is None:
        out_dir = Path("artifacts/baseline")
    else:
        out_dir = Path(output_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out_dir / "bundles").mkdir(parents=True, exist_ok=True)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)

    if "convnext" in str(out_dir):
        log_filename = "training_convnext.log"
    elif "lora" in str(out_dir):
        log_filename = "training_lora.log"
    else:
        log_filename = "training.log"
    log_file_path = Path("logs") / log_filename
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logging.getLogger().addHandler(file_handler)

    class_order = list(config["model"].get("class_order", DEFAULT_CLASS_ORDER))
    high_risk_classes = list(config["evaluation"].get("high_risk_classes", ["mel", "bcc", "akiec"]))
    min_specificity = float(config["checkpoint"].get("min_specificity", 0.80))
    epochs = int(epochs_override or config["training"]["epochs"])
    imbalance_strategy = str(config["training"]["imbalance_strategy"])
    batch_size = int(config["training"]["batch_size"])

    device_str = device_override or config["system"].get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # 1. Dataset Loading
    if dataset_df is not None:
        df = dataset_df.copy()
        logger.info(f"Using supplied dataset DataFrame with {len(df)} records.")
    else:
        logger.info(f"Loading HAM10000 dataset using metadata: {config['data']['metadata_path']}")
        loader = HAM10000Loader(
            metadata_path=Path(config["data"]["metadata_path"]),
            image_dirs=[Path(d) for d in config["data"]["image_dirs"]],
            class_order=class_order,
        )
        records = loader.load_dataset()
        df = pd.DataFrame([vars(r) for r in records])
        logger.info(f"Successfully loaded and verified {len(df)} images.")

    # 2. Split Generation
    n_folds = int(n_folds_override or config["data"].get("n_outer_folds", 5))
    val_fraction = float(val_fraction_override or config["data"].get("val_fraction", 0.15))
    splitter = GroupedSplitGenerator(
        n_outer_folds=n_folds,
        val_fraction=val_fraction,
        random_state=seed,
    )
    outer_folds = splitter.generate_outer_folds(df)
    logger.info(f"Generated {len(outer_folds)} outer folds grouped by lesion_id.")

    preprocessor = DINOv2Preprocessor(config=config["model"]["preprocessing"])

    # Optional: Run Imbalance Strategy Ablation on Fold 0
    if run_ablation_only:
        logger.info("Executing imbalance strategy ablation on Fold 0...")
        train_idx, test_idx = outer_folds[0]
        train_df = df.iloc[train_idx].copy()
        inner_train_df, inner_val_df = splitter.generate_inner_validation(train_df)

        val_dataset = HAM10000Dataset(inner_val_df, transform=preprocessor.validation_transform, class_order=class_order)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        def loader_factory(strategy: str) -> DataLoader:
            if strategy == "weighted_ce_oversample":
                sampler = create_oversampling_sampler(inner_train_df["dx"].tolist(), class_order=class_order)
                train_ds = HAM10000Dataset(inner_train_df, transform=preprocessor.training_transform, class_order=class_order)
                return DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
            train_ds = HAM10000Dataset(inner_train_df, transform=preprocessor.training_transform, class_order=class_order)
            return DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        trainer = DINOv2Trainer(config=config, device=device)
        ablation_results = trainer.run_imbalance_ablation(
            train_loader_factory=loader_factory,
            val_loader=val_loader,
            train_df=inner_train_df,
            fold_idx=0,
            epochs=epochs,
            pretrained=pretrained,
        )
        ablation_path = out_dir / "reports" / "ablation_summary.json"
        with open(ablation_path, "w", encoding="utf-8") as f:
            json.dump(ablation_results, f, indent=2)
        logger.info(f"Saved ablation results to {ablation_path}")
        return {"ablation_results": ablation_results, "ablation_path": str(ablation_path)}

    # 3. Cross-Validation Training Loop
    fold_indices = [fold_override] if fold_override is not None else list(range(len(outer_folds)))
    fold_results: List[Dict[str, Any]] = []
    all_oof_predictions: List[Dict[str, Any]] = []

    for f_idx in fold_indices:
        logger.info(f"\n{'='*25} STARTING FOLD {f_idx + 1}/{len(outer_folds)} {'='*25}")
        train_idx, test_idx = outer_folds[f_idx]
        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()

        # Split inner train and inner val
        inner_train_df, inner_val_df = splitter.generate_inner_validation(train_df)
        splitter.validate_split_integrity(inner_train_df, inner_val_df, test_df)

        log_class_distribution(inner_train_df, class_order=class_order, split_name=f"fold_{f_idx}_inner_train")
        log_class_distribution(inner_val_df, class_order=class_order, split_name=f"fold_{f_idx}_inner_val")

        # Datasets & Loaders
        train_dataset = HAM10000Dataset(inner_train_df, transform=preprocessor.training_transform, class_order=class_order)
        val_dataset = HAM10000Dataset(inner_val_df, transform=preprocessor.validation_transform, class_order=class_order)
        test_dataset = HAM10000Dataset(test_df, transform=preprocessor.validation_transform, class_order=class_order)

        if imbalance_strategy == "weighted_ce_oversample":
            sampler = create_oversampling_sampler(inner_train_df["dx"].tolist(), class_order=class_order)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        else:
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        ckpt_path = out_dir / "checkpoints" / f"fold_{f_idx}_checkpoint.pth"
        if resume and ckpt_path.is_file():
            logger.info(f"[Fold {f_idx}] Found existing checkpoint at {ckpt_path}. Loading for resume...")
            saved_ckpt = torch.load(ckpt_path, map_location=device)
            if config.get("model", {}).get("backbone_name", "").startswith("convnext"):
                from skin_lesion.model.classifier import ConvNeXtClassifier

                fold_model = ConvNeXtClassifier(
                    backbone_name=config["model"]["backbone_name"],
                    num_classes=len(class_order),
                    freeze_backbone=True,
                    pretrained=False,
                    fine_tune_last_stage=bool(config.get("model", {}).get("fine_tune_last_stage", False)),
                ).to(device)
            else:
                fold_model = DINOv2Classifier(
                    num_classes=len(class_order),
                    pretrained=False,
                    use_lora=bool(config.get("model", {}).get("use_lora", False)),
                    lora_rank=int(config.get("model", {}).get("lora_rank", 8)),
                    lora_alpha=float(config.get("model", {}).get("lora_alpha", 16.0)),
                    lora_dropout=float(config.get("model", {}).get("lora_dropout", 0.0)),
                    lora_target_blocks=int(config.get("model", {}).get("lora_target_blocks", 4)),
                ).to(device)
            fold_model.load_state_dict(saved_ckpt["state_dict"])
            fold_scaler = TemperatureScaler(temperature=saved_ckpt["temperature"])
            fold_policy = saved_ckpt.get("high_risk_policy", {
                "threshold": float(saved_ckpt.get("high_risk_threshold", 0.5)),
                "sensitivity": None,
                "specificity": None,
                "specificity_feasible": True,
            })
            test_preds = evaluate_test_fold(
                model=fold_model,
                test_loader=test_loader,
                scaler=fold_scaler,
                device=device,
                class_order=class_order,
                fold_idx=f_idx,
                high_risk_policy=fold_policy,
            )
            all_oof_predictions.extend(test_preds)
            saved_metrics = saved_ckpt.get("metrics", {})
            fold_results.append({
                "fold_idx": f_idx,
                "model": fold_model,
                "state_dict": copy.deepcopy(saved_ckpt["state_dict"]),
                "temperature": float(saved_ckpt["temperature"]),
                "high_risk_thresholds": saved_ckpt["high_risk_thresholds"],
                "global_confidence_threshold": float(saved_ckpt["global_confidence_threshold"]),
                "high_risk_policy": fold_policy,
                "metrics": saved_metrics,
                "high_risk_recall_mean": saved_metrics.get("high_risk_recall_mean", 0.0),
                "high_risk_specificity_mean": saved_metrics.get("high_risk_specificity_mean", 0.0),
                "macro_f1": saved_metrics.get("macro_f1", 0.0),
                "checkpoint_path": str(ckpt_path),
            })
            logger.info(f"[Fold {f_idx}] Resumed from checkpoint successfully. {len(test_preds)} test predictions recorded.")
            continue

        # Train model on inner train
        trainer = DINOv2Trainer(config=config, device=device)
        model, best_record = trainer.train_fold(
            train_loader=train_loader,
            val_loader=val_loader,
            fold_idx=f_idx,
            train_df=inner_train_df,
            imbalance_strategy=imbalance_strategy,
            epochs=epochs,
            pretrained=pretrained,
        )

        # Fit post-hoc calibration temperature T on inner val
        val_logits = best_record["val_logits"]
        val_labels = best_record["val_labels"]
        scaler = TemperatureScaler()
        temperature = scaler.fit(val_logits, val_labels)
        logger.info(f"[Fold {f_idx}] Learned Temperature: T={temperature:.4f}")

        # Fit decision thresholds on calibrated inner val probabilities
        calibrated_val_probs = scaler.get_calibrated_probs(val_logits)
        opt = ThresholdOptimizer(
            high_risk_classes=high_risk_classes,
            min_specificity=min_specificity,
        )
        combined_high_risk_policy = opt.fit_combined_high_risk_threshold(
            calibrated_val_probs,
            val_labels,
            class_order,
            min_specificity=0.90,
        )
        high_risk_thresholds = opt.fit_high_risk_thresholds(calibrated_val_probs, val_labels, class_order)
        global_threshold = opt.fit_global_threshold(calibrated_val_probs, val_labels)
        logger.info(
            f"[Fold {f_idx}] Combined high-risk threshold: {combined_high_risk_policy['threshold']:.6f}, "
            f"validation specificity: {combined_high_risk_policy['specificity']} "
            f"(feasible={combined_high_risk_policy['specificity_feasible']})"
        )
        logger.info(f"[Fold {f_idx}] Tuned Risk Thresholds: {high_risk_thresholds}, Global Cutoff: {global_threshold:.4f}")

        # Predict on held-out outer test fold (OOF generation)
        test_predictions = evaluate_test_fold(
            model=model,
            test_loader=test_loader,
            scaler=scaler,
            device=device,
            class_order=class_order,
            fold_idx=f_idx,
            high_risk_policy=combined_high_risk_policy,
        )
        all_oof_predictions.extend(test_predictions)

        # Save individual fold checkpoint
        ckpt_path = out_dir / "checkpoints" / f"fold_{f_idx}_checkpoint.pth"
        torch.save(
            {
                "fold_idx": f_idx,
                "state_dict": model.state_dict(),
                "temperature": temperature,
                "high_risk_thresholds": high_risk_thresholds,
                "global_confidence_threshold": global_threshold,
                "high_risk_policy": combined_high_risk_policy,
                "metrics": best_record.get("metrics", {}),
                "config_hash": config_hash,
            },
            ckpt_path,
        )

        fold_results.append({
            "fold_idx": f_idx,
            "model": model,
            "state_dict": copy.deepcopy(model.state_dict()),
            "temperature": temperature,
            "high_risk_thresholds": high_risk_thresholds,
            "global_confidence_threshold": global_threshold,
            "high_risk_policy": combined_high_risk_policy,
            "metrics": best_record.get("metrics", {}),
            "high_risk_recall_mean": best_record.get("high_risk_recall_mean", 0.0),
            "high_risk_specificity_mean": best_record.get("high_risk_specificity_mean", 0.0),
            "macro_f1": best_record.get("macro_f1", 0.0),
            "checkpoint_path": str(ckpt_path),
        })

    # 4. Select Deployment Model Bundle
    logger.info("\nSelecting deployment model bundle from inner-validation performance...")
    bundle_candidates = [
        {
            "fold_idx": fr["fold_idx"],
            "metrics": fr["metrics"],
            "high_risk_recall_mean": fr["high_risk_recall_mean"],
            "high_risk_specificity_mean": fr["high_risk_specificity_mean"],
            "macro_f1": fr["macro_f1"],
            "state_dict": fr["state_dict"],
            "temperature": fr["temperature"],
            "high_risk_thresholds": fr["high_risk_thresholds"],
            "global_confidence_threshold": fr["global_confidence_threshold"],
        }
        for fr in fold_results
    ]
    checkpoint_selector = CheckpointSelector(
        min_specificity=min_specificity,
        high_risk_classes=high_risk_classes,
    )
    best_fold_record = checkpoint_selector.select(bundle_candidates)
    deployed_fold_idx = best_fold_record["fold_idx"]
    logger.info(
        f"Selected Fold {deployed_fold_idx} as deployment model bundle: "
        f"HR Recall: {best_fold_record.get('high_risk_recall_mean', 0.0):.4f}, "
        f"HR Spec: {best_fold_record.get('high_risk_specificity_mean', 0.0):.4f}, "
        f"Macro-F1: {best_fold_record.get('macro_f1', 0.0):.4f}"
    )

    model_cfg = config.get("model", {})
    deployment_bundle = ModelBundle(
        state_dict=best_fold_record["state_dict"],
        model_version="0.1.0",
        config_hash=config_hash,
        backbone_name=config["model"]["backbone_name"],
        input_size=int(config["model"]["input_size"]),
        class_order=class_order,
        preprocessing_config=dict(config["model"]["preprocessing"]),
        temperature=float(best_fold_record["temperature"]),
        global_confidence_threshold=float(best_fold_record["global_confidence_threshold"]),
        high_risk_thresholds=dict(best_fold_record["high_risk_thresholds"]),
        use_lora=bool(model_cfg.get("use_lora", False)),
        lora_rank=int(model_cfg.get("lora_rank", 8)),
        lora_alpha=float(model_cfg.get("lora_alpha", 16.0)),
        lora_dropout=float(model_cfg.get("lora_dropout", 0.0)),
        lora_target_blocks=int(model_cfg.get("lora_target_blocks", 4)),
        metadata={
            "deployment_fold": deployed_fold_idx,
            "validation_metrics": best_fold_record.get("metrics", {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config_hash": config_hash,
        },
    )
    bundle_path = out_dir / "bundles" / "model_bundle.pth"
    save_bundle(deployment_bundle, bundle_path)
    logger.info(f"Exported deployment bundle to: {bundle_path}")

    # 5. Export OOF Predictions & Cross-Validation Summary
    is_full_five_fold_run = (
        fold_override is None and len(outer_folds) == 5 and len(fold_indices) == 5
    )
    recorder = OOFRecorder(
        class_order=class_order,
        model_version="0.1.0",
        expected_records=len(df) if is_full_five_fold_run else None,
    )
    recorder.add_predictions(all_oof_predictions)
    if is_full_five_fold_run:
        recorder.validate_exact_coverage(df)
    else:
        recorder.validate()
    oof_parquet_path = out_dir / "reports" / "oof_predictions.parquet"
    recorder.save(oof_parquet_path, save_csv=True)
    oof_df = recorder.to_dataframe()
    logger.info(f"Exported validated OOF predictions ({len(oof_df)} rows) to: {oof_parquet_path}")

    # 6. Generate Publication-Quality Visual Dashboards
    try:
        from sklearn.metrics import confusion_matrix as sk_cm
        from skin_lesion.visualization.training_visualizer import (
            plot_confusion_matrix,
            plot_roc_and_pr_curves,
            plot_clinical_operating_frontier,
            plot_training_curves,
        )

        visuals_dir = out_dir / "reports" / "visuals"
        visuals_dir.mkdir(parents=True, exist_ok=True)

        # Plot 1: OOF Confusion Matrix
        cm = sk_cm(oof_df["dx"], oof_df["predicted_class"], labels=class_order)
        plot_confusion_matrix(cm, class_order, visuals_dir / "confusion_matrix.png")

        # Plot 2: Multi-class ROC & PR Curves
        plot_roc_and_pr_curves(oof_df, class_order, visuals_dir / "roc_pr_curves.png")

        # Plot 3: Deployed Fold Operating Frontier
        if best_fold_record.get("val_probs") is not None and best_fold_record.get("val_labels") is not None:
            sel_thresh = float(best_fold_record.get("high_risk_policy", {}).get("threshold", 0.5))
            plot_clinical_operating_frontier(
                best_fold_record["val_probs"],
                best_fold_record["val_labels"],
                class_order,
                high_risk_classes,
                min_specificity,
                sel_thresh,
                visuals_dir / "clinical_operating_frontier.png",
            )

        # Plot 4: Deployed Fold Training Curves
        if best_fold_record.get("epoch_history"):
            plot_training_curves(
                best_fold_record["epoch_history"],
                visuals_dir / "training_curves.png",
                title=f"Fold {deployed_fold_idx} Training Progression",
            )
        logger.info(f"Visual dashboards successfully exported to: {visuals_dir}")
    except Exception as e:
        logger.warning(f"Could not generate visual dashboards: {e}")

    summary_path = out_dir / "reports" / "cv_summary.json"
    summary_data = {
        "model_version": "0.1.0",
        "config_hash": config_hash,
        "deployed_fold_idx": deployed_fold_idx,
        "n_folds_executed": len(fold_results),
        "oof_run_scope": "full_five_fold" if is_full_five_fold_run else "partial_fold_run",
        "oof_coverage_validation": "exact_source_image_id_set" if is_full_five_fold_run else "not_applicable_to_partial_run",
        "folds": [
            {
                "fold_idx": fr["fold_idx"],
                "high_risk_recall_mean": fr["high_risk_recall_mean"],
                "high_risk_specificity_mean": fr["high_risk_specificity_mean"],
                "macro_f1": fr["macro_f1"],
                "temperature": fr["temperature"],
                "high_risk_thresholds": fr["high_risk_thresholds"],
                "global_confidence_threshold": fr["global_confidence_threshold"],
                "high_risk_policy": fr["high_risk_policy"],
            }
            for fr in fold_results
        ],
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    logger.info(f"Exported CV summary report to: {summary_path}")

    return {
        "deployment_bundle_path": str(bundle_path),
        "deployed_fold_idx": deployed_fold_idx,
        "oof_parquet_path": str(oof_parquet_path),
        "oof_df": oof_df,
        "summary": summary_data,
        "fold_results": fold_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HAM10000 5-Fold Cross-Validation & DINOv2 Training")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--folds", type=int, default=None, help="Number of outer folds to run")
    parser.add_argument("--fold", type=int, default=None, help="Specific fold index to run (0-4)")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--device", type=str, default=None, help="Device ('cuda' or 'cpu')")
    parser.add_argument("--output-dir", type=str, default=None, help="Root directory for artifacts (defaults to config output_dir or 'artifacts/baseline')")
    parser.add_argument("--ablation", action="store_true", help="Run 3-way imbalance ablation on Fold 0")
    parser.add_argument("--resume", action="store_true", help="Resume CV by loading existing fold checkpoints from output-dir")

    args = parser.parse_args()

    run_training_pipeline(
        config_path=args.config,
        output_dir=args.output_dir,
        n_folds_override=args.folds,
        fold_override=args.fold,
        epochs_override=args.epochs,
        device_override=args.device,
        run_ablation_only=args.ablation,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
