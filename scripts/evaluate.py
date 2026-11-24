"""Evaluate a saved pooled OOF table and export its metrics as JSON."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from skin_lesion.config.manager import ConfigManager
from skin_lesion.evaluation.oof import OOFEvaluator
from skin_lesion.training.oof_recorder import OOFRecorder


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate validated out-of-fold predictions.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--oof", default="artifacts/baseline/reports/oof_predictions.parquet")
    parser.add_argument("--output", default="artifacts/baseline/reports/oof_evaluation.json")
    args = parser.parse_args(argv)

    config_manager = ConfigManager(args.config)
    config = config_manager.load()
    class_order = config["model"]["class_order"]
    evaluator = OOFEvaluator(
        class_order=class_order,
        high_risk_classes=config["evaluation"]["high_risk_classes"],
        ece_bins=config["evaluation"]["ece_bins"],
        seed=config["system"]["seed"],
    )
    predictions = OOFRecorder.load(args.oof, class_order=class_order)
    report = evaluator.compute_metrics(predictions)
    report["per_class_recall_95_ci"] = evaluator.compute_bootstrap_ci(
        predictions,
        n_iter=config["evaluation"]["bootstrap_iterations"],
    )
    report["bootstrap_method"] = "lesion_id cluster percentile bootstrap"
    report["bootstrap_seed"] = config["system"]["seed"]

    oof_path = Path(args.oof)
    oof_stat = oof_path.stat()
    report["evaluation_metadata"] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_oof": str(oof_path),
        "source_oof_mtime_ns": oof_stat.st_mtime_ns,
        "source_oof_size_bytes": oof_stat.st_size,
        "config_hash": config_manager.config_hash,
        "fold_indices": sorted(int(value) for value in predictions["fold_idx"].unique()),
        "model_versions": sorted(str(value) for value in predictions["model_version"].unique()),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved pooled OOF evaluation to {output_path}")

    # Auto-generate visual plots for evaluated OOF predictions
    try:
        from sklearn.metrics import confusion_matrix as sk_cm
        from skin_lesion.visualization.training_visualizer import (
            plot_confusion_matrix,
            plot_roc_and_pr_curves,
        )

        visuals_dir = output_path.parent / "visuals"
        visuals_dir.mkdir(parents=True, exist_ok=True)
        cm = np.array(report["confusion_matrix"])
        plot_confusion_matrix(cm, class_order, visuals_dir / "confusion_matrix.png")
        oof_df = pd.read_parquet(args.oof)
        plot_roc_and_pr_curves(oof_df, class_order, visuals_dir / "roc_pr_curves.png")
        print(f"Generated evaluation visual plots in {visuals_dir}")
    except Exception as exc:
        print(f"Notice: skipped visual plot generation: {exc}")


if __name__ == "__main__":
    main()
