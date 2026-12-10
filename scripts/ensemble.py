"""ViT + CNN Ensemble: blends calibrated probabilities from DINOv2-LoRA and ConvNeXt-Tiny, evaluates metrics, and generates visual plots."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from skin_lesion.config.manager import ConfigManager
from skin_lesion.evaluation.oof import OOFEvaluator
from skin_lesion.training.oof_recorder import OOFRecorder
from skin_lesion.visualization.training_visualizer import (
    plot_confusion_matrix,
    plot_roc_and_pr_curves,
)


def sweep_ensemble_weights(
    df_vit: pd.DataFrame,
    df_cnn: pd.DataFrame,
    class_order: Sequence[str],
    high_risk_classes: Sequence[str],
    output_plot_path: Path,
) -> Tuple[float, Dict[str, Any]]:
    """Evaluates various blend weights w in [0.0, 1.0] and plots the clinical optimization curve."""
    weights = np.linspace(0.0, 1.0, 21)
    macro_f1s = []
    hr_sensitivities = []
    accuracies = []

    y_true = df_vit["dx"].values
    high_risk_indices = [class_order.index(c) for c in high_risk_classes if c in class_order]

    for w in weights:
        probs = np.zeros((len(df_vit), len(class_order)), dtype=np.float32)
        for c_idx, c in enumerate(class_order):
            p_vit = df_vit[f"prob_{c}"].values
            p_cnn = df_cnn[f"prob_{c}"].values
            probs[:, c_idx] = w * p_vit + (1.0 - w) * p_cnn

        # Normalize rows to sum to 1.0
        row_sums = probs.sum(axis=1, keepdims=True)
        probs = probs / np.maximum(row_sums, 1e-8)

        preds = np.array([class_order[idx] for idx in np.argmax(probs, axis=1)])
        acc = float(np.mean(preds == y_true))
        accuracies.append(acc * 100)

        # Macro F1
        f1_list = []
        for c in class_order:
            tp = np.sum((preds == c) & (y_true == c))
            fp = np.sum((preds == c) & (y_true != c))
            fn = np.sum((preds != c) & (y_true == c))
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * p * r) / (p + r) if (p + r) > 0 else 0.0
            f1_list.append(f1)
        macro_f1s.append(float(np.mean(f1_list)))

        # HR Sensitivity at ~90% specificity
        hr_scores = np.sum(probs[:, high_risk_indices], axis=1)
        is_hr = np.array([1 if d in high_risk_classes else 0 for d in y_true])
        # Find threshold where specificity >= 0.90
        t_candidates = np.linspace(0.01, 0.99, 100)
        best_sens = 0.0
        for t in t_candidates:
            b_pred = (hr_scores >= t).astype(int)
            tn = np.sum((b_pred == 0) & (is_hr == 0))
            fp = np.sum((b_pred == 1) & (is_hr == 0))
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            if spec >= 0.90:
                tp = np.sum((b_pred == 1) & (is_hr == 1))
                fn = np.sum((b_pred == 0) & (is_hr == 1))
                sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                best_sens = max(best_sens, sens)
        hr_sensitivities.append(best_sens * 100)

    # Plot optimization sweep
    fig, ax1 = plt.subplots(figsize=(10, 6))
    color_f1 = "#7570b3"
    color_hr = "#d62728"
    color_acc = "#2b5c8f"

    ax1.plot(weights, macro_f1s, color=color_f1, lw=2.4, marker="o", label="Macro-F1")
    ax1.plot(weights, [a / 100 for a in accuracies], color=color_acc, lw=2.2, linestyle="--", label="Overall Accuracy")
    ax1.set_xlabel("DINOv2 Weight (w) vs. ConvNeXt Weight (1 - w)", fontweight="bold")
    ax1.set_ylabel("Score (F1 & Accuracy)", fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(weights, hr_sensitivities, color=color_hr, lw=2.4, marker="^", label="High-Risk Sens @ 90% Spec (%)")
    ax2.set_ylabel("High-Risk Sensitivity (%)", color=color_hr, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor=color_hr)

    # Find optimal weight maximizing Macro-F1 + HR Sens
    opt_idx = int(np.argmax(np.array(macro_f1s) + np.array(hr_sensitivities) / 100.0))
    optimal_w = float(weights[opt_idx])

    ax1.axvline(optimal_w, color="black", linestyle=":", lw=1.8, label=f"Optimal Fusion (w* = {optimal_w:.2f})")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower center")
    plt.title("ViT + CNN Ensemble Weight Optimization Sweep", fontweight="bold", pad=12)

    output_plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(output_plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return optimal_w, {
        "weights": weights.tolist(),
        "macro_f1s": macro_f1s,
        "hr_sensitivities": hr_sensitivities,
        "accuracies": accuracies,
        "optimal_weight_vit": optimal_w,
        "optimal_weight_cnn": round(1.0 - optimal_w, 4),
    }


def run_ensemble(config_path: str = "configs/config_ensemble.yaml") -> Dict[str, Any]:
    """Runs the complete ViT + CNN ensemble fusion, evaluation, and visual generation."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    models_cfg = cfg["ensemble"]["models"]
    vit_oof_path = Path(models_cfg["vit_model"]["oof_path"])
    cnn_oof_path = Path(models_cfg["cnn_model"]["oof_path"])

    if not vit_oof_path.is_file():
        raise FileNotFoundError(f"ViT OOF predictions not found: {vit_oof_path}")
    if not cnn_oof_path.is_file():
        raise FileNotFoundError(f"ConvNeXt OOF predictions not found: {cnn_oof_path}. Please train ConvNeXt first.")

    vit_df = pd.read_parquet(vit_oof_path)
    cnn_df = pd.read_parquet(cnn_oof_path)

    # Verify alignment
    if len(vit_df) != len(cnn_df):
        raise ValueError(f"Length mismatch: ViT has {len(vit_df)} rows, ConvNeXt has {len(cnn_df)} rows.")

    if "image_id" in vit_df.columns and "image_id" in cnn_df.columns:
        vit_df = vit_df.sort_values("image_id").reset_index(drop=True)
        cnn_df = cnn_df.sort_values("image_id").reset_index(drop=True)
        for col in ("image_id", "lesion_id", "dx", "fold_idx"):
            if col in vit_df.columns and col in cnn_df.columns:
                if not (vit_df[col].values == cnn_df[col].values).all():
                    raise ValueError(f"Alignment mismatch between ViT and ConvNeXt OOF rows on column '{col}'.")

    class_order = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    high_risk_classes = list(cfg["evaluation"].get("high_risk_classes", ["mel", "bcc", "akiec"]))
    out_dir = Path(cfg["output"]["output_dir"])
    visuals_dir = Path(cfg["output"].get("visuals_dir", out_dir / "reports" / "visuals"))
    visuals_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sweep weights to find optimal blend
    sweep_plot_path = visuals_dir / "ensemble_weight_sweep.png"
    optimal_w, sweep_summary = sweep_ensemble_weights(
        vit_df, cnn_df, class_order, high_risk_classes, sweep_plot_path
    )

    # Use configured weight or optimal weight
    strategy = cfg["ensemble"].get("strategy", "calibrated_soft_voting")
    if strategy == "optimal_grid_search":
        w_vit = optimal_w
    else:
        w_vit = float(models_cfg["vit_model"].get("weight", 0.50))
    w_cnn = 1.0 - w_vit

    # 2. Compute fused probabilities
    ens_df = vit_df.copy()
    probs = np.zeros((len(ens_df), len(class_order)), dtype=np.float32)

    for c_idx, c in enumerate(class_order):
        p_vit = vit_df[f"prob_{c}"].values
        p_cnn = cnn_df[f"prob_{c}"].values
        fused = w_vit * p_vit + w_cnn * p_cnn
        ens_df[f"prob_{c}"] = fused
        probs[:, c_idx] = fused

    # Normalize probabilities to sum to 1.0
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = probs / np.maximum(row_sums, 1e-8)
    ens_df["temperature"] = 1.0
    for c_idx, c in enumerate(class_order):
        p_c = probs[:, c_idx]
        ens_df[f"prob_{c}"] = p_c
        ens_df[f"logits_{c}"] = np.log(np.maximum(p_c, 1e-12))

    pred_indices = np.argmax(probs, axis=1)
    ens_df["predicted_class"] = [class_order[idx] for idx in pred_indices]
    ens_df["model_version"] = "0.1.0-ensemble"

    # Save fused OOF
    ens_parquet = out_dir / "reports" / "oof_predictions.parquet"
    ens_csv = out_dir / "reports" / "oof_predictions.csv"
    ens_parquet.parent.mkdir(parents=True, exist_ok=True)
    ens_df.to_parquet(ens_parquet, index=False)
    ens_df.to_csv(ens_csv, index=False)

    # 3. Compute Metrics
    predictions = OOFRecorder.load(ens_parquet, class_order=class_order)
    evaluator = OOFEvaluator(
        class_order=class_order,
        high_risk_classes=high_risk_classes,
        ece_bins=cfg["evaluation"].get("ece_bins", 15),
        seed=cfg["system"]["seed"],
    )
    report = evaluator.compute_metrics(predictions)
    report["per_class_recall_95_ci"] = evaluator.compute_bootstrap_ci(
        predictions,
        n_iter=cfg["evaluation"].get("bootstrap_iterations", 1000),
    )
    report["ensemble_weights"] = {"vit_weight": w_vit, "cnn_weight": w_cnn}
    report["sweep_summary"] = sweep_summary

    report_path = out_dir / "reports" / "oof_evaluation.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # 4. Generate Visual Plots
    plot_confusion_matrix(
        np.array(report["confusion_matrix"]),
        class_order,
        visuals_dir / "confusion_matrix.png",
        title=f"ViT + CNN Ensemble Out-of-Fold Confusion Matrix (w_vit={w_vit:.2f})",
    )
    plot_roc_and_pr_curves(
        ens_df,
        class_order,
        visuals_dir / "roc_pr_curves.png",
        title="ViT + CNN Ensemble ROC & Precision-Recall Curves",
    )

    print(f"Ensemble evaluation successfully saved to: {report_path}")
    print(f"Visual plots generated in: {visuals_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ViT + CNN Ensemble Fusion.")
    parser.add_argument("--config", default="configs/config_ensemble.yaml", help="Path to ensemble config")
    args = parser.parse_args()
    run_ensemble(args.config)


if __name__ == "__main__":
    main()
