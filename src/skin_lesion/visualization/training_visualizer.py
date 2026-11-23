"""Visual telemetry generator: training curves, confusion matrix, ROC/PR curves, and clinical operating tradeoffs."""

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve, auc

CLASS_LABELS: Dict[str, str] = {
    "mel": "Melanoma (MEL)",
    "bcc": "Basal Cell Carcinoma (BCC)",
    "akiec": "Actinic Keratosis (AKIEC)",
    "bkl": "Benign Keratosis (BKL)",
    "df": "Dermatofibroma (DF)",
    "nv": "Melanocytic Nevus (NV)",
    "vasc": "Vascular Lesions (VASC)",
}

PALETTE = {
    "primary": "#2b5c8f",
    "secondary": "#d95f02",
    "success": "#2ca02c",
    "danger": "#d62728",
    "purple": "#7570b3",
    "grid": "#e0e0e0",
}


def plot_training_curves(
    history: List[Dict[str, Any]],
    output_path: Union[str, Path],
    title: str = "5-Fold Training Progression",
) -> Path:
    """Generates a 4-panel visual dashboard of epoch-by-epoch training metrics."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not history:
        return out_file

    epochs = [h.get("epoch", i + 1) for i, h in enumerate(history)]
    train_losses = [h.get("train_loss", 0.0) for h in history]
    val_losses = [h.get("val_loss", 0.0) for h in history]
    val_accs = [h.get("val_accuracy", h.get("accuracy", 0.0)) for h in history]
    val_baccs = [h.get("val_balanced_accuracy", h.get("balanced_accuracy", 0.0)) for h in history]
    hr_recalls = [h.get("high_risk_recall", h.get("hr_recall", 0.0)) for h in history]
    hr_specs = [h.get("high_risk_specificity", h.get("hr_spec", 0.0)) for h in history]
    macro_f1s = [h.get("macro_f1", 0.0) for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)

    # 1. Loss Panel
    ax1 = axes[0, 0]
    ax1.plot(epochs, train_losses, label="Train Loss", color=PALETTE["primary"], lw=2.2, marker="o", ms=4)
    if any(val_losses):
        ax1.plot(epochs, val_losses, label="Val Loss", color=PALETTE["secondary"], lw=2.2, linestyle="--", marker="s", ms=4)
    ax1.set_title("Loss Trajectory", fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right")

    # 2. Accuracy & Balanced Accuracy
    ax2 = axes[0, 1]
    ax2.plot(epochs, [a * 100 for a in val_accs], label="Top-1 Accuracy (%)", color=PALETTE["primary"], lw=2.2, marker="o", ms=4)
    ax2.plot(epochs, [b * 100 for b in val_baccs], label="Balanced Accuracy (%)", color=PALETTE["success"], lw=2.2, marker="^", ms=4)
    ax2.set_title("Validation Accuracy Dynamics", fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right")

    # 3. Clinical Safety Frontier (Recall vs Specificity)
    ax3 = axes[1, 0]
    ax3.plot(epochs, [r * 100 for r in hr_recalls], label="High-Risk Recall (%)", color=PALETTE["danger"], lw=2.2, marker="o", ms=4)
    ax3.plot(epochs, [s * 100 for s in hr_specs], label="High-Risk Specificity (%)", color=PALETTE["primary"], lw=2.2, linestyle="-.", marker="s", ms=4)
    ax3.axhline(90.0, color="gray", linestyle=":", lw=1.8, label="90% Specificity Target")
    ax3.set_title("High-Risk Cancer Detection Frontier (Mel, BCC, AKIEC)", fontweight="bold")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Rate (%)")
    ax3.set_ylim(40, 102)
    ax3.grid(True, linestyle=":", alpha=0.6)
    ax3.legend(loc="lower right")

    # 4. Macro-F1 Score
    ax4 = axes[1, 1]
    ax4.plot(epochs, macro_f1s, label="Macro F1", color=PALETTE["purple"], lw=2.2, marker="D", ms=4)
    best_idx = int(np.argmax(macro_f1s))
    ax4.scatter([epochs[best_idx]], [macro_f1s[best_idx]], color="gold", edgecolor="black", s=130, zorder=5, label=f"Best F1 ({macro_f1s[best_idx]:.3f})")
    ax4.set_title("Macro-Averaged F1 Dynamics", fontweight="bold")
    ax4.set_xlabel("Epoch")
    ax4.set_ylabel("F1 Score")
    ax4.grid(True, linestyle=":", alpha=0.6)
    ax4.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_confusion_matrix(
    cm: np.ndarray,
    class_order: Sequence[str],
    output_path: Union[str, Path],
    title: str = "Out-of-Fold Normalized Confusion Matrix",
) -> Path:
    """Generates an annotated, publication-grade confusion matrix visualization."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cm = np.asarray(cm, dtype=np.float64)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    norm_cm = cm / row_sums

    display_labels = [CLASS_LABELS.get(c, c) for c in class_order]
    n_classes = len(class_order)

    fig, ax = plt.subplots(figsize=(10, 8.5))
    cax = ax.imshow(norm_cm, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label("Fraction of True Diagnosis (Recall)", rotation=270, labelpad=15)

    ax.set_xticks(np.arange(n_classes))
    ax.set_yticks(np.arange(n_classes))
    ax.set_xticklabels(display_labels, rotation=45, ha="right", fontsize=9.5)
    ax.set_yticklabels(display_labels, fontsize=9.5)
    ax.set_xlabel("Predicted Diagnosis", fontweight="bold", labelpad=10)
    ax.set_ylabel("Ground Truth Pathology", fontweight="bold", labelpad=10)
    ax.set_title(title, fontweight="bold", pad=15)

    # Text annotations inside grid cells
    thresh = norm_cm.max() / 2.0
    for i in range(n_classes):
        for j in range(n_classes):
            pct = norm_cm[i, j] * 100
            cnt = int(cm[i, j])
            color = "white" if norm_cm[i, j] > thresh else "black"
            ax.text(j, i, f"{pct:.1f}%\n({cnt})", ha="center", va="center", color=color, fontsize=8.5, fontweight="bold" if i == j else "normal")

    plt.tight_layout()
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_roc_and_pr_curves(
    df_oof: pd.DataFrame,
    class_order: Sequence[str],
    output_path: Union[str, Path],
    title: str = "Multi-Class Discrimination: ROC & Precision-Recall",
) -> Path:
    """Plots One-vs-Rest ROC and PR curves with area-under-curve scores for all classes."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(16, 7))

    for c in class_order:
        prob_col = f"prob_{c}"
        if prob_col not in df_oof.columns or "dx" not in df_oof.columns:
            continue
        y_true = (df_oof["dx"] == c).astype(int).values
        y_prob = df_oof[prob_col].values

        # ROC
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_score = auc(fpr, tpr)
        label_text = f"{c.upper()} (AUC = {roc_score:.3f})"
        ax_roc.plot(fpr, tpr, lw=2.0, label=label_text)

        # PR
        pr_score = average_precision_score(y_true, y_prob)
        p_curve, r_curve, _ = precision_recall_curve(y_true, y_prob)
        label_pr = f"{c.upper()} (PR-AUC = {pr_score:.3f})"
        ax_pr.plot(r_curve, p_curve, lw=2.0, label=label_pr)

    # ROC formatting
    ax_roc.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.6)
    ax_roc.set_title("One-vs-Rest ROC Curves", fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.grid(True, linestyle=":", alpha=0.6)
    ax_roc.legend(loc="lower right")

    # PR formatting
    ax_pr.set_title("Precision-Recall Curves", fontweight="bold")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (Positive Predictive Value)")
    ax_pr.grid(True, linestyle=":", alpha=0.6)
    ax_pr.legend(loc="lower left")

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout()
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file


def plot_clinical_operating_frontier(
    calibrated_probs: np.ndarray,
    val_labels: Sequence[int],
    class_order: Sequence[str],
    high_risk_classes: Sequence[str],
    target_specificity: float,
    selected_threshold: float,
    output_path: Union[str, Path],
) -> Path:
    """Plots High-Risk Sensitivity vs Specificity tradeoff across thresholds, highlighting the operating point."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    high_risk_indices = [class_order.index(c) for c in high_risk_classes if c in class_order]
    hr_scores = np.sum(calibrated_probs[:, high_risk_indices], axis=1)
    y_binary = np.array([1 if lbl in high_risk_indices else 0 for lbl in val_labels])

    thresholds = np.linspace(0.01, 0.99, 200)
    sensitivities = []
    specificities = []

    for t in thresholds:
        preds = (hr_scores >= t).astype(int)
        tp = np.sum((preds == 1) & (y_binary == 1))
        fn = np.sum((preds == 0) & (y_binary == 1))
        tn = np.sum((preds == 0) & (y_binary == 0))
        fp = np.sum((preds == 1) & (y_binary == 0))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        sensitivities.append(sens * 100)
        specificities.append(spec * 100)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(thresholds, sensitivities, label="High-Risk Sensitivity (%)", color=PALETTE["danger"], lw=2.4)
    ax.plot(thresholds, specificities, label="Specificity (%)", color=PALETTE["primary"], lw=2.4)

    # Target specificity marker
    ax.axhline(target_specificity * 100, color="gray", linestyle="--", lw=1.5, label=f"Target Specificity ({target_specificity*100:.0f}%)")
    ax.axvline(selected_threshold, color="black", linestyle=":", lw=1.8, label=f"Selected Cutoff (t* = {selected_threshold:.3f})")

    # Star operating point
    idx_star = int(np.argmin(np.abs(thresholds - selected_threshold)))
    ax.scatter([selected_threshold], [sensitivities[idx_star]], color="crimson", s=140, zorder=6, edgecolor="black", label=f"Operating Sens ({sensitivities[idx_star]:.1f}%)")

    ax.set_title("Clinical Triage Operating Frontier (Sensitivity vs. Specificity)", fontweight="bold", pad=12)
    ax.set_xlabel("High-Risk Probability Threshold (Cutoff)", fontweight="bold")
    ax.set_ylabel("Rate (%)", fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="center right", framealpha=0.95)

    plt.tight_layout()
    fig.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_file
