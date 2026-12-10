"""Tests for ViT + CNN ensemble weight sweep and OOF alignment checks."""
from pathlib import Path
import pandas as pd
import pytest

from scripts.ensemble import sweep_ensemble_weights


def test_sweep_ensemble_weights_computes_nonzero_macro_f1_and_accuracy(tmp_path: Path):
    class_order = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    rows_vit = []
    rows_cnn = []
    for idx, cls in enumerate(class_order):
        vit_probs = {f"prob_{c}": 0.02 for c in class_order}
        cnn_probs = {f"prob_{c}": 0.02 for c in class_order}
        vit_probs[f"prob_{cls}"] = 0.88
        cnn_probs[f"prob_{cls}"] = 0.88
        rows_vit.append({"image_id": f"ISIC_{idx}", "lesion_id": f"L_{idx}", "dx": cls, "fold_idx": 0, **vit_probs})
        rows_cnn.append({"image_id": f"ISIC_{idx}", "lesion_id": f"L_{idx}", "dx": cls, "fold_idx": 0, **cnn_probs})

    df_vit = pd.DataFrame(rows_vit)
    df_cnn = pd.DataFrame(rows_cnn)
    plot_path = tmp_path / "sweep.png"

    optimal_w, summary = sweep_ensemble_weights(
        df_vit=df_vit,
        df_cnn=df_cnn,
        class_order=class_order,
        high_risk_classes=["mel", "bcc", "akiec"],
        output_plot_path=plot_path,
    )

    assert 0.0 <= optimal_w <= 1.0
    assert plot_path.is_file()
    assert all(f1 == pytest.approx(1.0) for f1 in summary["macro_f1s"])
    assert all(acc == pytest.approx(100.0) for acc in summary["accuracies"])
