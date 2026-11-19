"""CPU smoke run of the whole pipeline on a tiny fixture with random tiny models (no downloads)."""
import json
from pathlib import Path

from ml.report import build
from ml.run_fold import main, parse


def test_pipeline_end_to_end(fake_isic: Path, tmp_path: Path) -> None:
    args = ["--data_root", str(fake_isic), "--out", str(tmp_path / "runs"), "--tiny", "--gen_res", "48",
            "--cls_res", "28", "--diff_steps", "3", "--diff_batch", "4", "--sample_steps", "2", "--gen_batch", "4",
            "--max_syn_per_class", "6", "--cls_epochs", "1", "--cls_batch", "8", "--feat_batch", "16",
            "--gammas", "0.0", "0.5", "1.0", "--folds", "0", "--val_frac", "0.2"]
    cfg = parse(args)
    main(cfg)
    fd = next((tmp_path / "runs" / "fold0").glob("cls_*"))
    assert (fd / "results.json").exists()
    mask_report = json.loads((tmp_path / "runs" / "global" / "mask_validation.json").read_text())
    assert mask_report["image_count"] == 138
    assert mask_report["shape"] == [138, 48, 48]
    main(cfg)  # second call: every stage resumes from its marker
    text = build(tmp_path / "runs", iters=50)
    assert "baseline (gamma=0)" in text and "Paper-reported" in text
    assert (tmp_path / "runs" / "global" / "masks_grid.png").exists()
