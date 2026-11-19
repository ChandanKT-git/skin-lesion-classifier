import json
import re

import pytest
import yaml

from skin_lesion.config.manager import ConfigManager
from skin_lesion.evaluation.model_card import REQUIRED_SECTIONS, ModelCardGenerator, build_metadata
from skin_lesion.evaluation.oof import OOFEvaluator
from skin_lesion.exceptions import ConfigError
from scripts.generate_model_card import main as model_card_main
from tests.test_oof_evaluation import make_oof_frame

CV_SUMMARY = {
    "model_version": "0.1.0",
    "config_hash": "f" * 64,
    "deployed_fold_idx": 1,
    "n_folds_executed": 5,
    "oof_run_scope": "full_five_fold",
    "folds": [
        {
            "fold_idx": i,
            "high_risk_recall_mean": 0.7 + i / 100,
            "high_risk_specificity_mean": 0.85,
            "macro_f1": 0.6,
            "temperature": 1.1 + i / 10,
            "high_risk_thresholds": {"mel": 0.21, "bcc": 0.18, "akiec": 0.15},
            "global_confidence_threshold": 0.42,
        }
        for i in range(5)
    ],
}


@pytest.fixture(scope="module")
def report():
    frame = make_oof_frame()
    evaluator = OOFEvaluator(seed=3)
    rep = evaluator.compute_metrics(frame)
    rep["per_class_recall_95_ci"] = evaluator.compute_bootstrap_ci(frame, n_iter=50)
    return rep


@pytest.fixture(scope="module")
def config():
    mgr = ConfigManager("configs/config.yaml")
    return mgr.load(), mgr.config_hash


@pytest.fixture(scope="module")
def card(report, config):
    cfg, cfg_hash = config
    return ModelCardGenerator().generate(report, build_metadata(cfg, cfg_hash, CV_SUMMARY))


def test_all_mandatory_sections_present_in_order(card):
    positions = [card.index(section) for section in REQUIRED_SECTIONS]
    assert positions == sorted(positions)


def test_disclaimer_and_scope(card):
    assert "not a certified diagnostic device" in card.lower()
    assert "dermoscopic images only" in card
    for phrase in ("smartphone", "Clinical (non-dermoscopic)"):
        assert phrase in card
    assert "Fitzpatrick" in card
    assert "histopathology" in card


def test_versioning_details(card):
    assert "`0.1.0`" in card
    assert f"`{'f' * 64}`" in card
    assert "dinov2_vits14" in card
    assert "Fold 1" in card


def test_per_class_recall_with_ci_and_high_risk_first(card, report):
    rows = [line for line in card.splitlines() if re.match(r"^\| (\*\*)?`\w+`", line) and "Recall" not in line]
    results_rows = rows[7:14]  # data-breakdown table precedes results table
    assert [re.search(r"`(\w+)`", r).group(1) for r in results_rows][:3] == ["mel", "bcc", "akiec"]
    mel_ci = report["per_class_recall_95_ci"]["mel"]
    assert f"{mel_ci['lower']:.3f}–{mel_ci['upper']:.3f}" in card


def test_confusion_matrix_rendered(card, report):
    total = sum(map(sum, report["confusion_matrix"]))
    rendered = [line for line in card.splitlines() if line.startswith("| `") and line.count("|") == 9]
    cm_rows = rendered[-7:]
    values = [int(v) for row in cm_rows for v in row.split("|")[2:-1]]
    assert sum(values) == total


def test_calibration_section(card, report):
    assert f"{report['ece_before_temperature_scaling']:.4f}" in card
    assert f"{report['ece_after_temperature_scaling']:.4f}" in card
    assert "T = 1.2000" in card  # deployed fold 1 temperature
    assert "fold 4: 1.5000" in card


def test_pooled_vs_deployed_separation(card):
    section = card[card.index(REQUIRED_SECTIONS[-1]):]
    assert "single fold model (fold 1)" in section
    assert "pool out-of-fold predictions" in section
    assert "`mel` ≥ 0.210" in section
    assert "0.420" in section


def test_partial_run_warning(report, config):
    cfg, cfg_hash = config
    summary = dict(CV_SUMMARY, oof_run_scope="partial_fold_run")
    text = ModelCardGenerator().generate(report, build_metadata(cfg, cfg_hash, summary))
    assert "partial_fold_run" in text


def test_missing_report_keys_rejected(report, config):
    cfg, cfg_hash = config
    bad = {k: v for k, v in report.items() if k != "confusion_matrix"}
    with pytest.raises(ConfigError):
        ModelCardGenerator().generate(bad, build_metadata(cfg, cfg_hash, CV_SUMMARY))


def test_cli_writes_card(tmp_path, report):
    evaluation = tmp_path / "oof_evaluation.json"
    evaluation.write_text(json.dumps(report), encoding="utf-8")
    summary = tmp_path / "cv_summary.json"
    summary.write_text(json.dumps(CV_SUMMARY), encoding="utf-8")
    output = tmp_path / "cards" / "model_card.md"

    model_card_main([
        "--evaluation", str(evaluation),
        "--cv-summary", str(summary),
        "--bundle", str(tmp_path / "missing.pth"),
        "--output", str(output),
    ])
    text = output.read_text(encoding="utf-8")
    assert all(section in text for section in REQUIRED_SECTIONS)
