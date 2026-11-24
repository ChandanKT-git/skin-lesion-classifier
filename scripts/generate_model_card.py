"""Generate artifacts/model_cards/model_card.md from OOF metrics."""

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from skin_lesion.config.manager import ConfigManager
from skin_lesion.evaluation.model_card import ModelCardGenerator, build_metadata
from skin_lesion.model.bundle import load_bundle


def main(argv: Optional[Sequence[str]] = None) -> Path:
    parser = argparse.ArgumentParser(description="Generate the Markdown model card.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--evaluation", default="artifacts/baseline/reports/oof_evaluation.json")
    parser.add_argument("--cv-summary", default="artifacts/baseline/reports/cv_summary.json")
    parser.add_argument("--bundle", default="artifacts/baseline/bundles/model_bundle.pth")
    parser.add_argument("--output", default="artifacts/baseline/model_cards/model_card.md")
    args = parser.parse_args(argv)

    cfg_manager = ConfigManager(args.config)
    config = cfg_manager.load()

    evaluation_path = Path(args.evaluation)
    if not evaluation_path.is_file():
        raise SystemExit(f"Evaluation report not found: {evaluation_path}. Run scripts/evaluate.py first.")
    report = json.loads(evaluation_path.read_text(encoding="utf-8"))

    summary_path = Path(args.cv_summary)
    cv_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    bundle = load_bundle(args.bundle) if Path(args.bundle).is_file() else None

    metadata = build_metadata(config, cfg_manager.config_hash, cv_summary, bundle)
    generator = ModelCardGenerator(high_risk_classes=config["evaluation"]["high_risk_classes"])
    output = generator.write(report, metadata, args.output)
    print(f"Saved model card to {output}")
    return output


if __name__ == "__main__":
    main()
