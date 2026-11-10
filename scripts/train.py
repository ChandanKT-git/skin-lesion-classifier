"""Offline ML pipeline: load HAM10000, grouped CV, train DINOv2, export bundle."""

from pathlib import Path


def main() -> None:
    config_path = Path("configs/config.yaml")
    print(f"Training entry point. Config: {config_path.resolve()}")
    print("Implement HAM10000Loader -> GroupedSplitGenerator -> DINOv2Trainer next.")


if __name__ == "__main__":
    main()
