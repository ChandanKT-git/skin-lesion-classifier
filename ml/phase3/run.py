"""Explicit single-stage CLI. No research mode, automatic chaining or later-phase imports."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from ml.phase3.config import Budget, Config
from ml.phase3.records import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["S0", "S1", "S2", "S3", "S4"])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initialization", type=Path)
    parser.add_argument("--s0", type=Path)
    parser.add_argument("--s1", type=Path)
    parser.add_argument("--s2", type=Path)
    parser.add_argument("--s3", type=Path, nargs="+")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--max-vram-bytes", type=int, default=3_000_000_000)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/isic2019/fold_manifest.csv"))
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--data-root", type=Path, default=Path("data/raw/isic2019"))
    parser.add_argument("--fold", type=int)
    parser.add_argument("--class-name")
    parser.add_argument("--ids", type=Path, help="JSON array of explicitly selected fit IDs; NV IDs in S4")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.download and args.stage != "S0":
        parser.error("Only explicit S0 may download")
    if args.resume and args.stage != "S2":
        parser.error("Only explicit S2 may resume")
    # Keep all outputs inside the isolated root, never Phase 1/2 locations.
    root = Path("runs/phase3").resolve()
    if not args.out.resolve().is_relative_to(root) or args.out.resolve() == root:
        parser.error("--out must be a stage directory strictly under runs/phase3")
    try:
        cfg = Config(**json.loads(args.config.read_text())) if args.config else Config()
        if cfg.mode != "smoke":
            parser.error("S0-S4 accept smoke mode only; use the explicit research orchestrator")
        budget = Budget(args.stage, args.seconds, args.max_vram_bytes)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        from ml.phase3 import stages
        from ml.phase3.partitions import read_partition
        from ml.phase3.training import deterministic

        deterministic(cfg.seed)
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA unavailable; no automatic CPU fallback")
        if args.stage == "S0":
            if args.initialization is None:
                raise ValueError("S0 requires --initialization")
            hit = stages.stage_s0(cfg, budget, args.initialization, args.out, device, args.download)
        else:
            if args.fold is None or args.ids is None or args.manifest_sha256 is None:
                raise ValueError("Explicit fold, ID list and approved manifest SHA-256 required")
            partition = read_partition(args.manifest, args.manifest_sha256, args.data_root, args.fold)
            ids = json.loads(args.ids.read_text())
            if not isinstance(ids, list) or not all(isinstance(item, str) for item in ids):
                raise ValueError("--ids must contain a JSON string array")
            if args.stage == "S4":
                hit = stages.stage_s4(cfg, budget, args.s3 or [], ids, partition, args.out)
            else:
                if not args.s0 or not args.initialization or not args.class_name:
                    raise ValueError("S1--S3 require --s0, --initialization and --class-name")
                if args.stage == "S1":
                    hit = stages.stage_s1(
                        cfg,
                        budget,
                        args.initialization,
                        args.s0,
                        args.out,
                        device,
                        partition,
                        ids,
                        args.class_name,
                        args.data_root,
                    )
                elif args.stage == "S2":
                    if not args.s1:
                        raise ValueError("S2 requires a passing --s1 probe")
                    hit = stages.stage_s2(
                        cfg,
                        budget,
                        args.initialization,
                        args.s0,
                        args.s1,
                        args.out,
                        device,
                        partition,
                        ids,
                        args.class_name,
                        args.data_root,
                        args.resume,
                    )
                else:
                    if not args.s2:
                        raise ValueError("S3 requires an explicit --s2 checkpoint artifact")
                    hit = stages.stage_s3(
                        cfg,
                        budget,
                        args.initialization,
                        args.s0,
                        args.s2,
                        args.out,
                        device,
                        partition,
                        ids,
                        args.class_name,
                        args.data_root,
                    )
        logging.info(json.dumps({"stage": args.stage, "status": "PASS", "verified_cache_hit": hit}))
        return 0
    except Exception as exc:
        # Failure is explicit and never dispatches another stage. Existing outputs are preserved.
        failure = {"stage": args.stage, "status": "FAIL", "error_type": type(exc).__name__, "error": str(exc)}
        logging.exception(json.dumps(failure))
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "failure.json"
        if not path.exists():
            write_json(path, failure)
        return 1


if __name__ == "__main__":
    sys.exit(main())
