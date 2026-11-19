"""Committed-attempt training, replayable shuffled cycling and strictly capped smoke updates."""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.cache import identity
from ml.phase3.config import Budget, Config
from ml.phase3.model import Detector
from ml.phase3.transforms import Presentations


class ShuffledCycle:
    """Consume complete seeded permutations, carrying the committed cursor across epochs."""

    def __init__(self, image_ids: list[str], seed: int) -> None:
        if not image_ids or len(set(image_ids)) != len(image_ids):
            raise ValueError("Empty/duplicate cycle membership")
        self.ids = sorted(image_ids)
        self.membership = identity({"ids": self.ids})
        self.rng = np.random.default_rng(seed)
        self.permutation = self.rng.permutation(len(self.ids))
        self.cursor = self.pass_index = self.presentation = 0

    def take(self, count: int) -> list[tuple[str, int]]:
        if count < 1:
            raise ValueError("Positive presentation count required")
        result = []
        for _ in range(count):
            if self.cursor == len(self.ids):
                self.permutation = self.rng.permutation(len(self.ids))
                self.cursor = 0
                self.pass_index += 1
            result.append((self.ids[int(self.permutation[self.cursor])], self.presentation))
            self.cursor += 1
            self.presentation += 1
        return result

    def state_dict(self) -> dict:
        return {
            "membership": self.membership,
            "permutation": self.permutation.copy(),
            "cursor": self.cursor,
            "pass_index": self.pass_index,
            "presentation": self.presentation,
            "generator": copy.deepcopy(self.rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict) -> None:
        if state["membership"] != self.membership:
            raise ValueError("Resume cycle membership mismatch")
        permutation = np.asarray(state["permutation"])
        if (
            not np.array_equal(np.sort(permutation), np.arange(len(self.ids)))
            or not 0 <= state["cursor"] <= len(self.ids)
            or state["presentation"] != state["pass_index"] * len(self.ids) + state["cursor"]
        ):
            raise ValueError("Invalid cycle checkpoint")
        self.permutation = permutation.copy()
        self.cursor, self.pass_index, self.presentation = state["cursor"], state["pass_index"], state["presentation"]
        self.rng.bit_generator.state = copy.deepcopy(state["generator"])


def deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def rng_state() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def resource_check(start: float, budget: Budget, device: torch.device) -> None:
    if time.perf_counter() - start > budget.seconds:
        raise TimeoutError("Stage wall-time budget exceeded")
    if device.type == "cuda" and torch.cuda.max_memory_reserved(device) > budget.max_vram_bytes:
        raise MemoryError("Stage GPU memory budget exceeded")


class Trainer:
    """Two-update smoke only; the research schedule is metadata, never an implicit loop bound."""

    def __init__(
        self, model: Detector, cfg: Config, cycle: ShuffledCycle, checkpoint_identity: str, device: torch.device
    ) -> None:
        self.model, self.cfg, self.cycle, self.device = model, cfg, cycle, device
        self.identity = checkpoint_identity
        self.optimizer = torch.optim.SGD(
            [
                {"params": model.backbone.parameters(), "lr": cfg.backbone_lr},
                {"params": model.head.parameters(), "lr": cfg.head_lr},
            ],
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
            nesterov=cfg.nesterov,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)
        self.scaler = torch.amp.GradScaler(
            device.type, enabled=cfg.amp and device.type == "cuda", init_scale=cfg.amp_initial_scale
        )
        self.successful = self.attempts = self.skipped = self.microbatches = 0
        self.pending = False
        self.history: list[dict] = []

    def state_dict(self) -> dict[str, Any]:
        if self.pending:
            raise RuntimeError("Cannot checkpoint pending accumulation")
        return {
            "schema": 1,
            "identity": self.identity,
            "config_identity": self.cfg.key,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "cycle": self.cycle.state_dict(),
            "rng": rng_state(),
            "successful": self.successful,
            "attempts": self.attempts,
            "skipped": self.skipped,
            "microbatches": self.microbatches,
            "history": self.history,
            "pending_accumulation": False,
        }

    def load_state_dict(self, state: dict) -> None:
        if (
            state.get("schema") != 1
            or state.get("identity") != self.identity
            or state.get("config_identity") != self.cfg.key
            or state.get("pending_accumulation") is not False
        ):
            raise ValueError("Incompatible resume configuration/partition/checkpoint")
        if not 0 <= state["successful"] <= 2 or not 0 <= state["attempts"] <= 4:
            raise ValueError("Invalid smoke resume counters")
        self.cycle.load_state_dict(state["cycle"])
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.successful, self.attempts = state["successful"], state["attempts"]
        self.skipped, self.microbatches = state["skipped"], state["microbatches"]
        self.history = state["history"]
        restore_rng(state["rng"])

    def attempt(
        self, paths: dict[str, Path], name: str, fold: int, start: float, budget: Budget, force_skip: bool = False
    ) -> bool:
        """Consume one full attempt even on AMP overflow; commit only after accumulation is cleared."""
        if budget.stage != "S2" or self.attempts >= 4 or self.successful >= 2:
            raise ValueError("S2 optimizer cap reached or wrong stage")
        resource_check(start, budget, self.device)
        finetune = self.successful >= 1
        self.model.training_phase(finetune)
        # Explicit smoke schedule: one head-only then one fine-tuning update. Never research epochs.
        fine_steps = self.cfg.finetune_epochs * self.cfg.updates_per_epoch
        progress = max(0, self.successful - 1)
        decay = (1 + math.cos(math.pi * progress / fine_steps)) / 2 if finetune else 1.0
        for group, base in zip(self.optimizer.param_groups, (self.cfg.backbone_lr, self.cfg.head_lr), strict=True):
            group["lr"] = self.cfg.cosine_min_lr + (base - self.cfg.cosine_min_lr) * decay
        entries = self.cycle.take(self.cfg.microbatch * self.cfg.accumulation)
        dataset = Presentations(entries, paths, self.cfg, name, fold)
        kwargs: dict[str, Any] = {"prefetch_factor": self.cfg.prefetch} if self.cfg.workers else {}
        loader = DataLoader(
            dataset,
            batch_size=self.cfg.microbatch,
            shuffle=False,
            num_workers=self.cfg.workers,
            pin_memory=self.cfg.pin_memory and self.device.type == "cuda",
            **kwargs,
        )
        self.optimizer.zero_grad(set_to_none=True)
        self.pending = True
        losses = []
        for batch in loader:
            resource_check(start, budget, self.device)
            views = batch["views"].flatten(0, 1).to(self.device)
            labels = batch["labels"].flatten().to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.scaler.is_enabled()):
                loss = nn.functional.cross_entropy(self.model(views), labels) / self.cfg.accumulation
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            self.scaler.scale(loss).backward()
            self.microbatches += 1
            losses.append(float(loss.detach().cpu()) * self.cfg.accumulation)
        self.scaler.unscale_(self.optimizer)
        finite = all(torch.isfinite(p.grad).all().item() for p in self.model.parameters() if p.grad is not None)
        if not finite and not self.scaler.is_enabled():
            raise ValueError("Nonfinite gradients outside AMP")
        if force_skip:
            # Unit-test fault injection only; production CLI never exposes it.
            if self.scaler.is_enabled():
                self.scaler.update()
        else:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        success = bool(finite and not force_skip)
        self.attempts += 1
        if success:
            self.successful += 1
            self.scheduler.step()
        else:
            self.skipped += 1
        self.optimizer.zero_grad(set_to_none=True)
        self.pending = False
        self.history.append(
            {
                "attempt": self.attempts,
                "success": success,
                "finetune": finetune,
                "loss": float(np.mean(losses)),
                "presentations": len(entries),
                "views": 3 * len(entries),
            }
        )
        resource_check(start, budget, self.device)
        return success

    def run(self, paths: dict[str, Path], name: str, fold: int, budget: Budget, commit: Callable[[dict], None]) -> None:
        start = time.perf_counter()
        while self.successful < 2 and self.attempts < 4:
            self.attempt(paths, name, fold, start, budget)
            commit(self.state_dict())
        if self.successful != 2:
            raise RuntimeError("Two successful updates not reached within four attempts")
