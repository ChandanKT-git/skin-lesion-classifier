"""Successful-update scheduling and committed-attempt recovery for research detectors."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ml.cache import identity
from ml.phase3.config import Config, detector_seed, seed_for
from ml.phase3.model import Detector
from ml.phase3.training import ShuffledCycle, Trainer, restore_rng
from ml.phase3.transforms import Presentations
from ml.phase3_research.checkpoints import InvalidCheckpoint, RecoveryStore, validate_state

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResearchBudget:
    attempts_per_epoch: int
    seconds: float
    max_vram_bytes: int

    def __post_init__(self) -> None:
        if type(self.attempts_per_epoch) is not int or self.attempts_per_epoch < 256:
            raise ValueError("Research attempt limit must be an integer of at least 256 per epoch")
        if not math.isfinite(self.seconds) or self.seconds <= 0 or self.max_vram_bytes <= 0:
            raise ValueError("Positive finite research resource limits required")

    def check(self, start: float, device: torch.device) -> None:
        if time.perf_counter() - start >= self.seconds:
            raise TimeoutError("Research wall-time budget exceeded")
        if device.type == "cuda" and torch.cuda.max_memory_reserved(device) > self.max_vram_bytes:
            raise MemoryError("Research reserved VRAM budget exceeded")


def config_identity(cfg: Config, budget: ResearchBudget) -> str:
    return identity({"mode": "research", "method": cfg.record(), "attempts_per_epoch": budget.attempts_per_epoch})


class ResearchTrainer(Trainer):
    """Reuse shared optimizer/scaler state layout with an independent research loop."""

    UPDATES_PER_EPOCH = 256
    WARMUP = 20 * UPDATES_PER_EPOCH
    FINETUNE = 80 * UPDATES_PER_EPOCH
    TOTAL = WARMUP + FINETUNE

    @classmethod
    def lr_factor(cls, successful: int) -> float:
        progress = max(0, min(cls.FINETUNE, successful - cls.WARMUP))
        return (1 + math.cos(math.pi * progress / cls.FINETUNE)) / 2

    def __init__(
        self, model: Detector, cfg: Config, cycle: ShuffledCycle, store: RecoveryStore,
        device: torch.device, budget: ResearchBudget,
    ) -> None:
        if cfg != Config.research():
            raise ValueError("Research configuration must match approved Gate B defaults")
        if store.metadata["config_identity"] != config_identity(cfg, budget):
            raise ValueError("Research store configuration fingerprint mismatch")
        super().__init__(model, cfg, cycle, store.metadata["identity"], device)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, self.lr_factor)
        self.store, self.budget = store, budget
        self.epoch_attempts = 0
        self.failed = False
        self.started = False
        self.stepped = False
        self.optimizer.register_step_post_hook(self._record_step)

    def _record_step(self, *_: Any) -> None:
        self.stepped = True

    def progress(self) -> dict[str, Any]:
        epoch, updates = divmod(self.successful, self.UPDATES_PER_EPOCH)
        stage = "complete" if self.successful == self.TOTAL else "A" if self.successful < self.WARMUP else "B"
        return {
            "stage": stage, "completed_epochs": epoch, "epoch_updates": updates,
            "epoch_attempts": self.epoch_attempts, "attempts": self.attempts,
            "successful": self.successful, "skipped": self.skipped,
            "presentations": self.cycle.presentation, "views": self.cycle.presentation * 3,
        }

    def state_dict(self) -> dict[str, Any]:
        if self.failed:
            raise RuntimeError("Research trainer failed. Recover with a fresh trainer.")
        return {
            **super().state_dict(),
            "schema": "research-1",
            "config_identity": self.store.metadata["config_identity"],
            "configuration": self.configuration(),
            "progress": self.progress(),
            "ordered_ids": self.cycle.ids.copy(),
        }

    def configuration(self) -> dict[str, Any]:
        return {"mode": "research", "method": self.cfg.record(), "attempts_per_epoch": self.budget.attempts_per_epoch}

    def load_state_dict(self, state: dict) -> None:
        validate_state(state, self.store.metadata)
        if state.get("configuration") != self.configuration():
            raise InvalidCheckpoint("Research configuration does not match the checkpoint")
        if state.get("ordered_ids") != self.cycle.ids:
            raise InvalidCheckpoint("Research ordered fit membership mismatch")
        successful = epoch_attempts = 0
        for event in state["history"]:
            epoch_attempts += 1
            if successful == self.TOTAL or epoch_attempts > self.budget.attempts_per_epoch:
                raise InvalidCheckpoint("Research attempt history exceeds schedule or epoch limit")
            if event["success"]:
                successful += 1
                if successful % self.UPDATES_PER_EPOCH == 0:
                    epoch_attempts = 0
        expected_lrs = [base * self.lr_factor(successful) for base in (self.cfg.backbone_lr, self.cfg.head_lr)]
        if [group["lr"] for group in state["optimizer"]["param_groups"]] != expected_lrs:
            raise InvalidCheckpoint("Research optimizer rates disagree with successful-update schedule")
        if state["scheduler"].get("_last_lr") != expected_lrs:
            raise InvalidCheckpoint("Research scheduler rates disagree with successful-update schedule")
        if len(state["rng"]["cuda"]) != torch.cuda.device_count():
            raise InvalidCheckpoint("Research checkpoint CUDA RNG device count mismatch")
        self.cycle.load_state_dict(state["cycle"])
        self.successful, self.attempts, self.skipped = successful, state["attempts"], state["skipped"]
        self.microbatches, self.epoch_attempts = state["microbatches"], epoch_attempts
        if state.get("progress") != self.progress():
            raise InvalidCheckpoint("Research epoch, stage or presentation counters disagree with history")
        self.model.load_state_dict(state["model"], strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.history = state["history"]
        restore_rng(state["rng"])

    def _attempt(self, paths: dict[str, Path], start: float) -> None:
        if self.epoch_attempts >= self.budget.attempts_per_epoch:
            raise RuntimeError(
                f"Epoch {self.successful // self.UPDATES_PER_EPOCH + 1} exhausted its attempt limit "
                f"with {self.successful % self.UPDATES_PER_EPOCH}/256 successful updates"
            )
        self.budget.check(start, self.device)
        self.pending = True
        finetune = self.successful >= self.WARMUP
        self.model.training_phase(finetune)
        entries = self.cycle.take(self.cfg.microbatch * self.cfg.accumulation)
        name, fold = self.store.metadata["class_name"], self.store.metadata["outer_fold"]
        dataset = Presentations(entries, paths, self.cfg, name, fold)
        # Iterator construction draws a worker base seed. Keep that draw out of model RNG.
        loader_rng = torch.Generator().manual_seed(
            seed_for(detector_seed(self.cfg, fold, name), self.attempts, "loader")
        )
        loader = DataLoader(
            dataset, batch_size=self.cfg.microbatch, shuffle=False, num_workers=self.cfg.workers,
            pin_memory=self.cfg.pin_memory, prefetch_factor=self.cfg.prefetch, generator=loader_rng,
        )
        self.optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in loader:
            self.budget.check(start, self.device)
            views = batch["views"].flatten(0, 1).to(self.device)
            labels = batch["labels"].flatten().to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.scaler.is_enabled()):
                loss = nn.functional.cross_entropy(self.model(views), labels) / self.cfg.accumulation
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite research training loss")
            self.scaler.scale(loss).backward()
            losses.append(float(loss.detach().cpu()) * self.cfg.accumulation)
        if len(losses) != self.cfg.accumulation:
            raise RuntimeError("Incomplete research accumulation")
        self.budget.check(start, self.device)
        self.stepped = False
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.attempts += 1
        self.epoch_attempts += 1
        self.microbatches += len(losses)
        if self.stepped:
            self.successful += 1
            self.scheduler.step()
            if self.successful % self.UPDATES_PER_EPOCH == 0:
                self.epoch_attempts = 0
        else:
            self.skipped += 1
        self.history.append({
            "attempt": self.attempts, "success": self.stepped, "finetune": finetune,
            "loss": float(np.mean(losses)), "presentations": len(entries), "views": 3 * len(entries),
        })
        self.pending = False

    def attempt(self, *_: Any, **__: Any) -> bool:
        raise RuntimeError("Research attempts must run through committed orchestration")

    def run(self, *args: Any, **kwargs: Any) -> None:
        self.run_committed(*args, **kwargs)

    def run_committed(self, paths: dict[str, Path], *, resume: bool, start: float) -> None:
        if self.started:
            raise RuntimeError("Use a fresh research trainer for each invocation")
        self.started = True
        try:
            self.budget.check(start, self.device)
            if set(paths) != set(self.cycle.ids):
                raise ValueError("Research paths must match exact class fit membership")
            if resume:
                try:
                    slot, state = self.store.recover()
                except InvalidCheckpoint as exc:
                    raise InvalidCheckpoint(
                        f"{exc} in {self.store.root}. Verify the fold, class, inputs, configuration and runtime "
                        "against the original run, and inspect both recovery slots."
                    ) from exc
                try:
                    self.load_state_dict(state)
                    LOG.info("Recovered research attempt %d from slot %d in %s", self.attempts, slot, self.store.root)
                except (ValueError, RuntimeError, KeyError, TypeError) as exc:
                    raise InvalidCheckpoint(f"Cannot restore research attempt {state['attempts']}: {exc}") from exc
                finally:
                    del state
            else:
                # Publishes attempt zero and rejects pre-existing committed attempts.
                self.store.commit(self.state_dict())
            while self.successful < self.TOTAL:
                self._attempt(paths, start)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                self.store.commit(self.state_dict())
                self.budget.check(start, self.device)
        except BaseException:
            self.failed = True
            raise
