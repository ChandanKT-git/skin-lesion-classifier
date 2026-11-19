"""Bounded, locked recovery slots for trusted, committed research checkpoints.

This store is not an execution entry point. Checkpoints contain pickle and must
only be opened from a trusted store. A digest detects corruption, not malice.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import IO, Any, cast

import numpy as np
import torch

from ml.phase3_research.policy import (
    CHECKPOINT_DISK_RESERVE,
    CHECKPOINT_RETAINED_SLOTS,
    CHECKPOINT_SLOT_LIMIT,
    CHECKPOINT_TEMP_SLOTS,
)

MAGIC = b"P3RCP01\n"
HEADER = len(MAGIC) + 64 + 1
OWNER = b'{"format":"phase3-research-recovery-v2"}\n'
TAILS = {"MEL", "BCC", "BKL", "AKIEC", "SCC", "VASC", "DF"}
IDENTITIES = ("identity", "config_identity", "manifest_sha256", "fit_identity", "initialization_sha256",
              "implementation_identity", "runtime_identity")


class StoreBusy(RuntimeError):
    """Another process holds the store lock."""


class InvalidCheckpoint(ValueError):
    """A slot or checkpoint failed integrity or compatibility checks."""


def validate_metadata(metadata: dict[str, Any]) -> None:
    if not isinstance(metadata, dict) or set(metadata) != {*IDENTITIES, "outer_fold", "class_name"}:
        raise InvalidCheckpoint("Incomplete checkpoint metadata")
    for key in IDENTITIES:
        value = metadata[key]
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise InvalidCheckpoint(f"Invalid {key}")
    if type(metadata["outer_fold"]) is not int or metadata["outer_fold"] not in range(5):
        raise InvalidCheckpoint("Invalid outer fold")
    if metadata["class_name"] not in TAILS:
        raise InvalidCheckpoint("Invalid detector class")


def validate_state(state: dict[str, Any], metadata: dict[str, Any]) -> None:
    """Check structural completeness and committed-attempt accounting without loading a model."""
    if not isinstance(state, dict) or state.get("schema") != "research-1":
        raise InvalidCheckpoint("Invalid research state schema")
    if any(state.get(key) != metadata[key] for key in ("identity", "config_identity")):
        raise InvalidCheckpoint("Incompatible trainer identity")
    if state.get("pending_accumulation") is not False:
        raise InvalidCheckpoint("Pending accumulation cannot be committed")
    raw_counters = [state.get(k) for k in ("successful", "attempts", "skipped", "microbatches")]
    if any(type(value) is not int or value < 0 for value in raw_counters):
        raise InvalidCheckpoint("Invalid counters")
    successful, attempts, skipped, microbatches = cast(tuple[int, int, int, int], tuple(raw_counters))
    if successful > 25600 or attempts != successful + skipped or microbatches != attempts * 8:
        raise InvalidCheckpoint("Inconsistent committed-attempt counters")
    if not isinstance(state.get("history"), list) or len(state["history"]) != attempts:
        raise InvalidCheckpoint("Missing attempt history")
    successes = 0
    for number, event in enumerate(state["history"], 1):
        if (not isinstance(event, dict) or event.get("attempt") != number
                or type(event.get("success")) is not bool or type(event.get("finetune")) is not bool
                or event.get("finetune") != (successes >= 5120)
                or event.get("presentations") != 16 or event.get("views") != 48
                or not isinstance(event.get("loss"), (int, float)) or not np.isfinite(event["loss"])):
            raise InvalidCheckpoint("Invalid attempt history")
        successes += event["success"]
    if successes != successful:
        raise InvalidCheckpoint("History does not match successful count")
    for key in ("model", "optimizer", "scheduler", "scaler", "cycle", "rng"):
        if not isinstance(state.get(key), dict) or not state[key]:
            raise InvalidCheckpoint(f"Missing {key} state")
    optimizer = state["optimizer"]
    if (not {"state", "param_groups"} <= optimizer.keys() or not isinstance(optimizer["state"], dict)
            or not isinstance(optimizer["param_groups"], list) or len(optimizer["param_groups"]) != 2
            or any(not isinstance(group, dict) or not {"params", "lr"} <= group.keys()
                   for group in optimizer["param_groups"])):
        raise InvalidCheckpoint("Incomplete optimizer state")
    if state["scheduler"].get("last_epoch") != successful or not {
        "scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"
    } <= state["scaler"].keys():
        raise InvalidCheckpoint("Incomplete scheduler or AMP scaler state")
    if (not {"python", "numpy", "torch", "cuda"} <= state["rng"].keys()
            or any(state["rng"][key] is None for key in ("python", "numpy", "torch"))
            or not isinstance(state["rng"]["cuda"], list) or not state["rng"]["cuda"]):
        raise InvalidCheckpoint("Incomplete RNG state")
    cycle = state["cycle"]
    if not {"membership", "permutation", "cursor", "pass_index", "presentation", "generator"} <= cycle.keys():
        raise InvalidCheckpoint("Incomplete data-stream state")
    permutation = np.asarray(cycle["permutation"])
    n = len(permutation) if permutation.ndim == 1 else 0
    if (not n or not np.array_equal(np.sort(permutation), np.arange(n))
            or type(cycle["cursor"]) is not int or not 0 <= cycle["cursor"] <= n
            or type(cycle["pass_index"]) is not int or cycle["pass_index"] < 0
            or cycle["presentation"] != cycle["pass_index"] * n + cycle["cursor"]
            or cycle["presentation"] != attempts * 16
            or not isinstance(cycle["membership"], str) or len(cycle["membership"]) != 64
            or not isinstance(cycle["generator"], dict) or not cycle["generator"]):
        raise InvalidCheckpoint("Invalid data-stream cursor")


class _LimitedWriter:
    def __init__(self, handle: Any, limit: int):
        self.handle, self.limit = handle, limit
        self.exceeded = False

    def write(self, data: bytes) -> int:
        if self.handle.tell() + len(data) > self.limit:
            self.exceeded = True
            raise OSError("Checkpoint exceeds slot limit")
        return self.handle.write(data)

    def flush(self) -> None:
        self.handle.flush()

    def tell(self) -> int:
        return self.handle.tell()


class RecoveryStore:
    """Two slots and one temporary file in a dedicated, owned, single-writer directory."""

    SLOT_LIMIT = CHECKPOINT_SLOT_LIMIT  # Includes header.
    DISK_RESERVE = CHECKPOINT_DISK_RESERVE
    MAX_STORE_BYTES = (CHECKPOINT_RETAINED_SLOTS + CHECKPOINT_TEMP_SLOTS) * SLOT_LIMIT + len(OWNER) + 1

    def __init__(self, root: Path, metadata: dict[str, Any]) -> None:
        validate_metadata(metadata)
        self.metadata = dict(metadata)
        self.root = Path(root)
        try:
            self.root.mkdir(parents=False)
        except FileExistsError:
            if not self.root.is_dir() or self.root.is_symlink():
                raise ValueError("Invalid store directory") from None
        else:
            with (self.root / "owner.json").open("xb") as handle:
                handle.write(OWNER)
                handle.flush()
                os.fsync(handle.fileno())
            with (self.root / "writer.lock").open("xb") as handle:
                handle.write(b"0")
                handle.flush()
                os.fsync(handle.fileno())
        if (self.root / "owner.json").is_symlink() or (self.root / "owner.json").read_bytes() != OWNER:
            raise ValueError("Directory is not a v2 research recovery store")

    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        path = self.root / "writer.lock"
        if path.is_symlink():
            raise ValueError("Invalid lock file")
        with path.open("r+b") as handle:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise StoreBusy("Recovery store is locked") from exc
            else:
                import fcntl

                try:
                    operation = fcntl.LOCK_EX | fcntl.LOCK_NB  # type: ignore[attr-defined]
                    fcntl.flock(handle.fileno(), operation)  # type: ignore[attr-defined]
                except BlockingIOError as exc:
                    raise StoreBusy("Recovery store is locked") from exc
            try:
                yield
            finally:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]

    def _slot(self, slot: int) -> Path:
        if slot not in (0, 1):
            raise ValueError("Invalid recovery slot")
        path = self.root / f"slot{slot}.pt"
        if path.is_symlink():
            raise InvalidCheckpoint("Slot is a symbolic link")
        return path

    def _read(self, slot: int) -> dict[str, Any]:
        return self._read_path(self._slot(slot))

    def _read_path(self, path: Path) -> dict[str, Any]:
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            header = handle.read(HEADER)
            if size <= HEADER or size > self.SLOT_LIMIT or not header.startswith(MAGIC) or header[-1:] != b"\n":
                raise InvalidCheckpoint("Invalid checkpoint envelope")
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest().encode("ascii") != header[len(MAGIC):-1]:
                raise InvalidCheckpoint("Checkpoint checksum mismatch")
            handle.seek(HEADER)
            try:
                envelope = torch.load(handle, map_location="cpu", weights_only=False)
            except Exception as exc:
                raise InvalidCheckpoint("Unreadable checkpoint payload") from exc
        if not isinstance(envelope, dict) or set(envelope) != {"metadata", "state"}:
            raise InvalidCheckpoint("Invalid payload")
        try:
            validate_metadata(envelope["metadata"])
            if envelope["metadata"] != self.metadata:
                raise InvalidCheckpoint("Checkpoint metadata mismatch")
            validate_state(envelope["state"], self.metadata)
        except (KeyError, TypeError, IndexError) as exc:
            raise InvalidCheckpoint("Malformed checkpoint state") from exc
        return envelope["state"]

    def read(self, slot: int) -> dict[str, Any]:
        with self._lock():
            return self._read(slot)

    def _valid_slots(self) -> list[tuple[int, int, dict[str, Any]]]:
        result = []
        for slot in (0, 1):
            try:
                state = self._read(slot)
            except (FileNotFoundError, InvalidCheckpoint):
                continue
            result.append((state["attempts"], slot, state))
        return result

    def recover(self) -> tuple[int, dict[str, Any]]:
        """Return latest valid compatible slot; caller can report the selected attempt."""
        with self._lock():
            valid = self._valid_slots()
            if not valid:
                raise InvalidCheckpoint("No valid compatible checkpoint")
            _, slot, state = max(valid, key=lambda item: (item[0], item[1]))
            return slot, state

    def commit(self, state: dict[str, Any]) -> None:
        validate_state(state, self.metadata)
        with self._lock():
            valid = self._valid_slots()
            if not valid and any(self._slot(i).exists() for i in (0, 1)):
                raise InvalidCheckpoint("Existing slots are invalid; refuse replacement")
            if valid and state["attempts"] <= max(item[0] for item in valid):
                raise InvalidCheckpoint("Checkpoint attempts must increase")
            occupied = {item[1] for item in valid}
            slot = next((i for i in (0, 1) if i not in occupied), min(valid)[1] if valid else 0)
            target = self._slot(slot)
            temp = self.root / "checkpoint.tmp"
            if temp.is_symlink():
                raise InvalidCheckpoint("Temporary checkpoint is a symbolic link")
            # This fixed name is reserved exclusively for this store; never remove other files.
            if temp.exists():
                temp.unlink()
            if shutil.disk_usage(self.root).free < self.SLOT_LIMIT + self.DISK_RESERVE:
                raise OSError("Insufficient free disk for checkpoint and reserve")
            try:
                with temp.open("xb+") as handle:
                    handle.write(MAGIC + b"0" * 64 + b"\n")
                    writer = _LimitedWriter(handle, self.SLOT_LIMIT)
                    try:
                        torch.save({"metadata": self.metadata, "state": state}, cast(IO[bytes], writer))
                    except (OSError, RuntimeError) as exc:
                        if writer.exceeded:
                            raise OSError("Checkpoint exceeds slot limit") from exc
                        raise
                    handle.flush()
                    os.fsync(handle.fileno())
                    handle.seek(HEADER)
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
                    handle.seek(len(MAGIC))
                    handle.write(digest.hexdigest().encode("ascii"))
                    handle.flush()
                    os.fsync(handle.fileno())
                # Verify checksum and state before replacing any slot.
                check = self._read_path(temp)
                if check["attempts"] != state["attempts"]:
                    raise InvalidCheckpoint("Temporary checkpoint counter mismatch")
                os.replace(temp, target)
                self._read(slot)
            finally:
                if temp.exists():
                    temp.unlink()
