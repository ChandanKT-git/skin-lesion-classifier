"""Fail-closed, pre-allocation resource checks; imports no torch/CUDA modules."""

from __future__ import annotations

import ctypes
import multiprocessing
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ml.phase3_research.policy import (
    CHECKPOINT_DISK_RESERVE,
    CHECKPOINT_RETAINED_SLOTS,
    CHECKPOINT_SLOT_LIMIT,
    CHECKPOINT_TEMP_SLOTS,
    FREE_VRAM_FLOOR_BYTES,
    RAM_FLOOR_BYTES,
)


class PreflightError(RuntimeError):
    """A required resource measurement failed, was invalid, or missed its floor."""


@dataclass(frozen=True)
class ResourcePolicy:
    available_ram_floor: int = RAM_FLOOR_BYTES
    free_vram_floor: int = FREE_VRAM_FLOOR_BYTES
    expected_checkpoint_bytes: int = CHECKPOINT_SLOT_LIMIT
    checkpoint_slot_limit: int = CHECKPOINT_SLOT_LIMIT
    disk_reserve_bytes: int = CHECKPOINT_DISK_RESERVE
    retained_slots: int = CHECKPOINT_RETAINED_SLOTS
    temporary_slots: int = CHECKPOINT_TEMP_SLOTS

    def __post_init__(self) -> None:
        if self.available_ram_floor < RAM_FLOOR_BYTES or self.free_vram_floor < FREE_VRAM_FLOOR_BYTES:
            raise ValueError("Resource thresholds cannot be lower than approved 8 GiB RAM / 2 GiB free VRAM")
        if not 0 < self.expected_checkpoint_bytes <= self.checkpoint_slot_limit <= CHECKPOINT_SLOT_LIMIT:
            raise ValueError("Expected checkpoint size must be positive and within the established slot cap")
        if self.disk_reserve_bytes < CHECKPOINT_DISK_RESERVE:
            raise ValueError("Disk reserve cannot be lower than the established 64 MiB reserve")
        if self.retained_slots != CHECKPOINT_RETAINED_SLOTS or self.temporary_slots != CHECKPOINT_TEMP_SLOTS:
            raise ValueError("Checkpoint retention must preserve the established two-slot plus one-temp policy")


@dataclass(frozen=True)
class ResourceSnapshot:
    total_ram_bytes: int
    available_ram_bytes: int
    free_vram_bytes: int
    free_disk_bytes: int
    required_ram_bytes: int
    required_vram_bytes: int
    required_disk_bytes: int
    expected_checkpoint_bytes: int
    retained_slots: int
    temporary_slots: int
    workers: int
    process_start_method: str


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def windows_memory() -> tuple[int, int]:
    """Return total and available physical bytes from GlobalMemoryStatusEx."""
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    except (AttributeError, OSError) as exc:
        raise PreflightError("GlobalMemoryStatusEx is unavailable") from exc
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    call = kernel32.GlobalMemoryStatusEx
    call.argtypes = [ctypes.POINTER(_MemoryStatus)]
    call.restype = ctypes.c_int
    if not call(ctypes.byref(status)):
        raise PreflightError(f"GlobalMemoryStatusEx failed (WinError {ctypes.get_last_error()})")
    total, available = int(status.ullTotalPhys), int(status.ullAvailPhys)
    if total <= 0 or available <= 0 or available > total:
        raise PreflightError("GlobalMemoryStatusEx returned an invalid physical RAM measurement")
    return total, available


def nvidia_smi_free_vram(gpu_index: int = 0) -> int:
    """Read free VRAM using nvidia-smi without importing torch or initializing CUDA."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        values = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        mib = int(values[gpu_index])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise PreflightError(f"Unable to measure free VRAM for GPU index {gpu_index}") from exc
    if mib <= 0:
        raise PreflightError("nvidia-smi returned invalid free VRAM")
    return mib * 1024**2


def _existing_directory(path: Path) -> Path:
    candidate = path if path.exists() else path.parent
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    if not candidate.is_dir() or candidate.is_symlink():
        raise PreflightError("Checkpoint location has no safe existing directory for disk measurement")
    return candidate


def run_preflight(
    *,
    store_path: Path,
    workers: int,
    resume: bool,
    policy: ResourcePolicy | None = None,
    ram_provider: Callable[[], tuple[int, int]] = windows_memory,
    vram_provider: Callable[[], int] = nvidia_smi_free_vram,
    disk_provider: Callable[[Path], int] = lambda path: shutil.disk_usage(path).free,
    start_method_provider: Callable[[], str] = lambda: multiprocessing.get_context().get_start_method(),
) -> ResourceSnapshot:
    """Measure and validate resources before model, worker, or CUDA allocation."""
    if type(workers) is not int or workers < 0 or type(resume) is not bool:
        raise PreflightError("Invalid worker count or fresh/resume selection")
    policy = policy or ResourcePolicy()
    try:
        total_ram, available_ram = ram_provider()
        free_vram = vram_provider()
        directory = _existing_directory(Path(store_path))
        free_disk = disk_provider(directory)
        start_method = start_method_provider()
    except PreflightError:
        raise
    except Exception as exc:
        raise PreflightError(f"Resource measurement unavailable: {exc}") from exc

    numeric = (total_ram, available_ram, free_vram, free_disk)
    if any(type(value) is not int or value <= 0 for value in numeric) or available_ram > total_ram:
        raise PreflightError(
            f"Invalid resource measurement: RAM={total_ram}/{available_ram}, "
            f"VRAM={free_vram}, disk={free_disk}"
        )
    if not isinstance(start_method, str) or not start_method:
        raise PreflightError("Process-start method measurement unavailable")

    checkpoint_slots = policy.temporary_slots + (0 if resume else policy.retained_slots)
    required_disk = checkpoint_slots * policy.expected_checkpoint_bytes + policy.disk_reserve_bytes
    snapshot = ResourceSnapshot(
        total_ram_bytes=total_ram,
        available_ram_bytes=available_ram,
        free_vram_bytes=free_vram,
        free_disk_bytes=free_disk,
        required_ram_bytes=policy.available_ram_floor,
        required_vram_bytes=policy.free_vram_floor,
        required_disk_bytes=required_disk,
        expected_checkpoint_bytes=policy.expected_checkpoint_bytes,
        retained_slots=policy.retained_slots,
        temporary_slots=policy.temporary_slots,
        workers=workers,
        process_start_method=start_method,
    )
    failures = []
    if available_ram < policy.available_ram_floor:
        failures.append(f"available RAM {available_ram} < required {policy.available_ram_floor} bytes")
    if free_vram < policy.free_vram_floor:
        failures.append(f"free VRAM {free_vram} < required {policy.free_vram_floor} bytes")
    if free_disk < required_disk:
        failures.append(f"free disk {free_disk} < required {required_disk} bytes")
    if failures:
        raise PreflightError("Resource preflight blocked: " + "; ".join(failures))
    return snapshot
