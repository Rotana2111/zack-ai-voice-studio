"""Hardware detection and thread-safe CPU, RAM, GPU, VRAM, CUDA, and FFmpeg monitoring."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

from app.core.paths import find_ffmpeg

_CACHE_TTL_SEC = 2.0
_CACHE_LOCK = threading.RLock()
_LAST_SNAPSHOT: Optional["HardwareSnapshot"] = None
_LAST_SNAPSHOT_TIME: float = 0.0
_LAST_PREF: str = ""
_TORCH_CUDA_VER_CHECKED: bool = False
_TORCH_CUDA_VER: str = "N/A"
_FFMPEG_AVAILABLE: Optional[bool] = None


@dataclass
class HardwareSnapshot:
    os_name: str
    cpu_count: int
    cpu_percent: float
    ram_total_gb: float
    ram_used_gb: float
    ram_percent: float
    gpu_available: bool
    gpu_name: str
    gpu_util_percent: float
    vram_total_gb: float
    vram_used_gb: float
    vram_free_gb: float
    cuda_version: str
    ffmpeg_available: bool
    recommended_device: str
    recommended_dtype: str


def _read_ram_fallback() -> tuple[float, float]:
    """Read RAM without psutil using OS-native interfaces."""
    try:
        if platform.system() == "Linux" and os.path.exists("/proc/meminfo"):
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split(":")
                    if len(parts) == 2:
                        val = int(parts[1].strip().split()[0])
                        info[parts[0]] = val
            total_gb = info.get("MemTotal", 0) / (1024 * 1024)
            avail_gb = info.get("MemAvailable", info.get("MemFree", 0)) / (1024 * 1024)
            return round(total_gb, 2), round(max(0.0, total_gb - avail_gb), 2)
        if platform.system() == "Windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            total_gb = stat.ullTotalPhys / (1024**3)
            used_gb = (stat.ullTotalPhys - stat.ullAvailPhys) / (1024**3)
            return round(total_gb, 2), round(used_gb, 2)
    except Exception:
        pass
    return 0.0, 0.0


def _query_nvidia_smi() -> Optional[tuple[str, float, float, float]]:
    """Query GPU name, utilization, total VRAM, and used VRAM safely without creating a CUDA context."""
    try:
        creationflags = 0x08000000 if platform.system() == "Windows" else 0  # CREATE_NO_WINDOW
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
            creationflags=creationflags,
        ).strip()
        if out:
            line = out.splitlines()[0]
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 4:
                name = parts[0]
                util = float(parts[1]) if parts[1].replace(".", "", 1).isdigit() else 0.0
                total_mb = float(parts[2])
                used_mb = float(parts[3])
                return (
                    name,
                    util,
                    round(total_mb / 1024.0, 2),
                    round(used_mb / 1024.0, 2),
                )
    except Exception:
        pass
    return None


def _get_torch_cuda_version_safe() -> str:
    """Read PyTorch's compiled CUDA version string without initializing CUDA runtime/contexts."""
    global _TORCH_CUDA_VER_CHECKED, _TORCH_CUDA_VER
    if _TORCH_CUDA_VER_CHECKED:
        return _TORCH_CUDA_VER
    _TORCH_CUDA_VER_CHECKED = True
    try:
        import importlib.util

        spec = importlib.util.find_spec("torch")
        if spec and spec.origin:
            version_py = os.path.join(os.path.dirname(spec.origin), "version.py")
            if os.path.exists(version_py):
                ns: dict = {}
                with open(version_py, "r", encoding="utf-8") as f:
                    exec(f.read(), ns)
                cuda_str = ns.get("cuda")
                if cuda_str:
                    _TORCH_CUDA_VER = str(cuda_str)
                    return _TORCH_CUDA_VER
        # Frozen PyInstaller fallback (pure constants module, does not init CUDA)
        import torch.version as _tv  # type: ignore

        cuda_str = getattr(_tv, "cuda", None)
        if cuda_str:
            _TORCH_CUDA_VER = str(cuda_str)
    except Exception:
        pass
    return _TORCH_CUDA_VER


def get_hardware_snapshot(preferred_device: str = "auto", use_cache: bool = True) -> HardwareSnapshot:
    """Thread-safe hardware telemetry using OS APIs & nvidia-smi (never touches CUDA contexts on worker threads)."""
    global _LAST_SNAPSHOT, _LAST_SNAPSHOT_TIME, _LAST_PREF, _FFMPEG_AVAILABLE
    with _CACHE_LOCK:
        now = time.monotonic()
        if (
            use_cache
            and _LAST_SNAPSHOT is not None
            and _LAST_PREF == preferred_device
            and (now - _LAST_SNAPSHOT_TIME) < _CACHE_TTL_SEC
        ):
            return _LAST_SNAPSHOT

    cpu_count = os.cpu_count() or 1
    cpu_percent = 0.0
    ram_total_gb = 0.0
    ram_used_gb = 0.0

    try:
        import psutil  # type: ignore

        cpu_percent = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        ram_total_gb = round(vm.total / (1024**3), 2)
        ram_used_gb = round(vm.used / (1024**3), 2)
    except Exception:
        ram_total_gb, ram_used_gb = _read_ram_fallback()

    ram_percent = round((ram_used_gb / ram_total_gb) * 100.0, 1) if ram_total_gb > 0 else 0.0

    gpu_available = False
    gpu_name = "None (CPU Mode)"
    gpu_util = 0.0
    vram_total = 0.0
    vram_used = 0.0
    cuda_ver = _get_torch_cuda_version_safe()

    smi = _query_nvidia_smi()
    if smi is not None:
        gpu_name, gpu_util, vram_total, vram_used = smi
        gpu_available = cuda_ver != "N/A"

    vram_free = round(max(0.0, vram_total - vram_used), 2)

    if preferred_device == "cpu":
        rec = "cpu"
    elif preferred_device == "cuda" and gpu_available:
        rec = "cuda"
    else:
        rec = "cuda" if gpu_available else "cpu"

    # RTX 30/40/50 series (Ampere/Ada/Blackwell) support bfloat16; fallback safely to float16 on older GPUs
    is_modern_rtx = any(tag in gpu_name for tag in ("RTX 30", "RTX 40", "RTX 50", "A100", "H100", "L40"))
    rec_dtype = "bfloat16" if (rec == "cuda" and is_modern_rtx) else ("float16" if rec == "cuda" else "float32")

    if _FFMPEG_AVAILABLE is None:
        _FFMPEG_AVAILABLE = find_ffmpeg() is not None

    snap = HardwareSnapshot(
        os_name=f"{platform.system()} {platform.release()}",
        cpu_count=cpu_count,
        cpu_percent=cpu_percent,
        ram_total_gb=ram_total_gb,
        ram_used_gb=ram_used_gb,
        ram_percent=ram_percent,
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        gpu_util_percent=gpu_util,
        vram_total_gb=vram_total,
        vram_used_gb=vram_used,
        vram_free_gb=vram_free,
        cuda_version=cuda_ver,
        ffmpeg_available=bool(_FFMPEG_AVAILABLE),
        recommended_device=rec,
        recommended_dtype=rec_dtype,
    )
    with _CACHE_LOCK:
        _LAST_SNAPSHOT = snap
        _LAST_SNAPSHOT_TIME = time.monotonic()
        _LAST_PREF = preferred_device
    return snap


def release_gpu_memory() -> None:
    """Explicitly run Python GC and clear PyTorch CUDA cache only if torch is already imported."""
    import gc
    import sys

    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass
