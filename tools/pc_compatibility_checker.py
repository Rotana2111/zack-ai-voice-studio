"""AI-Voice-Studio-PC-Checker — Standalone Windows PC Compatibility Checker for ZACK AI VOICE STUDIO."""

from __future__ import annotations

import ctypes
import datetime
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import winreg
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


APP_TITLE = "ZACK AI VOICE STUDIO - PC Compatibility Checker"
APP_VERSION = "2.0.0"
MIN_CUDA121_DRIVER = (531, 14)


@dataclass
class CheckItem:
    category: str
    status: str  # "PASS", "WARNING", "FAIL"
    detected: str
    detail: str
    upgrade: str = ""


@dataclass
class CompatibilityReport:
    generated_at: str
    overall_status: str  # "PASS", "WARNING", "FAIL"
    overall_summary: str
    recommended_profile: str
    items: List[CheckItem] = field(default_factory=list)
    upgrades: List[str] = field(default_factory=list)

    def to_text(self) -> str:
        lines = [
            "=" * 78,
            f"  {APP_TITLE} (v{APP_VERSION})",
            f"  Generated: {self.generated_at}",
            "=" * 78,
            "",
            f"OVERALL VERDICT : {self.overall_status} - {self.overall_summary}",
            f"HARDWARE TIER   : {self.recommended_profile}",
            "",
            "-" * 78,
            "DETAILED SYSTEM CHECKS",
            "-" * 78,
        ]
        for it in self.items:
            lines.append(f"[{it.status:<7}] {it.category:<26}: {it.detected}")
            if it.detail:
                lines.append(f"          Note: {it.detail}")
        lines.append("")
        lines.append("-" * 78)
        lines.append("RECOMMENDED UPGRADES / NEXT STEPS")
        lines.append("-" * 78)
        if self.upgrades:
            for idx, up in enumerate(self.upgrades, 1):
                lines.append(f"  {idx}. {up}")
        else:
            lines.append("  None - your PC meets or exceeds Recommended GPU Studio specifications!")
        lines.append("")
        lines.append("=" * 78)
        return "\n".join(lines) + "\n"


def _no_window_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _detect_windows_version() -> Tuple[str, int, bool]:
    ver = sys.getwindowsversion()
    build = ver.build
    is_64 = platform.machine().lower() in ("amd64", "x86_64") or "64" in platform.architecture()[0]
    if ver.major == 10 and build >= 22000:
        os_label = f"Windows 11 (Build {build})"
    elif ver.major == 10:
        os_label = f"Windows 10 (Build {build})"
    else:
        os_label = f"Windows {ver.major}.{ver.minor} (Build {build})"
    return os_label, build, is_64


def _detect_cpu_model() -> Tuple[str, int]:
    name = platform.processor() or "Unknown CPU"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if val:
                name = str(val).strip()
    except Exception:
        pass
    cores = os.cpu_count() or 1
    return name, cores


def _detect_ram_gb() -> Tuple[float, float]:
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
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    total_gb = stat.ullTotalPhys / (1024 ** 3)
    avail_gb = stat.ullAvailPhys / (1024 ** 3)
    return round(total_gb, 2), round(avail_gb, 2)


def _detect_nvidia_gpu() -> Optional[dict]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if cand.exists():
            nvsmi = str(cand)
    if not nvsmi:
        return None
    try:
        out = subprocess.check_output(
            [
                nvsmi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
            **_no_window_kwargs(),
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        name = parts[0] if len(parts) > 0 else "NVIDIA GPU"
        vram_mb = float(parts[1]) if len(parts) > 1 else 0.0
        driver = parts[2] if len(parts) > 2 else "Unknown"

        cuda_max = "Unknown"
        try:
            full = subprocess.check_output([nvsmi], text=True, timeout=5, stderr=subprocess.DEVNULL, **_no_window_kwargs())
            m = re.search(r"CUDA Version:\s*([0-9]+\.[0-9]+)", full)
            if m:
                cuda_max = m.group(1)
        except Exception:
            pass

        return {
            "name": name,
            "vram_gb": round(vram_mb / 1024.0, 2),
            "driver": driver,
            "cuda_max": cuda_max,
        }
    except Exception:
        return None


def _detect_generic_gpu() -> Tuple[str, float]:
    try:
        cmd = [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object -First 1 Name,AdapterRAM | ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }",
        ]
        out = subprocess.check_output(cmd, text=True, timeout=6, stderr=subprocess.DEVNULL, **_no_window_kwargs()).strip()
        if "|" in out:
            name, ram_s = out.split("|", 1)
            vram_gb = round(int(ram_s) / (1024 ** 3), 2) if ram_s.strip().isdigit() else 0.0
            return name.strip(), vram_gb
    except Exception:
        pass
    return "No dedicated GPU detected", 0.0


def _parse_ver_tuple(ver_str: str) -> Tuple[int, int]:
    nums = re.findall(r"\d+", ver_str)
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    if len(nums) == 1:
        return int(nums[0]), 0
    return (0, 0)


def _check_dlls(app_dir: Path) -> Tuple[List[str], List[str]]:
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    internal = app_dir / "_internal"
    required = [
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "concrt140.dll",
        "ucrtbase.dll",
    ]
    found: List[str] = []
    missing: List[str] = []
    for dll in required:
        if (sys32 / dll).exists() or (internal / dll).exists() or (app_dir / dll).exists():
            found.append(dll)
        else:
            missing.append(dll)
    return found, missing


def _check_internet() -> Tuple[bool, str]:
    for host in ("huggingface.co", "github.com"):
        try:
            with socket.create_connection((host, 443), timeout=3.0):
                return True, f"Connected (verified {host}:443)"
        except Exception:
            continue
    return False, "Offline (not required once AI models are downloaded locally)"


def _app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def run_compatibility_audit(app_dir: Optional[Path] = None) -> CompatibilityReport:
    base = (app_dir or _app_base_dir()).resolve()
    items: List[CheckItem] = []
    upgrades: List[str] = []

    # 1. Windows Version & 64-bit Architecture
    os_label, build, is_64 = _detect_windows_version()
    arch_str = f"{platform.machine()} ({platform.architecture()[0]})"
    if not is_64:
        items.append(
            CheckItem(
                "Windows OS & Arch",
                "FAIL",
                f"{os_label} - {arch_str}",
                "ZACK AI VOICE STUDIO requires 64-bit Windows 10 (Build 17763+) or Windows 11.",
                "Upgrade to 64-bit Windows 10 or Windows 11.",
            )
        )
    elif build < 17763:
        items.append(
            CheckItem(
                "Windows OS & Arch",
                "FAIL",
                f"{os_label} - {arch_str}",
                "Windows 10 version 1809 (Build 17763) or newer is required.",
                "Update Windows to Windows 10 22H2 or Windows 11 (64-bit).",
            )
        )
    else:
        items.append(CheckItem("Windows OS & Arch", "PASS", f"{os_label} - {arch_str}", "Supported 64-bit Windows OS."))

    # 2. CPU
    cpu_name, cores = _detect_cpu_model()
    if cores >= 8:
        items.append(CheckItem("CPU", "PASS", f"{cpu_name} ({cores} logical cores)", "Good multi-core CPU."))
    elif cores >= 4:
        items.append(
            CheckItem(
                "CPU",
                "WARNING",
                f"{cpu_name} ({cores} logical cores)",
                "Meets minimum; 8+ threads recommended for faster audio processing and CPU fallback.",
                "Consider a modern 6+ core CPU (Intel i5/i7 or AMD Ryzen 5/7) for smoother processing.",
            )
        )
    else:
        items.append(
            CheckItem(
                "CPU",
                "FAIL",
                f"{cpu_name} ({cores} logical cores)",
                "At least 4 logical CPU cores are required.",
                "Upgrade to a 64-bit quad-core (or better) CPU.",
            )
        )

    # 3. RAM
    ram_total, ram_avail = _detect_ram_gb()
    if ram_total >= 15.5:
        items.append(CheckItem("System RAM", "PASS", f"{ram_total:.1f} GB total ({ram_avail:.1f} GB free)", "Meets Recommended (16+ GB)."))
    elif ram_total >= 7.5:
        items.append(
            CheckItem(
                "System RAM",
                "WARNING",
                f"{ram_total:.1f} GB total ({ram_avail:.1f} GB free)",
                "Minimum 8 GB met, but large scripts or CPU inference may be tight. Close heavy browser tabs.",
                "Upgrade RAM to 16 GB (or 32 GB for heavy multitasking and long audiobooks).",
            )
        )
    else:
        items.append(
            CheckItem(
                "System RAM",
                "FAIL",
                f"{ram_total:.1f} GB total ({ram_avail:.1f} GB free)",
                "Minimum 8 GB RAM is required to run PyTorch + VoxCPM 2.",
                "Upgrade system memory to at least 16 GB RAM.",
            )
        )

    # 4. Free Disk Space
    disk_usage = shutil.disk_usage(str(base))
    free_gb = round(disk_usage.free / (1024 ** 3), 1)
    drive_label = base.drive or str(base)
    if free_gb >= 15.0:
        items.append(CheckItem("Disk Space", "PASS", f"{free_gb:.1f} GB free on {drive_label}", "Sufficient for runtime (~4.7 GB) + VoxCPM 2 (~5 GB) + projects."))
    elif free_gb >= 8.0:
        items.append(
            CheckItem(
                "Disk Space",
                "WARNING",
                f"{free_gb:.1f} GB free on {drive_label}",
                "Tight space if downloading VoxCPM 2 (~5 GB) plus exporting long WAV/MP4 files.",
                "Free up at least 15–20 GB on an SSD (or store Models on a secondary drive).",
            )
        )
    else:
        items.append(
            CheckItem(
                "Disk Space",
                "FAIL",
                f"{free_gb:.1f} GB free on {drive_label}",
                "Not enough disk space for application + AI models.",
                "Free up at least 15 GB of SSD storage before installing.",
            )
        )

    # 5. GPU, VRAM, NVIDIA Driver & CUDA 12.1
    nv = _detect_nvidia_gpu()
    nvcuda_exists = (Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvcuda.dll").exists()
    has_good_gpu = False
    if nv is not None:
        drv_tup = _parse_ver_tuple(nv["driver"])
        vram = nv["vram_gb"]
        drv_ok = drv_tup >= MIN_CUDA121_DRIVER
        if vram >= 5.5 and drv_ok and nvcuda_exists:
            has_good_gpu = True
            items.append(
                CheckItem(
                    "NVIDIA GPU & VRAM",
                    "PASS",
                    f"{nv['name']} ({vram:.1f} GB VRAM)",
                    "Supports GPU-accelerated VoxCPM 2 (peak ~4.4 GB VRAM in Low-VRAM mode).",
                )
            )
            items.append(
                CheckItem(
                    "NVIDIA Driver & CUDA",
                    "PASS",
                    f"Driver {nv['driver']} (Supports CUDA up to {nv['cuda_max']})",
                    "Compatible with bundled PyTorch CUDA 12.1 (nvcuda.dll present).",
                )
            )
        else:
            if vram < 5.5:
                items.append(
                    CheckItem(
                        "NVIDIA GPU & VRAM",
                        "WARNING",
                        f"{nv['name']} ({vram:.1f} GB VRAM)",
                        "VoxCPM 2 requires >= 6 GB VRAM on GPU; will fall back to CPU mode.",
                        "Upgrade to an NVIDIA RTX GPU with 6 GB–12 GB+ VRAM (e.g., RTX 3060 12 GB or RTX 4060/4070).",
                    )
                )
            else:
                items.append(CheckItem("NVIDIA GPU & VRAM", "PASS", f"{nv['name']} ({vram:.1f} GB VRAM)", "Sufficient VRAM."))
            if not drv_ok or not nvcuda_exists:
                items.append(
                    CheckItem(
                        "NVIDIA Driver & CUDA",
                        "WARNING",
                        f"Driver {nv['driver']} (CUDA {nv['cuda_max']})",
                        "PyTorch CUDA 12.1 requires NVIDIA Windows Driver >= 531.14.",
                        "Update NVIDIA Driver to the latest Studio or Game Ready driver (>= 531.14).",
                    )
                )
            else:
                items.append(CheckItem("NVIDIA Driver & CUDA", "PASS", f"Driver {nv['driver']} (CUDA {nv['cuda_max']})", "Driver compatible."))
    else:
        g_name, g_vram = _detect_generic_gpu()
        items.append(
            CheckItem(
                "GPU & CUDA Acceleration",
                "WARNING",
                f"{g_name} (No NVIDIA CUDA GPU)",
                "App will run in CPU mode (all features work, but AI voice synthesis is much slower than NVIDIA GPU).",
                "For fast real-time AI voice generation, use a PC with an NVIDIA RTX GPU (>= 6 GB VRAM).",
            )
        )

    # 6. Required Windows Runtime DLLs (Visual C++ 2015-2022 Redistributable)
    found_dlls, missing_dlls = _check_dlls(base)
    if not missing_dlls:
        items.append(CheckItem("Required System DLLs", "PASS", f"{len(found_dlls)}/{len(found_dlls)} VC++ & UCRT DLLs present", "Visual C++ 2015-2022 x64 runtime available."))
    else:
        items.append(
            CheckItem(
                "Required System DLLs",
                "WARNING",
                f"Missing: {', '.join(missing_dlls)}",
                "Some runtime components may require Microsoft Visual C++ 2015–2022 Redistributable (x64).",
                "Install Microsoft Visual C++ 2015-2022 Redistributable (x64) from https://aka.ms/vs/17/release/vc_redist.x64.exe",
            )
        )

    # 7. FFmpeg Dependency
    ff_paths = [
        base / "ffmpeg" / "ffmpeg.exe",
        base / "bin" / "ffmpeg.exe",
        base / "app" / "ffmpeg" / "ffmpeg.exe",
        base / "app" / "bin" / "ffmpeg.exe",
    ]
    ff_found = next((str(p) for p in ff_paths if p.exists()), None) or shutil.which("ffmpeg")
    if ff_found:
        items.append(CheckItem("FFmpeg Audio/Video", "PASS", ff_found, "MP3, FLAC, OGG, M4A, Audio Editor FX, and MP4 export supported."))
    else:
        items.append(
            CheckItem(
                "FFmpeg Audio/Video",
                "WARNING",
                "Not found in ffmpeg/ folder or system PATH",
                "WAV export works natively, but MP3/MP4 export & FFmpeg audio effects need ffmpeg.exe.",
                "Place ffmpeg.exe inside the 'ffmpeg' folder or run: winget install Gyan.FFmpeg",
            )
        )

    # 8. Application Executable & External AI Models Check
    app_exes = [
        base / "AI-Voice-Studio.exe",
        base / "ZACK_AI_VOICE_STUDIO.exe",
        base / "app" / "ZACK_AI_VOICE_STUDIO.exe",
    ]
    found_exe = next((p for p in app_exes if p.exists()), None)
    if found_exe:
        items.append(CheckItem("Studio Executable", "PASS", str(found_exe.name), "Application binary present."))
    else:
        items.append(CheckItem("Studio Executable", "WARNING", "Not in current directory", "Run this checker from inside the AI-Voice-Studio-Release folder to inspect bundled files."))

    local_app = Path(os.environ.get("LOCALAPPDATA", "")) / "ZACK AI VOICE STUDIO" / "Models" / "voxcpm2"
    model_cands = [
        base / "models" / "voxcpm2",
        base / "Models" / "voxcpm2",
        local_app,
    ]
    env_m = os.environ.get("ZACK_MODELS_DIR")
    if env_m:
        model_cands.insert(0, Path(env_m) / "voxcpm2")
    found_model = next((p for p in model_cands if p.exists() and any(p.glob("*.safetensors"))), None)
    if found_model:
        items.append(CheckItem("VoxCPM 2 Model Weights", "PASS", str(found_model), "Local offline Khmer & 30-language model ready."))
    else:
        items.append(
            CheckItem(
                "VoxCPM 2 Model Weights",
                "WARNING",
                "Not yet downloaded (~4.96 GB required)",
                "Models are stored externally. Download VoxCPM 2 inside AI Models Manager on first launch.",
                "Download VoxCPM 2 (~4.96 GB) via AI Models Manager or place openbmb/VoxCPM2 in models\\voxcpm2.",
            )
        )

    # 9. Internet Connectivity (optional for model download)
    net_ok, net_msg = _check_internet()
    items.append(
        CheckItem(
            "Internet Connectivity",
            "PASS" if net_ok else "WARNING",
            net_msg,
            "Only needed for initial AI model downloads; voice generation runs 100% offline.",
            "" if net_ok else "Connect to the internet once to download VoxCPM 2 weights (or copy models\\voxcpm2 offline via USB).",
        )
    )

    for it in items:
        if it.upgrade and it.upgrade not in upgrades:
            upgrades.append(it.upgrade)

    has_fail = any(i.status == "FAIL" for i in items)
    has_warn = any(i.status == "WARNING" for i in items)

    if has_fail:
        overall = "FAIL"
        summary = "Cannot run - one or more mandatory hardware/OS requirements are not met."
        tier = "Below Minimum"
    elif has_good_gpu and ram_total >= 31.0 and nv and nv["vram_gb"] >= 10.0:
        overall = "WARNING" if has_warn else "PASS"
        summary = "Compatible (High-Performance GPU Studio)" if not has_warn else "Compatible with minor setup notes (see warnings)."
        tier = "Profile C - High Performance GPU"
    elif has_good_gpu:
        overall = "WARNING" if has_warn else "PASS"
        summary = "Compatible (Recommended GPU Studio)" if not has_warn else "Compatible with minor setup notes (see warnings)."
        tier = "Profile B - Recommended GPU"
    else:
        overall = "WARNING"
        summary = "May run with limitations (CPU mode or missing optional components)."
        tier = "Profile A - Minimum (CPU Fallback)"

    return CompatibilityReport(
        generated_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        overall_status=overall,
        overall_summary=summary,
        recommended_profile=tier,
        items=items,
        upgrades=upgrades,
    )


def _launch_gui(report: CompatibilityReport, report_file: Path) -> int:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext

    root = tk.Tk()
    root.title(APP_TITLE)
    root.geometry("820x600")
    root.configure(bg="#0B0E14")

    badge_colors = {
        "PASS": ("#064E3B", "#34D399"),
        "WARNING": ("#451A03", "#FBBF24"),
        "FAIL": ("#450A0A", "#F87171"),
    }
    bg_b, fg_b = badge_colors.get(report.overall_status, ("#1E293B", "#E2E8F0"))

    hdr = tk.Frame(root, bg="#131824", pady=12, padx=16)
    hdr.pack(fill="x")
    tk.Label(hdr, text=APP_TITLE, bg="#131824", fg="#F8FAFC", font=("Segoe UI", 14, "bold")).pack(anchor="w")
    tk.Label(
        hdr,
        text=f"{report.overall_status}: {report.overall_summary}  |  {report.recommended_profile}",
        bg=bg_b,
        fg=fg_b,
        font=("Segoe UI", 10, "bold"),
        padx=10,
        pady=4,
    ).pack(anchor="w", pady=(8, 0))

    txt = scrolledtext.ScrolledText(
        root,
        bg="#0E121B",
        fg="#E6EAF2",
        font=("Consolas", 10),
        insertbackground="#FFFFFF",
        relief="flat",
        padx=12,
        pady=10,
    )
    txt.pack(fill="both", expand=True, padx=14, pady=10)
    txt.insert("1.0", report.to_text())
    txt.configure(state="disabled")

    bar = tk.Frame(root, bg="#0B0E14", pady=8, padx=14)
    bar.pack(fill="x")
    lbl_saved = tk.Label(bar, text=f"Saved report: {report_file}", bg="#0B0E14", fg="#94A3B8", font=("Segoe UI", 9))
    lbl_saved.pack(side="left")

    def _save_as() -> None:
        dest = filedialog.asksaveasfilename(
            title="Save Compatibility Report",
            initialfile="AI_Voice_Studio_Compatibility_Report.txt",
            defaultextension=".txt",
            filetypes=[("Text Report", "*.txt")],
        )
        if dest:
            Path(dest).write_text(report.to_text(), encoding="utf-8")
            messagebox.showinfo("Report Saved", f"Compatibility report saved to:\n{dest}")

    tk.Button(bar, text="Close", command=root.destroy, bg="#1C2334", fg="#E2E8F0", relief="flat", padx=14, pady=5).pack(side="right", padx=(6, 0))
    tk.Button(bar, text="Save Report As...", command=_save_as, bg="#6366F1", fg="#FFFFFF", relief="flat", padx=14, pady=5).pack(side="right")

    root.mainloop()
    return 0 if report.overall_status != "FAIL" else 2


def main() -> int:
    args = sys.argv[1:]
    cli_mode = "--cli" in args or "--no-gui" in args
    out_path: Optional[Path] = None
    if "--output" in args:
        idx = args.index("--output")
        if idx + 1 < len(args):
            out_path = Path(args[idx + 1])

    app_dir = _app_base_dir()
    if "--app-dir" in args:
        idx = args.index("--app-dir")
        if idx + 1 < len(args):
            app_dir = Path(args[idx + 1])

    report = run_compatibility_audit(app_dir=app_dir)
    if out_path is None:
        try:
            cand = app_dir / "AI_Voice_Studio_Compatibility_Report.txt"
            cand.write_text(report.to_text(), encoding="utf-8")
            out_path = cand
        except Exception:
            out_path = Path.home() / "Desktop" / "AI_Voice_Studio_Compatibility_Report.txt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(report.to_text(), encoding="utf-8")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report.to_text(), encoding="utf-8")

    if cli_mode:
        print(report.to_text())
        print(f"Report written to: {out_path}")
        return 0 if report.overall_status != "FAIL" else 2

    try:
        return _launch_gui(report, out_path)
    except Exception:
        print(report.to_text())
        return 0 if report.overall_status != "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
