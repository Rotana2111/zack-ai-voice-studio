"""Central AI Model Manager: TTS, STT (Whisper), and VAD (Silero) registry, download, update, delete, load/unload, fallback."""

from __future__ import annotations

import importlib.util
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.core.config import AppSettings
from app.core.hardware import get_hardware_snapshot, release_gpu_memory
from app.core.models import (
    EngineCapabilities,
    EngineId,
    GenerationRequest,
    GenerationResult,
    ModelCategory,
)
from app.engines.base import BaseTTSEngine, EngineStatus
from app.engines.cosyvoice3_engine import CosyVoice3Engine
from app.engines.f5_tts_engine import F5TTSEngine
from app.engines.kokoro_engine import KokoroEngine
from app.engines.piper_tts_engine import PiperTTSEngine
from app.engines.qwen3_tts_engine import Qwen3TTSEngine
from app.engines.voxcpm2_engine import VoxCPM2Engine
from app.engines.xtts_v2_engine import XTTSv2Engine
from app.engines.zonos3_mini_engine import Zonos3MiniEngine
from app.services.cache_manager import CacheManager

logger = logging.getLogger("zack_studio.model_manager")


@dataclass
class AuxiliaryModelSpec:
    """Metadata for non-TTS local AI models (Whisper / faster-whisper, Silero VAD, NLLB translation)."""

    model_id: str
    display_name: str
    category: str
    version: str
    repo_id: str
    license_name: str
    commercial_use_allowed: bool
    estimated_size_gb: float
    min_vram_gb: float
    min_ram_gb: float
    runtime_packages: List[str]
    khmer_support_note: str
    description: str


AUXILIARY_MODELS: List[AuxiliaryModelSpec] = [
    AuxiliaryModelSpec(
        model_id="whisper_base",
        display_name="Whisper Base (faster-whisper / HF)",
        category=ModelCategory.STT.value,
        version="base",
        repo_id="Systran/faster-whisper-base",
        license_name="MIT",
        commercial_use_allowed=True,
        estimated_size_gb=0.15,
        min_vram_gb=1.0,
        min_ram_gb=2.0,
        runtime_packages=["faster_whisper", "whisper", "transformers"],
        khmer_support_note="Supports Khmer (km) transcription; large-v3 recommended for highest Khmer accuracy",
        description="Fast local multilingual Speech-to-Text model with timestamp and word alignment support.",
    ),
    AuxiliaryModelSpec(
        model_id="whisper_large_v3",
        display_name="Whisper Large-v3 (High-Accuracy STT)",
        category=ModelCategory.STT.value,
        version="large-v3",
        repo_id="Systran/faster-whisper-large-v3",
        license_name="MIT",
        commercial_use_allowed=True,
        estimated_size_gb=3.1,
        min_vram_gb=4.0,
        min_ram_gb=8.0,
        runtime_packages=["faster_whisper", "whisper", "transformers"],
        khmer_support_note="Best open-source Whisper checkpoint for Khmer, English, Chinese, and 99 languages",
        description="Studio-grade multilingual ASR with high accuracy across Khmer, English, Chinese, and noisy speech.",
    ),
    AuxiliaryModelSpec(
        model_id="silero_vad",
        display_name="Silero VAD",
        category=ModelCategory.VAD.value,
        version="v5",
        repo_id="snakers4/silero-vad",
        license_name="MIT",
        commercial_use_allowed=True,
        estimated_size_gb=0.002,
        min_vram_gb=0.0,
        min_ram_gb=0.5,
        runtime_packages=["torch"],
        khmer_support_note="Language-agnostic neural Voice Activity Detection (works on all languages)",
        description="Ultra-lightweight neural Voice Activity Detection for silence removal, cloning analysis, and STT chunking.",
    ),
    AuxiliaryModelSpec(
        model_id="nllb_200_600m",
        display_name="NLLB-200 Distilled 600M (Offline Translator)",
        category=ModelCategory.TRANSLATION.value,
        version="1.0 (600M)",
        repo_id="facebook/nllb-200-distilled-600M",
        license_name="CC-BY-NC-4.0 (Non-Commercial)",
        commercial_use_allowed=False,
        estimated_size_gb=2.4,
        min_vram_gb=3.0,
        min_ram_gb=6.0,
        runtime_packages=["transformers"],
        khmer_support_note="Officially supports Khmer (khm_Khmr) <-> English, Chinese, Thai, Vietnamese & 200 languages",
        description="Fully offline 200-language neural machine translation model for AI Voice Translator & Subtitles.",
    ),
]


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for fp in path.rglob("*"):
        if fp.is_file():
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


class ModelManager:
    """Manages TTS, STT, VAD, and Translation model lifecycle, VRAM guard, downloads, updates, and fallback."""

    def __init__(self, settings: AppSettings, cache_manager: Optional[CacheManager] = None) -> None:
        self.settings = settings
        self.cache_manager = cache_manager or CacheManager()
        self.model_dir = Path(settings.model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._engines: Dict[str, BaseTTSEngine] = {
            EngineId.VOXCPM2.value: VoxCPM2Engine(
                self.model_dir,
                cache_manager=self.cache_manager,
                low_vram_mode=settings.low_vram_mode,
                anchor_dir=Path(settings.voice_library_dir) / "preset_anchors",
            ),
            EngineId.COSYVOICE3.value: CosyVoice3Engine(self.model_dir),
            EngineId.F5_TTS.value: F5TTSEngine(self.model_dir),
            EngineId.XTTS_V2.value: XTTSv2Engine(self.model_dir),
            EngineId.PIPER_TTS.value: PiperTTSEngine(self.model_dir),
            EngineId.KOKORO.value: KokoroEngine(self.model_dir),
            EngineId.QWEN3_TTS.value: Qwen3TTSEngine(self.model_dir),
            EngineId.ZONOS3_MINI.value: Zonos3MiniEngine(self.model_dir),
        }
        self._aux_specs: Dict[str, AuxiliaryModelSpec] = {m.model_id: m for m in AUXILIARY_MODELS}
        self._active_engine_id: str = (
            settings.default_engine if settings.default_engine in self._engines else EngineId.VOXCPM2.value
        )

    def list_engines(self) -> List[BaseTTSEngine]:
        return list(self._engines.values())

    def list_auxiliary_models(self) -> List[AuxiliaryModelSpec]:
        return list(self._aux_specs.values())

    def get_auxiliary_status(self, model_id: str) -> Dict[str, Any]:
        spec = self._aux_specs[model_id]
        local_dir = self.model_dir / model_id
        installed = local_dir.exists() and any(local_dir.rglob("*"))
        if model_id == "silero_vad":
            # Check torch hub cache or local folder
            hub_dir = Path.home() / ".cache" / "torch" / "hub"
            if hub_dir.exists() and any(hub_dir.glob("*silero-vad*")):
                installed = True
        runtime_ok = any(importlib.util.find_spec(pkg) is not None for pkg in spec.runtime_packages)
        size_gb = round(_dir_size_bytes(local_dir) / (1024**3), 3) if local_dir.exists() else 0.0
        return {
            "spec": spec,
            "installed": installed,
            "runtime_ok": runtime_ok,
            "disk_size_gb": size_gb,
            "local_path": str(local_dir),
        }

    def get_engine(self, engine_id: str) -> BaseTTSEngine:
        if engine_id not in self._engines:
            raise KeyError(f"Unknown engine: {engine_id}")
        return self._engines[engine_id]

    @property
    def active_engine_id(self) -> str:
        return self._active_engine_id

    @active_engine_id.setter
    def active_engine_id(self, value: str) -> None:
        if value in self._engines:
            self._active_engine_id = value

    def get_loaded_engines(self) -> List[BaseTTSEngine]:
        return [e for e in self._engines.values() if e.status == EngineStatus.READY]

    def check_compatibility(self, engine_id: str, hw=None) -> Dict[str, Any]:
        eng = self.get_engine(engine_id)
        caps = eng.capabilities
        hw = hw or get_hardware_snapshot(self.settings.compute_device)
        vram_ok = (not hw.gpu_available) or (hw.vram_total_gb >= caps.min_vram_gb) or (caps.min_vram_gb == 0)
        ram_ok = hw.ram_total_gb == 0 or (hw.ram_total_gb >= caps.min_ram_gb)
        license_ok = caps.license_verified
        if isinstance(eng, Zonos3MiniEngine):
            license_ok, _ = eng.validate_availability_and_license()

        return {
            "engine_id": engine_id,
            "installed": eng.is_installed(),
            "runtime_ok": eng.runtime_package_available(),
            "disk_size_gb": round(eng.disk_size_bytes() / (1024**3), 2),
            "gpu_available": hw.gpu_available,
            "vram_ok": vram_ok,
            "ram_ok": ram_ok,
            "license_ok": license_ok,
            "commercial_use": caps.commercial_use_allowed,
            "recommended_device": hw.recommended_device,
            "min_vram_gb": caps.min_vram_gb,
            "min_ram_gb": caps.min_ram_gb,
        }

    def load_engine(self, engine_id: str, device: Optional[str] = None) -> BaseTTSEngine:
        eng = self.get_engine(engine_id)
        if eng.status == EngineStatus.READY and eng._model is not None:
            self._active_engine_id = engine_id
            return eng  # Reuse already-loaded model in memory!
        if self.settings.auto_unload_models:
            for other in self._engines.values():
                if other.engine_id != engine_id and other.status == EngineStatus.READY:
                    other.unload()
        eng.load(device=device or self.settings.compute_device)
        self._active_engine_id = engine_id
        return eng

    def unload_engine(self, engine_id: str) -> None:
        self.get_engine(engine_id).unload()

    def unload_all(self) -> None:
        for eng in self._engines.values():
            if eng.status == EngineStatus.READY:
                eng.unload()
        release_gpu_memory()

    def delete_model(self, model_id: str) -> None:
        if model_id in self._engines:
            self._engines[model_id].delete_weights()
            return
        if model_id in self._aux_specs:
            target = self.model_dir / model_id
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            return
        raise KeyError(f"Unknown model id: {model_id}")

    def suggest_compatible_engines(self, language: str, require_cloning: bool = False) -> List[EngineCapabilities]:
        matches: List[EngineCapabilities] = []
        for eng in self._engines.values():
            caps = eng.capabilities
            if language in caps.verified_languages:
                if require_cloning and not caps.supports_zero_shot_cloning:
                    continue
                matches.append(caps)
        return matches

    def download_model(
        self,
        model_id: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        force_update: bool = False,
    ) -> Path:
        """Download or update TTS or auxiliary model weights into local model directory."""
        if model_id in self._aux_specs:
            return self._download_auxiliary(model_id, progress_cb=progress_cb, force_update=force_update)

        eng = self.get_engine(model_id)
        target_dir = eng.local_model_path
        target_dir.mkdir(parents=True, exist_ok=True)
        action = "Updating" if force_update else "Downloading"
        if progress_cb:
            progress_cb(5, f"{action} {eng.capabilities.display_name} ({eng.capabilities.repo_id})...")
        try:
            from huggingface_hub import snapshot_download  # type: ignore

            # For Piper voices repo, download a compact default US English voice instead of entire multi-GB repo
            allow_patterns = None
            if model_id == EngineId.PIPER_TTS.value:
                allow_patterns = ["en/en_US/lessac/medium/*"]

            snapshot_download(
                repo_id=eng.capabilities.repo_id,
                local_dir=str(target_dir),
                allow_patterns=allow_patterns,
                force_download=force_update,
            )
            eng.refresh_install_status()
            if progress_cb:
                progress_cb(100, f"{eng.capabilities.display_name} ready.")
            return target_dir
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is not installed. Run scripts/setup_windows.ps1 or pip install huggingface_hub."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Failed to download {eng.capabilities.display_name}: {exc}") from exc

    def _download_auxiliary(
        self,
        model_id: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        force_update: bool = False,
    ) -> Path:
        spec = self._aux_specs[model_id]
        target_dir = self.model_dir / model_id
        target_dir.mkdir(parents=True, exist_ok=True)
        if progress_cb:
            progress_cb(10, f"Downloading {spec.display_name}...")
        if model_id == "silero_vad":
            import torch  # type: ignore

            torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=force_update,
                trust_repo=True,
            )
            (target_dir / "installed.flag").write_text("silero_vad v5 cached\n", encoding="utf-8")
            if progress_cb:
                progress_cb(100, "Silero VAD ready.")
            return target_dir
        from huggingface_hub import snapshot_download  # type: ignore

        snapshot_download(
            repo_id=spec.repo_id,
            local_dir=str(target_dir),
            force_download=force_update,
        )
        if progress_cb:
            progress_cb(100, f"{spec.display_name} installed.")
        return target_dir

    def synthesize_with_fallback(
        self,
        request: GenerationRequest,
        allow_fallback: bool = True,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        """Run synthesis on requested engine, with optional fallback to another installed compatible engine."""
        eng = self.get_engine(request.engine_id)
        if not eng.supports_language(request.language):
            suggestions = [c.display_name for c in self.suggest_compatible_engines(request.language)]
            hint = f" Compatible engines: {', '.join(suggestions)}." if suggestions else ""
            return GenerationResult(
                success=False,
                engine_id=request.engine_id,
                error_message=f"{eng.capabilities.display_name} does not verify support for '{request.language}'.{hint}",
            )

        primary_err = ""
        if eng.status != EngineStatus.READY and eng.is_installed():
            try:
                self.load_engine(eng.engine_id)
            except Exception as exc:
                primary_err = str(exc)

        if eng.status == EngineStatus.READY:
            result = eng.synthesize(request, progress_cb=progress_cb)
        else:
            result = GenerationResult(
                success=False,
                engine_id=request.engine_id,
                error_message=primary_err or f"{eng.capabilities.display_name} is not loaded or installed.",
            )

        if result.success or not allow_fallback:
            return result

        # Do not silently swap engines for engine-specific cloned voices
        if request.voice_profile and request.voice_profile.reference_audio_path:
            return result

        for candidate in self._engines.values():
            if (
                candidate.engine_id != request.engine_id
                and candidate.is_installed()
                and candidate.runtime_package_available()
                and candidate.supports_language(request.language)
            ):
                logger.warning(
                    "Primary engine %s failed (%s); falling back to %s",
                    request.engine_id,
                    result.error_message,
                    candidate.engine_id,
                )
                try:
                    self.load_engine(candidate.engine_id)
                    fb_req = GenerationRequest(
                        text=request.text,
                        engine_id=candidate.engine_id,
                        language=request.language,
                        settings=request.settings,
                        output_path=request.output_path,
                        project_id=request.project_id,
                    )
                    fb_res = candidate.synthesize(fb_req, progress_cb=progress_cb)
                    if fb_res.success:
                        return fb_res
                except Exception:
                    continue
        return result
