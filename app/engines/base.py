"""Abstract base adapter for all AI TTS, Voice Cloning, and Voice Design engines."""

from __future__ import annotations

import gc
import importlib.util
import logging
import shutil
import subprocess
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from app.core.hardware import release_gpu_memory
from app.core.models import (
    EngineCapabilities,
    GenerationRequest,
    GenerationResult,
)
from app.core.paths import find_ffmpeg, subprocess_no_window_kwargs

logger = logging.getLogger("zack_studio.engines")


class EngineStatus:
    NOT_INSTALLED = "Not Installed"
    INSTALLED_UNLOADED = "Installed (Unloaded)"
    LOADING = "Loading"
    READY = "Ready"
    ERROR = "Error"


class BaseTTSEngine(ABC):
    """Base class for independent TTS / Voice Cloning / Voice Design adapters."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.status: str = EngineStatus.NOT_INSTALLED
        self.device: str = "cpu"
        self.last_error: str = ""
        self._model: Any = None
        self.refresh_install_status()

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        """Return verified engine capabilities and supported languages."""

    @property
    def engine_id(self) -> str:
        return self.capabilities.engine_id

    @property
    def local_model_path(self) -> Path:
        return self.model_dir / self.engine_id

    def is_installed(self) -> bool:
        path = self.local_model_path
        if not path.exists():
            return False
        for pat in ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.onnx", "config.json", "*.yaml"):
            if any(path.rglob(pat)):
                return True
        return False

    def disk_size_bytes(self) -> int:
        path = self.local_model_path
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

    def runtime_package_available(self) -> bool:
        pkg = self.capabilities.runtime_package
        if not pkg:
            return True
        for candidate in pkg.split("|"):
            name = candidate.strip()
            if name and importlib.util.find_spec(name) is not None:
                return True
        return False

    def delete_weights(self) -> None:
        """Unload model from memory and remove local model weights from disk."""
        if self._model is not None:
            self.unload()
        if self.local_model_path.exists():
            shutil.rmtree(self.local_model_path, ignore_errors=True)
        self.refresh_install_status()
        logger.info("Deleted local weights for engine %s", self.engine_id)

    def refresh_install_status(self) -> str:
        if self._model is not None:
            self.status = EngineStatus.READY
        elif self.is_installed():
            self.status = EngineStatus.INSTALLED_UNLOADED
        else:
            self.status = EngineStatus.NOT_INSTALLED
        return self.status

    def supports_language(self, language: str) -> bool:
        return language in self.capabilities.verified_languages

    def get_preset_voices(self) -> List[Dict[str, str]]:
        """Return engine-native preset voices if any."""
        return []

    @abstractmethod
    def load(self, device: str = "auto") -> None:
        """Load model weights onto the requested device."""

    def unload(self) -> None:
        """Release model weights from VRAM/RAM."""
        self._model = None
        gc.collect()
        release_gpu_memory()
        self.refresh_install_status()
        logger.info("Unloaded engine %s", self.engine_id)

    @abstractmethod
    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        """Synthesize speech from text (and optional reference audio or voice prompt)."""

    def benchmark(self, sample_text: str = "Testing local voice generation speed and clarity.") -> Dict[str, Any]:
        """Run a timed inference benchmark if the engine is loaded."""
        if self._model is None:
            return {
                "engine_id": self.engine_id,
                "ok": False,
                "elapsed_sec": 0.0,
                "audio_duration_sec": 0.0,
                "rtf": None,
                "error": "Engine is not loaded. Load the model first.",
            }
        t0 = time.perf_counter()
        tmp_path = self.model_dir / f"_bench_{self.engine_id}.wav"
        presets = self.get_preset_voices()
        req = GenerationRequest(
            text=sample_text,
            engine_id=self.engine_id,
            language=self.capabilities.verified_languages[0],
            voice_id=presets[0]["id"] if presets else None,
            output_path=str(tmp_path),
        )
        res = self.synthesize(req)
        elapsed = time.perf_counter() - t0
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except Exception:
                pass
        rtf = round(elapsed / res.duration_sec, 3) if res.success and res.duration_sec > 0 else None
        return {
            "engine_id": self.engine_id,
            "ok": res.success,
            "elapsed_sec": round(elapsed, 3),
            "audio_duration_sec": round(res.duration_sec, 3),
            "rtf": rtf,
            "error": res.error_message,
        }

    @staticmethod
    def resolve_device(requested: str) -> str:
        if requested in ("cpu", "cuda"):
            if requested == "cuda":
                try:
                    import torch  # type: ignore

                    if torch.cuda.is_available():
                        return "cuda"
                except Exception:
                    return "cpu"
            return requested
        try:
            import torch  # type: ignore

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @staticmethod
    def apply_post_pitch_and_speed(
        wav_path: Path,
        *,
        pitch_semitones: float = 0.0,
        speed: float = 1.0,
        apply_speed: bool = False,
    ) -> float:
        """Apply clean pitch shift (semitones) and optional speed adjustment post-synthesis."""
        need_pitch = abs(pitch_semitones) > 0.05
        need_speed = apply_speed and abs(speed - 1.0) > 0.01
        if not need_pitch and not need_speed:
            import soundfile as sf  # type: ignore

            info = sf.info(str(wav_path))
            return float(info.duration)

        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(wav_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)

        if need_pitch:
            try:
                import librosa  # type: ignore

                data = librosa.effects.pitch_shift(data, sr=sr, n_steps=float(pitch_semitones)).astype(np.float32)
            except Exception:
                pass

        sf.write(str(wav_path), data, sr, subtype="PCM_16")

        if need_speed:
            clamped = max(0.5, min(2.0, float(speed)))
            tmp_out = wav_path.with_name(wav_path.stem + "_spd.wav")
            ffmpeg_bin = find_ffmpeg()
            if ffmpeg_bin:
                subprocess.run(
                    [ffmpeg_bin, "-y", "-i", str(wav_path), "-filter:a", f"atempo={clamped}", str(tmp_out)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                    **subprocess_no_window_kwargs(),
                )
                tmp_out.replace(wav_path)
            else:
                try:
                    import librosa  # type: ignore

                    data = librosa.effects.time_stretch(data, rate=clamped).astype(np.float32)
                    sf.write(str(wav_path), data, sr, subtype="PCM_16")
                except Exception:
                    pass

        info = sf.info(str(wav_path))
        return float(info.duration)

    @staticmethod
    def write_wav(audio: np.ndarray, sample_rate: int, output_path: Path) -> float:
        """Write float32/int16 numpy audio to WAV and return duration in seconds."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        peak = float(np.max(np.abs(arr))) if arr.size else 0.0
        if peak > 1.0:
            arr = arr / peak
        try:
            import soundfile as sf  # type: ignore

            sf.write(str(output_path), arr, sample_rate, subtype="PCM_16")
        except ImportError:
            import wave

            pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(output_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm.tobytes())
        return float(len(arr)) / float(sample_rate) if sample_rate > 0 else 0.0
