"""Piper TTS Engine Adapter (Ultra-Lightweight Offline ONNX Neural TTS)."""

from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.core.models import (
    EngineCapabilities,
    EngineId,
    GenerationRequest,
    GenerationResult,
)
from app.engines.base import BaseTTSEngine, EngineStatus

logger = logging.getLogger("zack_studio.engines.piper")


class PiperTTSEngine(BaseTTSEngine):
    """Adapter for Piper ONNX neural TTS (MIT license, fast CPU-only offline speech)."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.PIPER_TTS.value,
        display_name="Piper TTS (Lightweight CPU)",
        version="1.2 (ONNX)",
        repo_id="rhasspy/piper-voices",
        license_name="MIT",
        license_verified=True,
        commercial_use_allowed=True,
        native_sample_rate=22050,
        supports_zero_shot_cloning=False,
        supports_cross_lingual_cloning=False,
        supports_voice_design=False,
        supports_emotion_control=False,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Chinese Mandarin",
            "French",
            "German",
            "Spanish",
            "Italian",
            "Portuguese",
            "Russian",
            "Vietnamese",
            "Dutch",
            "Polish",
            "Turkish",
            "Arabic",
            "Greek",
            "Swedish",
            "Danish",
            "Norwegian",
            "Finnish",
        ],
        min_vram_gb=0.0,
        min_ram_gb=1.0,
        estimated_size_gb=0.08,
        runtime_package="piper",
        khmer_support_note="No official Khmer voice pack in rhasspy/piper-voices",
        description=(
            "Ultra-lightweight offline ONNX neural TTS that runs faster than real-time on any CPU."
        ),
    )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def _find_onnx_voices(self) -> List[Path]:
        if not self.local_model_path.exists():
            return []
        return sorted(self.local_model_path.rglob("*.onnx"))

    def get_preset_voices(self) -> List[Dict[str, str]]:
        found = self._find_onnx_voices()
        if found:
            return [
                {"id": str(p), "name": p.stem, "gender": "Unspecified", "language": "English"}
                for p in found
            ]
        return [
            {"id": "en_US-lessac-medium", "name": "Lessac (US English ONNX)", "gender": "Female", "language": "English"},
            {"id": "en_US-ryan-medium", "name": "Ryan (US English Male ONNX)", "gender": "Male", "language": "English"},
            {"id": "vi_VN-vais1000-medium", "name": "VAIS1000 (Vietnamese ONNX)", "gender": "Female", "language": "Vietnamese"},
        ]

    def load(self, device: str = "auto") -> None:
        onnx_files = self._find_onnx_voices()
        if not onnx_files:
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(
                f"No Piper .onnx voice files found in '{self.local_model_path}'. "
                "Download a Piper voice pack or install from AI Models Manager."
            )
        self.status = EngineStatus.LOADING
        self.device = "cpu"
        try:
            from piper import PiperVoice  # type: ignore

            self._model = PiperVoice.load(str(onnx_files[0]))
            self.status = EngineStatus.READY
            self.last_error = ""
            logger.info("Piper TTS loaded (%s)", onnx_files[0].name)
        except ImportError as exc:
            self.status = EngineStatus.ERROR
            self.last_error = "Python package 'piper-tts' is not installed."
            raise RuntimeError("Install Piper TTS runtime via: pip install piper-tts") from exc
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load Piper TTS: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not verified for Piper TTS.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="Piper TTS is not loaded.",
            )
        try:
            if progress_cb:
                progress_cb(30, "Synthesizing with Piper ONNX...")
            out_path = Path(request.output_path or (self.model_dir / "piper_out.wav"))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_path), "wb") as wf:
                self._model.synthesize(request.text, wf)
            duration = self.apply_post_pitch_and_speed(
                out_path,
                pitch_semitones=request.settings.pitch,
                speed=request.settings.speed,
                apply_speed=abs(request.settings.speed - 1.0) > 0.02,
            )
            if progress_cb:
                progress_cb(100, "Piper TTS synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=self.capabilities.native_sample_rate,
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("Piper TTS synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Piper TTS synthesis error: {exc}",
            )
