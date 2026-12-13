"""Coqui XTTS-v2 Engine Adapter (17-Language Voice Cloning — CPML Non-Commercial License)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.core.models import (
    EngineCapabilities,
    EngineId,
    GenerationRequest,
    GenerationResult,
    LANGUAGE_ISO_CODES,
)
from app.engines.base import BaseTTSEngine, EngineStatus

logger = logging.getLogger("zack_studio.engines.xtts_v2")


class XTTSv2Engine(BaseTTSEngine):
    """Adapter for Coqui XTTS-v2 (CPML license — non-commercial unless licensed)."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.XTTS_V2.value,
        display_name="XTTS-v2 (Coqui)",
        version="2.0.2",
        repo_id="coqui/XTTS-v2",
        license_name="CPML (Non-Commercial without license)",
        license_verified=True,
        commercial_use_allowed=False,
        native_sample_rate=24000,
        supports_zero_shot_cloning=True,
        supports_cross_lingual_cloning=True,
        supports_voice_design=False,
        supports_emotion_control=False,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Spanish",
            "French",
            "German",
            "Italian",
            "Portuguese",
            "Polish",
            "Turkish",
            "Russian",
            "Dutch",
            "Arabic",
            "Chinese Mandarin",
            "Japanese",
            "Korean",
            "Hindi",
        ],
        min_vram_gb=4.0,
        min_ram_gb=8.0,
        estimated_size_gb=1.9,
        runtime_package="TTS",
        khmer_support_note="Not supported (17 languages only; no Khmer)",
        description=(
            "Multilingual 17-language voice cloning model. Note: Coqui Public Model License (CPML) "
            "restricts commercial use without a separate license."
        ),
    )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def get_preset_voices(self) -> List[Dict[str, str]]:
        return [
            {"id": "Claribel Dervla", "name": "Claribel Dervla (Female)", "gender": "Female", "language": "English"},
            {"id": "Damien Black", "name": "Damien Black (Male)", "gender": "Male", "language": "English"},
            {"id": "Daisy Studious", "name": "Daisy Studious (Female)", "gender": "Female", "language": "English"},
        ]

    def load(self, device: str = "auto") -> None:
        if not self.is_installed():
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(f"XTTS-v2 model weights not found in '{self.local_model_path}'.")
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        try:
            from TTS.api import TTS  # type: ignore

            self._model = TTS(model_path=str(self.local_model_path), config_path=str(self.local_model_path / "config.json")).to(self.device)
            self.status = EngineStatus.READY
            self.last_error = ""
            logger.info("XTTS-v2 loaded on %s", self.device)
        except ImportError as exc:
            self.status = EngineStatus.ERROR
            self.last_error = "Python package 'coqui-tts' (TTS) is not installed."
            raise RuntimeError("Install XTTS-v2 runtime via: pip install coqui-tts") from exc
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load XTTS-v2: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not supported by XTTS-v2.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="XTTS-v2 is not loaded.",
            )
        try:
            if progress_cb:
                progress_cb(30, "Running XTTS-v2 inference...")
            ref_wav = None
            if request.voice_profile and request.voice_profile.reference_audio_path:
                if not request.voice_profile.consent_confirmed:
                    return GenerationResult(
                        success=False,
                        engine_id=self.engine_id,
                        error_message="Consent confirmation is required for cloned voices.",
                    )
                ref_wav = request.voice_profile.reference_audio_path

            lang_iso = LANGUAGE_ISO_CODES.get(request.language, "en")
            if lang_iso == "zh":
                lang_iso = "zh-cn"
            out_path = Path(request.output_path or (self.model_dir / "xtts_out.wav"))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if ref_wav:
                self._model.tts_to_file(
                    text=request.text,
                    speaker_wav=ref_wav,
                    language=lang_iso,
                    speed=float(request.settings.speed),
                    file_path=str(out_path),
                )
            else:
                self._model.tts_to_file(
                    text=request.text,
                    speaker=request.voice_id or "Claribel Dervla",
                    language=lang_iso,
                    speed=float(request.settings.speed),
                    file_path=str(out_path),
                )
            duration = self.apply_post_pitch_and_speed(out_path, pitch_semitones=request.settings.pitch)
            if progress_cb:
                progress_cb(100, "XTTS-v2 synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=self.capabilities.native_sample_rate,
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("XTTS-v2 synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"XTTS-v2 synthesis error: {exc}",
            )
