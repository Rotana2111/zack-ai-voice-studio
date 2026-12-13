"""Qwen3-TTS Engine Adapter (Multilingual Speech, Voice Cloning, Voice Design, Speaker Control)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Dict, List, Optional

from app.core.models import (
    EngineCapabilities,
    EngineId,
    GenerationRequest,
    GenerationResult,
)
from app.engines.base import BaseTTSEngine, EngineStatus

logger = logging.getLogger("zack_studio.engines.qwen3_tts")


class Qwen3TTSEngine(BaseTTSEngine):
    """Adapter for Qwen3-TTS (multilingual, voice cloning, voice design)."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.QWEN3_TTS.value,
        display_name="Qwen3-TTS",
        version="1.0",
        repo_id="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        license_name="Apache-2.0",
        license_verified=True,
        native_sample_rate=24000,
        supports_zero_shot_cloning=True,
        supports_cross_lingual_cloning=True,
        supports_voice_design=True,
        supports_emotion_control=True,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Chinese Mandarin",
            "Japanese",
            "Korean",
            "French",
            "German",
            "Spanish",
            "Portuguese",
            "Italian",
            "Russian",
        ],
        min_vram_gb=4.0,
        min_ram_gb=8.0,
        estimated_size_gb=3.5,
        runtime_package="qwen_tts",
        khmer_support_note="Not natively verified for Khmer (10 major languages)",
        description=(
            "Multilingual speech generation with speaker control, zero-shot voice cloning, "
            "and text-guided voice design."
        ),
    )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def get_preset_voices(self) -> List[Dict[str, str]]:
        return [
            {"id": "qwen3_chelsie", "name": "Chelsie (Clear Female)", "gender": "Female", "language": "English"},
            {"id": "qwen3_ethan", "name": "Ethan (Professional Male)", "gender": "Male", "language": "English"},
            {"id": "qwen3_serena", "name": "Serena (Warm Mandarin)", "gender": "Female", "language": "Chinese Mandarin"},
        ]

    def load(self, device: str = "auto") -> None:
        if not self.is_installed():
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(f"Qwen3-TTS model files not found in '{self.local_model_path}'.")
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        try:
            from qwen_tts import Qwen3TTSModel  # type: ignore

            self._model = Qwen3TTSModel.from_pretrained(
                str(self.local_model_path),
                device_map=self.device,
            )
            self.status = EngineStatus.READY
            self.last_error = ""
            logger.info("Qwen3-TTS loaded on %s", self.device)
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load Qwen3-TTS: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not verified for Qwen3-TTS.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="Qwen3-TTS is not loaded.",
            )
        try:
            if progress_cb:
                progress_cb(30, "Running Qwen3-TTS inference...")
            ref_wav = None
            if request.voice_profile and request.voice_profile.reference_audio_path:
                if not request.voice_profile.consent_confirmed:
                    return GenerationResult(
                        success=False,
                        engine_id=self.engine_id,
                        error_message="Consent confirmation is required for cloned voices.",
                    )
                ref_wav = request.voice_profile.reference_audio_path

            if ref_wav and hasattr(self._model, "generate_voice_clone"):
                wavs, sr = self._model.generate_voice_clone(
                    text=request.text,
                    language=request.language,
                    ref_audio=ref_wav,
                )
            elif (request.voice_prompt or (request.voice_profile and request.voice_profile.voice_prompt)) and hasattr(
                self._model, "generate_voice_design"
            ):
                instruct = request.voice_prompt or request.voice_profile.voice_prompt  # type: ignore[union-attr]
                wavs, sr = self._model.generate_voice_design(
                    text=request.text,
                    language=request.language,
                    instruct=instruct,
                )
            else:
                wavs, sr = self._model.generate_custom_voice(
                    text=request.text,
                    language=request.language,
                    speaker=request.voice_id or "Chelsie",
                    instruct=f"{request.settings.emotion}, {request.settings.speaking_style}",
                )

            out_path = Path(request.output_path or (self.model_dir / "qwen3_out.wav"))
            duration = self.write_wav(wavs[0], int(sr), out_path)
            if progress_cb:
                progress_cb(100, "Qwen3-TTS synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=int(sr),
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("Qwen3-TTS synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Qwen3-TTS synthesis error: {exc}",
            )
