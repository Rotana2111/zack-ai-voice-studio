"""F5-TTS Engine Adapter (Fast Flow-Matching Expressive Zero-Shot Voice Cloning)."""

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

logger = logging.getLogger("zack_studio.engines.f5_tts")


class F5TTSEngine(BaseTTSEngine):
    """Adapter for SWivid/F5-TTS (fast expressive voice cloning, MIT license)."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.F5_TTS.value,
        display_name="F5-TTS",
        version="1.1 (Flow-Matching)",
        repo_id="SWivid/F5-TTS",
        license_name="MIT",
        license_verified=True,
        commercial_use_allowed=True,
        native_sample_rate=24000,
        supports_zero_shot_cloning=True,
        supports_cross_lingual_cloning=True,
        supports_voice_design=False,
        supports_emotion_control=True,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Chinese Mandarin",
        ],
        min_vram_gb=4.0,
        min_ram_gb=8.0,
        estimated_size_gb=1.35,
        runtime_package="f5_tts",
        khmer_support_note="Not natively trained on Khmer (base checkpoint is EN/ZH)",
        description=(
            "Fast diffusion flow-matching TTS for expressive zero-shot voice cloning in English and Mandarin."
        ),
    )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def get_preset_voices(self) -> List[Dict[str, str]]:
        return [
            {"id": "f5_default_en", "name": "F5 Reference Voice (Upload Clone)", "gender": "Unspecified", "language": "English"},
        ]

    def load(self, device: str = "auto") -> None:
        if not self.is_installed():
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(f"F5-TTS model weights not found in '{self.local_model_path}'.")
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        try:
            from f5_tts.api import F5TTS  # type: ignore

            ckpt = next(self.local_model_path.rglob("*.safetensors"), None) or next(
                self.local_model_path.rglob("*.pt"), None
            )
            self._model = F5TTS(
                ckpt_file=str(ckpt) if ckpt else "",
                device=self.device,
            )
            self.status = EngineStatus.READY
            self.last_error = ""
            logger.info("F5-TTS loaded on %s", self.device)
        except ImportError as exc:
            self.status = EngineStatus.ERROR
            self.last_error = "Python package 'f5-tts' is not installed. Run: pip install f5-tts"
            raise RuntimeError("Install F5-TTS runtime via: pip install f5-tts") from exc
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load F5-TTS: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not verified for F5-TTS.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="F5-TTS is not loaded.",
            )
        if not request.voice_profile or not request.voice_profile.reference_audio_path:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="F5-TTS requires an authorized reference voice profile.",
            )
        if not request.voice_profile.consent_confirmed:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="Consent confirmation is required before using a cloned voice.",
            )
        try:
            if progress_cb:
                progress_cb(30, "Running F5-TTS flow-matching synthesis...")
            out_path = Path(request.output_path or (self.model_dir / "f5_out.wav"))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            wav, sr, _ = self._model.infer(
                ref_file=request.voice_profile.reference_audio_path,
                ref_text=request.voice_profile.reference_transcript or "",
                gen_text=request.text,
                speed=float(request.settings.speed),
                cfg_strength=1.5 + float(request.settings.similarity) * 1.5,
                file_wave=str(out_path),
            )
            duration = self.write_wav(wav, int(sr), out_path) if not out_path.exists() else self.apply_post_pitch_and_speed(
                out_path, pitch_semitones=request.settings.pitch
            )
            if progress_cb:
                progress_cb(100, "F5-TTS synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=int(sr),
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("F5-TTS synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"F5-TTS synthesis error: {exc}",
            )
