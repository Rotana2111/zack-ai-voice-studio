"""CosyVoice 3 Engine Adapter (Cross-Language Voice Cloning & Natural Conversational Speech)."""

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

logger = logging.getLogger("zack_studio.engines.cosyvoice3")


class CosyVoice3Engine(BaseTTSEngine):
    """Adapter for FunAudioLLM CosyVoice 3."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.COSYVOICE3.value,
        display_name="CosyVoice 3",
        version="3.0",
        repo_id="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        license_name="Apache-2.0",
        license_verified=True,
        native_sample_rate=24000,
        supports_zero_shot_cloning=True,
        supports_cross_lingual_cloning=True,
        supports_voice_design=False,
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
            "Italian",
            "Russian",
        ],
        min_vram_gb=4.0,
        min_ram_gb=8.0,
        estimated_size_gb=1.8,
        runtime_package="cosyvoice",
        khmer_support_note="Not natively verified for Khmer (EN/ZH/JA/KO/EU)",
        description=(
            "Natural conversational speech and high-fidelity cross-language zero-shot voice cloning."
        ),
    )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def get_preset_voices(self) -> List[Dict[str, str]]:
        return [
            {"id": "cosy_en_m", "name": "Cosy English Male", "gender": "Male", "language": "English"},
            {"id": "cosy_en_f", "name": "Cosy English Female", "gender": "Female", "language": "English"},
            {"id": "cosy_zh_f", "name": "Cosy Mandarin Female", "gender": "Female", "language": "Chinese Mandarin"},
        ]

    def load(self, device: str = "auto") -> None:
        if not self.is_installed():
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(f"CosyVoice 3 model files not found in '{self.local_model_path}'.")
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        try:
            from cosyvoice.cli.cosyvoice import CosyVoice2 as CosyVoiceRuntime  # type: ignore

            self._model = CosyVoiceRuntime(str(self.local_model_path))
            self.status = EngineStatus.READY
            self.last_error = ""
            logger.info("CosyVoice 3 loaded on %s", self.device)
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load CosyVoice 3: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not verified for CosyVoice 3.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="CosyVoice 3 is not loaded.",
            )
        try:
            import numpy as np

            if progress_cb:
                progress_cb(30, "Running CosyVoice 3 inference...")
            ref_wav = request.voice_profile.reference_audio_path if request.voice_profile else ""
            if ref_wav and not request.voice_profile.consent_confirmed:  # type: ignore[union-attr]
                return GenerationResult(
                    success=False,
                    engine_id=self.engine_id,
                    error_message="Consent confirmation is required for cloned voices.",
                )

            chunks = []
            if ref_wav and hasattr(self._model, "inference_cross_lingual"):
                for out in self._model.inference_cross_lingual(
                    request.text, ref_wav, stream=False, speed=request.settings.speed
                ):
                    chunks.append(out["tts_speech"].squeeze().cpu().numpy())
            else:
                for out in self._model.inference_sft(
                    request.text, request.voice_id or "中文女", stream=False, speed=request.settings.speed
                ):
                    chunks.append(out["tts_speech"].squeeze().cpu().numpy())

            wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            out_path = Path(request.output_path or (self.model_dir / "cosyvoice3_out.wav"))
            duration = self.write_wav(wav, self.capabilities.native_sample_rate, out_path)
            if progress_cb:
                progress_cb(100, "CosyVoice 3 synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=self.capabilities.native_sample_rate,
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("CosyVoice 3 synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"CosyVoice 3 synthesis error: {exc}",
            )
