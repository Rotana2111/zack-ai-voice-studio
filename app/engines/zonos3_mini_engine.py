"""Zonos 3 Mini Optional Engine Adapter (with model availability and license validation)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional

from app.core.models import (
    EngineCapabilities,
    EngineId,
    GenerationRequest,
    GenerationResult,
)
from app.engines.base import BaseTTSEngine, EngineStatus

logger = logging.getLogger("zack_studio.engines.zonos3_mini")


class Zonos3MiniEngine(BaseTTSEngine):
    """Optional Zonos 3 Mini adapter; only enables after validating availability & license."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.ZONOS3_MINI.value,
        display_name="Zonos 3 Mini (Optional)",
        version="3.0-mini",
        repo_id="Zyphra/Zonos-v0.1-transformer",
        license_name="Apache-2.0 (Verify local LICENSE before enabling)",
        license_verified=False,
        native_sample_rate=44100,
        supports_zero_shot_cloning=True,
        supports_cross_lingual_cloning=False,
        supports_voice_design=False,
        supports_emotion_control=True,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Japanese",
            "Chinese Mandarin",
            "French",
            "German",
        ],
        min_vram_gb=4.0,
        min_ram_gb=8.0,
        estimated_size_gb=2.2,
        runtime_package="zonos",
        khmer_support_note="Not supported (EN/JA/ZH/FR/DE only)",
        description=(
            "Optional voice-cloning engine with fine-grained emotion and speaking-rate conditioning. "
            "Requires local license and model availability validation."
        ),
        requires_explicit_license_check=True,
    )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def validate_availability_and_license(self) -> tuple[bool, str]:
        if not self.is_installed():
            return False, "Model weights are not installed locally."
        license_file = self.local_model_path / "LICENSE"
        manifest_file = self.local_model_path / "license_verified.json"
        if license_file.exists() or manifest_file.exists():
            if manifest_file.exists():
                try:
                    data = json.loads(manifest_file.read_text(encoding="utf-8"))
                    if not data.get("accepted", False):
                        return False, "License manifest present but not accepted."
                except Exception:
                    return False, "Invalid license_verified.json."
            return True, "Model and license validated."
        return (
            False,
            f"Missing LICENSE or license_verified.json in '{self.local_model_path}'.",
        )

    def load(self, device: str = "auto") -> None:
        ok, msg = self.validate_availability_and_license()
        if not ok:
            self.status = EngineStatus.ERROR
            self.last_error = msg
            raise RuntimeError(f"Zonos 3 Mini blocked: {msg}")
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        try:
            from zonos.model import Zonos  # type: ignore

            self._model = Zonos.from_pretrained(str(self.local_model_path), device=self.device)
            self.status = EngineStatus.READY
            self.last_error = ""
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load Zonos 3 Mini: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not verified for Zonos 3 Mini.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="Zonos 3 Mini is not loaded.",
            )
        try:
            import torch  # type: ignore
            from zonos.conditioning import make_cond_dict  # type: ignore

            if progress_cb:
                progress_cb(35, "Generating speech with Zonos 3 Mini...")

            speaker = None
            if request.voice_profile and request.voice_profile.reference_audio_path:
                if not request.voice_profile.consent_confirmed:
                    return GenerationResult(
                        success=False,
                        engine_id=self.engine_id,
                        error_message="Consent confirmation is required for cloned voices.",
                    )
                import torchaudio  # type: ignore

                wav_ref, sr_ref = torchaudio.load(request.voice_profile.reference_audio_path)
                speaker = self._model.make_speaker_embedding(wav_ref, sr_ref)

            cond_dict = make_cond_dict(text=request.text, speaker=speaker, language="en-us")
            conditioning = self._model.prepare_conditioning(cond_dict)
            codes = self._model.generate(conditioning)
            wavs = self._model.autoencoder.decode(codes).cpu().squeeze().numpy()

            out_path = Path(request.output_path or (self.model_dir / "zonos_out.wav"))
            duration = self.write_wav(wavs, self.capabilities.native_sample_rate, out_path)
            if progress_cb:
                progress_cb(100, "Zonos 3 Mini synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=self.capabilities.native_sample_rate,
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("Zonos 3 Mini synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Zonos 3 Mini synthesis error: {exc}",
            )
