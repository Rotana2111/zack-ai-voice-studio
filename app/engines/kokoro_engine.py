"""Kokoro Lightweight Local TTS Engine Adapter (Offline Weights & Local Voices)."""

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

logger = logging.getLogger("zack_studio.engines.kokoro")


class KokoroEngine(BaseTTSEngine):
    """Adapter for Kokoro-82M lightweight, fast local TTS using local weights & voice packs."""

    _CAPABILITIES = EngineCapabilities(
        engine_id=EngineId.KOKORO.value,
        display_name="Kokoro (Fast Local 82M)",
        version="1.0 (82M)",
        repo_id="hexgrad/Kokoro-82M",
        license_name="Apache-2.0",
        license_verified=True,
        commercial_use_allowed=True,
        native_sample_rate=24000,
        supports_zero_shot_cloning=False,
        supports_cross_lingual_cloning=False,
        supports_voice_design=False,
        supports_emotion_control=False,
        supports_speed_control=True,
        verified_languages=[
            "English",
            "Japanese",
            "Chinese Mandarin",
            "French",
            "Spanish",
            "Italian",
            "Portuguese",
            "Hindi",
        ],
        min_vram_gb=1.0,
        min_ram_gb=2.0,
        estimated_size_gb=0.35,
        runtime_package="kokoro",
        khmer_support_note="Not supported (Latin/CJK/Hindi preset voices only)",
        description=(
            "Ultra-fast 82M-parameter local TTS engine with 50+ preset voices; runs smoothly on CPU or low-VRAM GPUs."
        ),
    )

    _LANG_TO_CODE = {
        "English": "a",
        "Japanese": "j",
        "Chinese Mandarin": "z",
        "French": "f",
        "Spanish": "e",
        "Italian": "i",
        "Portuguese": "p",
        "Hindi": "h",
    }

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._CAPABILITIES

    def get_preset_voices(self) -> List[Dict[str, str]]:
        voices = [
            {"id": "af_heart", "name": "Heart (American Female)", "gender": "Female", "language": "English"},
            {"id": "af_bella", "name": "Bella (American Female)", "gender": "Female", "language": "English"},
            {"id": "af_sarah", "name": "Sarah (American Female)", "gender": "Female", "language": "English"},
            {"id": "am_michael", "name": "Michael (American Male)", "gender": "Male", "language": "English"},
            {"id": "am_fenrir", "name": "Fenrir (Deep Male)", "gender": "Male", "language": "English"},
            {"id": "am_adam", "name": "Adam (American Male)", "gender": "Male", "language": "English"},
            {"id": "bf_emma", "name": "Emma (British Female)", "gender": "Female", "language": "English"},
            {"id": "bm_george", "name": "George (British Male)", "gender": "Male", "language": "English"},
            {"id": "jf_alpha", "name": "Alpha (Japanese Female)", "gender": "Female", "language": "Japanese"},
            {"id": "jm_kumo", "name": "Kumo (Japanese Male)", "gender": "Male", "language": "Japanese"},
            {"id": "zf_xiaobei", "name": "Xiaobei (Mandarin Female)", "gender": "Female", "language": "Chinese Mandarin"},
            {"id": "zf_xiaoxiao", "name": "Xiaoxiao (Mandarin Female)", "gender": "Female", "language": "Chinese Mandarin"},
            {"id": "zm_yunxi", "name": "Yunxi (Mandarin Male)", "gender": "Male", "language": "Chinese Mandarin"},
            {"id": "zm_yunjian", "name": "Yunjian (Mandarin Male)", "gender": "Male", "language": "Chinese Mandarin"},
        ]
        # Also include any additional local .pt voices present on disk
        vdir = self.local_model_path / "voices"
        known = {v["id"] for v in voices}
        if vdir.exists():
            for pt in sorted(vdir.glob("*.pt")):
                vid = pt.stem
                if vid not in known:
                    voices.append({"id": vid, "name": f"{vid} (Local)", "gender": "Unspecified", "language": "English"})
        return voices

    def _build_local_pipeline(self, lang_code: str):
        from kokoro import KModel, KPipeline  # type: ignore

        cfg = self.local_model_path / "config.json"
        pth = self.local_model_path / "kokoro-v1_0.pth"
        if cfg.exists() and pth.exists():
            kmodel = KModel(config=str(cfg), model=str(pth)).to(self.device).eval()
            return KPipeline(lang_code=lang_code, model=kmodel, device=self.device)
        return KPipeline(lang_code=lang_code, device=self.device)

    def load(self, device: str = "auto") -> None:
        if not self.is_installed():
            self.status = EngineStatus.NOT_INSTALLED
            raise RuntimeError(f"Kokoro model files not found in '{self.local_model_path}'.")
        self.status = EngineStatus.LOADING
        self.device = self.resolve_device(device)
        try:
            self._model = self._build_local_pipeline("a")
            self.status = EngineStatus.READY
            self.last_error = ""
            logger.info("Kokoro loaded on %s", self.device)
        except ImportError as exc:
            self.status = EngineStatus.ERROR
            self.last_error = "Python package 'kokoro' is not installed. Run: pip install kokoro"
            raise RuntimeError(
                "Kokoro model weights are present locally, but the 'kokoro' Python package is not installed.\n"
                "Install it in .venv with: .venv\\Scripts\\pip.exe install kokoro>=0.9.4"
            ) from exc
        except Exception as exc:
            self.status = EngineStatus.ERROR
            self.last_error = str(exc)
            raise RuntimeError(f"Failed to load Kokoro: {exc}") from exc

    def synthesize(
        self,
        request: GenerationRequest,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> GenerationResult:
        if not self.supports_language(request.language):
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Language '{request.language}' is not verified for Kokoro.",
            )
        if self._model is None:
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message="Kokoro is not loaded.",
            )
        try:
            import numpy as np

            if progress_cb:
                progress_cb(30, "Generating speech with Kokoro...")
            lang_code = self._LANG_TO_CODE.get(request.language, "a")
            if getattr(self._model, "lang_code", None) != lang_code:
                self._model = self._build_local_pipeline(lang_code)

            voice = request.voice_id or "af_heart"
            local_voice_pt = self.local_model_path / "voices" / f"{voice}.pt"
            voice_arg = str(local_voice_pt) if local_voice_pt.exists() else voice

            audio_parts = []
            for _, _, audio in self._model(request.text, voice=voice_arg, speed=request.settings.speed):
                audio_parts.append(np.asarray(audio, dtype=np.float32))

            wav = np.concatenate(audio_parts) if audio_parts else np.zeros(0, dtype=np.float32)
            out_path = Path(request.output_path or (self.model_dir / "kokoro_out.wav"))
            duration = self.write_wav(wav, self.capabilities.native_sample_rate, out_path)
            if abs(request.settings.pitch) > 0.05:
                duration = self.apply_post_pitch_and_speed(out_path, pitch_semitones=request.settings.pitch)
            if progress_cb:
                progress_cb(100, "Kokoro synthesis complete.")
            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=self.capabilities.native_sample_rate,
                duration_sec=duration,
                engine_id=self.engine_id,
                model_version=self.capabilities.version,
            )
        except Exception as exc:
            logger.exception("Kokoro synthesis failed")
            return GenerationResult(
                success=False,
                engine_id=self.engine_id,
                error_message=f"Kokoro synthesis error: {exc}",
            )
