"""AI Voice Translator & Dubbing service: transcribe, translate (Khmer/EN/ZH/etc.), dub with speaker voices, sync & mux."""

from __future__ import annotations

import logging
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from app.core.config import AppSettings
from app.core.hardware import release_gpu_memory
from app.core.models import (
    GenerationRequest,
    LANGUAGE_ISO_CODES,
    SubtitleSegment,
    VoiceProfile,
    VoiceSettings,
)
from app.engines.model_manager import ModelManager
from app.services.audio_processor import AudioProcessor
from app.services.stt_service import STTService

logger = logging.getLogger("zack_studio.translator")

# NLLB-200 Flores-200 language codes
_NLLB_CODES: Dict[str, str] = {
    "English": "eng_Latn",
    "Khmer": "khm_Khmr",
    "Chinese Mandarin": "zho_Hans",
    "Japanese": "jpn_Jpan",
    "Korean": "kor_Hang",
    "Thai": "tha_Thai",
    "Vietnamese": "vie_Latn",
    "Indonesian": "ind_Latn",
    "Malay": "zsm_Latn",
    "Filipino": "tgl_Latn",
    "Burmese": "mya_Mymr",
    "Lao": "lao_Laoo",
    "Hindi": "hin_Deva",
    "Arabic": "arb_Arab",
    "French": "fra_Latn",
    "German": "deu_Latn",
    "Spanish": "spa_Latn",
    "Portuguese": "por_Latn",
    "Italian": "ita_Latn",
    "Russian": "rus_Cyrl",
    "Turkish": "tur_Latn",
    "Dutch": "nld_Latn",
    "Swedish": "swe_Latn",
    "Danish": "dan_Latn",
    "Norwegian": "nob_Latn",
    "Finnish": "fin_Latn",
    "Greek": "ell_Grek",
    "Polish": "pol_Latn",
    "Hebrew": "heb_Hebr",
    "Swahili": "swh_Latn",
}


@dataclass
class DubbingResult:
    success: bool
    translated_dialogue_path: str = ""
    bgm_track_path: str = ""
    final_mixed_audio_path: str = ""
    final_video_path: str = ""
    segments: List[SubtitleSegment] = field(default_factory=list)
    error_message: str = ""


class TranslatorService:
    """End-to-end multilingual text translation & speaker-matched audio/video dubbing pipeline."""

    def __init__(self, settings: AppSettings, model_manager: ModelManager, stt_service: STTService) -> None:
        self.settings = settings
        self.model_manager = model_manager
        self.stt_service = stt_service
        self._nllb_model = None
        self._nllb_tokenizer = None

    def unload_translator(self) -> None:
        self._nllb_model = None
        self._nllb_tokenizer = None
        release_gpu_memory()

    def translate_texts(
        self,
        texts: List[str],
        source_language: str,
        target_language: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> List[str]:
        """Translate a list of dialogue lines using local NLLB-200, Argos Translate, or optional deep-translator."""
        if not texts:
            return []
        if source_language == target_language:
            return list(texts)

        # 1. Local offline NLLB-200 model (in models/nllb_200_600m)
        nllb_dir = Path(self.settings.model_dir) / "nllb_200_600m"
        if nllb_dir.exists() and (nllb_dir / "config.json").exists():
            try:
                return self._translate_nllb(texts, source_language, target_language, nllb_dir, progress_cb)
            except Exception as exc:
                logger.warning("Local NLLB translation failed: %s", exc)

        # 2. Local offline Argos Translate (if installed)
        try:
            import argostranslate.translate  # type: ignore

            src_iso = LANGUAGE_ISO_CODES.get(source_language, "en")
            tgt_iso = LANGUAGE_ISO_CODES.get(target_language, "en")
            out: List[str] = []
            for i, line in enumerate(texts):
                out.append(argostranslate.translate.translate(line, src_iso, tgt_iso))
                if progress_cb:
                    progress_cb(int(((i + 1) / len(texts)) * 100), f"Translated {i + 1}/{len(texts)} (Argos)...")
            return out
        except Exception:
            pass

        # 3. Optional deep-translator (when online and installed)
        try:
            from deep_translator import GoogleTranslator  # type: ignore

            src_iso = LANGUAGE_ISO_CODES.get(source_language, "auto")
            tgt_iso = LANGUAGE_ISO_CODES.get(target_language, "en")
            if tgt_iso == "zh":
                tgt_iso = "zh-CN"
            tr = GoogleTranslator(source=src_iso, target=tgt_iso)
            out = []
            for i, line in enumerate(texts):
                out.append(tr.translate(line) if line.strip() else "")
                if progress_cb:
                    progress_cb(int(((i + 1) / len(texts)) * 100), f"Translated {i + 1}/{len(texts)}...")
            return out
        except Exception as exc:
            raise RuntimeError(
                "No local translation model installed.\n"
                "Download 'NLLB-200 Distilled 600M' from AI Models Manager for 100% offline Khmer/English/Chinese "
                "translation, or install 'deep-translator' / 'argostranslate'.\n"
                f"You can also edit the Translated column manually before dubbing. ({exc})"
            ) from exc

    def _translate_nllb(
        self,
        texts: List[str],
        source_language: str,
        target_language: str,
        model_dir: Path,
        progress_cb: Optional[Callable[[int, str], None]],
    ) -> List[str]:
        import torch  # type: ignore
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore

        src_code = _NLLB_CODES.get(source_language, "eng_Latn")
        tgt_code = _NLLB_CODES.get(target_language, "eng_Latn")
        device = "cuda" if (self.settings.compute_device != "cpu" and torch.cuda.is_available()) else "cpu"

        if self._nllb_model is None or self._nllb_tokenizer is None:
            if progress_cb:
                progress_cb(10, "Loading local NLLB-200 offline translator...")
            self._nllb_tokenizer = AutoTokenizer.from_pretrained(str(model_dir), src_lang=src_code)
            self._nllb_model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).to(device)
        else:
            self._nllb_tokenizer.src_lang = src_code

        tgt_token_id = self._nllb_tokenizer.convert_tokens_to_ids(tgt_code)
        results: List[str] = []
        for idx, line in enumerate(texts):
            if not line.strip():
                results.append("")
                continue
            encoded = self._nllb_tokenizer(line, return_tensors="pt", truncation=True, max_length=512).to(device)
            generated = self._nllb_model.generate(
                **encoded,
                forced_bos_token_id=tgt_token_id,
                max_new_tokens=512,
            )
            results.append(self._nllb_tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip())
            if progress_cb:
                progress_cb(15 + int(((idx + 1) / len(texts)) * 85), f"Translated {idx + 1}/{len(texts)} (NLLB-200)...")
        return results

    def synthesize_dubbed_timeline(
        self,
        *,
        source_media_path: str | Path,
        segments: List[SubtitleSegment],
        target_language: str,
        engine_id: str,
        speaker_voice_map: Dict[str, Optional[VoiceProfile]],
        default_voice_id: Optional[str] = None,
        output_dir: str | Path,
        preserve_bgm: bool = True,
        bgm_volume: float = 0.75,
        fit_timing: bool = True,
        speed_scale: float = 1.0,
        export_video: bool = False,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> DubbingResult:
        """Synthesize translated lines per speaker, align to original timestamps, mix BGM, and optionally remux MP4."""
        src = Path(source_media_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if not segments:
            return DubbingResult(success=False, error_message="No translated segments to synthesize.")

        try:
            # 1. Determine original total duration and extract/separate BGM if requested
            if progress_cb:
                progress_cb(5, "Extracting original timeline & background audio...")
            is_video = src.suffix.lower() in (".mp4", ".mkv", ".mov", ".avi", ".webm")
            orig_audio_wav = out_dir / f"orig_audio_{uuid.uuid4().hex[:6]}.wav"
            if is_video:
                AudioProcessor.extract_audio_from_video(src, orig_audio_wav, sample_rate=48000)
            else:
                y_orig, sr_orig = AudioProcessor.load_audio(src, target_sr=48000)
                AudioProcessor.save_wav(y_orig, 48000, orig_audio_wav)

            orig_samples, target_sr = AudioProcessor.load_audio(orig_audio_wav, target_sr=48000)
            total_samples = max(len(orig_samples), int((max(s.end_sec for s in segments) + 1.0) * target_sr))

            bgm_path = ""
            if preserve_bgm:
                if progress_cb:
                    progress_cb(12, "Separating background music & sound effects...")
                _, bgm_path = AudioProcessor.separate_voice_and_music(orig_audio_wav, out_dir / "stems")

            # 2. Synthesize each translated segment with matched speaker voice & place on timeline
            timeline = np.zeros(total_samples, dtype=np.float32)
            with tempfile.TemporaryDirectory(prefix="zack_dub_") as tmp_dir:
                for idx, seg in enumerate(segments):
                    if cancel_check and cancel_check():
                        return DubbingResult(success=False, error_message="Dubbing cancelled by user.")

                    line_text = seg.translated_text.strip() or seg.text.strip()
                    if not line_text:
                        continue

                    speaker_key = seg.speaker or "Speaker 1"
                    voice_prof = speaker_voice_map.get(speaker_key)
                    use_engine = voice_prof.engine_id if voice_prof else engine_id
                    seg_wav = Path(tmp_dir) / f"seg_{idx:04d}.wav"

                    req = GenerationRequest(
                        text=line_text,
                        engine_id=use_engine,
                        language=target_language,
                        voice_id=None if voice_prof else default_voice_id,
                        voice_profile=voice_prof,
                        settings=VoiceSettings(speed=speed_scale, sample_rate=target_sr),
                        output_path=str(seg_wav),
                    )
                    res = self.model_manager.synthesize_with_fallback(req, allow_fallback=True)
                    if not res.success:
                        return DubbingResult(
                            success=False,
                            error_message=f"Segment #{seg.index} synthesis failed: {res.error_message}",
                        )

                    # Time-fit generated speech gently to slot if longer than available window
                    slot_dur = max(0.35, seg.end_sec - seg.start_sec)
                    if fit_timing and res.duration_sec > slot_dur * 1.08:
                        ratio = min(1.55, res.duration_sec / slot_dur)
                        AudioProcessor.apply_effects(res.audio_path, res.audio_path, speed=ratio)

                    clip, _ = AudioProcessor.load_audio(res.audio_path, target_sr=target_sr)
                    start_idx = max(0, int(seg.start_sec * target_sr))
                    end_idx = start_idx + len(clip)
                    if end_idx > len(timeline):
                        timeline = np.pad(timeline, (0, end_idx - len(timeline)))
                    timeline[start_idx:end_idx] += clip

                    if progress_cb:
                        pct = 18 + int(((idx + 1) / len(segments)) * 68)
                        progress_cb(pct, f"Dubbed {idx + 1}/{len(segments)} ({speaker_key})...")

            # Peak-safe dialogue track
            peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
            if peak > 0.96:
                timeline *= 0.96 / peak

            dialogue_path = str(out_dir / f"translated_dialogue_{uuid.uuid4().hex[:6]}.wav")
            AudioProcessor.save_wav(timeline, target_sr, dialogue_path)

            # 3. Mix preserved BGM with translated dialogue
            final_audio_path = str(out_dir / f"translated_final_{uuid.uuid4().hex[:6]}.wav")
            if preserve_bgm and bgm_path and Path(bgm_path).exists():
                if progress_cb:
                    progress_cb(90, "Mixing translated voices with preserved BGM/SFX...")
                AudioProcessor.mix_multitrack(
                    dialogue_path,
                    bgm_path,
                    final_audio_path,
                    voice_gain=1.0,
                    bgm_gain=bgm_volume,
                    loop_bgm=False,
                    auto_duck=True,
                )
            else:
                AudioProcessor.save_wav(timeline, target_sr, final_audio_path)

            # 4. Optional MP4 video remux (preserving original video stream)
            final_video = ""
            if export_video and is_video:
                if progress_cb:
                    progress_cb(95, "Muxing translated audio into MP4 video...")
                final_video = AudioProcessor.mux_audio_into_video(
                    src,
                    final_audio_path,
                    out_dir / f"{src.stem}_translated_{target_language.replace(' ', '_')}.mp4",
                )

            if progress_cb:
                progress_cb(100, "AI Voice Translation complete.")
            return DubbingResult(
                success=True,
                translated_dialogue_path=dialogue_path,
                bgm_track_path=bgm_path,
                final_mixed_audio_path=final_audio_path,
                final_video_path=final_video,
                segments=segments,
            )
        except Exception as exc:
            logger.exception("Voice translation dubbing failed")
            return DubbingResult(success=False, error_message=str(exc))
