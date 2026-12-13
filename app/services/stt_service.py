"""Speech-to-Text (STT) service: Whisper / faster-whisper / HF Whisper, VAD overlap chunking, speaker diarization."""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from app.core.config import AppSettings
from app.core.hardware import release_gpu_memory
from app.core.models import (
    ISO_TO_LANGUAGE,
    LANGUAGE_ISO_CODES,
    SubtitleSegment,
    WordTimestamp,
)
from app.services.audio_processor import AudioProcessor
from app.services.subtitle_service import SubtitleService
from app.services.text_processor import TextProcessor

logger = logging.getLogger("zack_studio.stt")


@dataclass
class TranscriptionResult:
    success: bool
    detected_language: str = "English"
    language_code: str = "en"
    duration_sec: float = 0.0
    segments: List[SubtitleSegment] = field(default_factory=list)
    speakers: List[str] = field(default_factory=list)
    backend_used: str = ""
    error_message: str = ""

    @property
    def full_text(self) -> str:
        return "\n".join(
            f"[{s.speaker}] {s.text}" if s.speaker else s.text for s in self.segments
        )


class STTService:
    """Professional local Speech-to-Text with VAD chunking, boundary overlap, and speaker identification."""

    SUPPORTED_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".mp4", ".mkv", ".mov", ".webm"}

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._model = None
        self._loaded_key: str = ""

    def unload(self) -> None:
        self._model = None
        self._loaded_key = ""
        release_gpu_memory()

    def _resolve_model_source(self, model_size: str) -> str:
        """Prefer locally downloaded Whisper folder in settings.model_dir when available."""
        local_map = {
            "base": Path(self.settings.model_dir) / "whisper_base",
            "large-v3": Path(self.settings.model_dir) / "whisper_large_v3",
        }
        cand = local_map.get(model_size)
        if cand and cand.exists() and any(cand.rglob("*")):
            return str(cand)
        return model_size

    @staticmethod
    def _build_vad_chunks(
        audio: np.ndarray,
        sr: int,
        max_chunk_sec: float = 30.0,
        overlap_sec: float = 1.5,
        use_vad: bool = True,
    ) -> List[Tuple[float, float]]:
        """Build overlapping speech-aware time windows so long recordings never drop dialogue at chunk edges."""
        total_dur = len(audio) / float(sr) if sr > 0 else 0.0
        if total_dur <= max_chunk_sec:
            return [(0.0, total_dur)]

        if not use_vad:
            windows: List[Tuple[float, float]] = []
            cur = 0.0
            step = max(0.5, max_chunk_sec - overlap_sec)
            while cur < total_dur:
                end = min(total_dur, cur + max_chunk_sec)
                windows.append((round(cur, 3), round(end, 3)))
                if end >= total_dur:
                    break
                cur += step
            return windows

        speech = AudioProcessor.detect_speech_segments(audio, sr)
        if not speech:
            return [(0.0, total_dur)]

        windows = []
        win_start = max(0.0, speech[0][0] - 0.25)
        win_end = speech[0][1]
        for s, e in speech[1:]:
            if (e - win_start) <= max_chunk_sec:
                win_end = e
            else:
                windows.append((round(win_start, 3), round(min(total_dur, win_end + 0.25), 3)))
                win_start = max(0.0, s - min(overlap_sec, 0.5))
                win_end = e
        windows.append((round(win_start, 3), round(min(total_dur, win_end + 0.25), 3)))

        # Split any single speech span that still exceeds max_chunk_sec with overlap
        final_windows: List[Tuple[float, float]] = []
        for ws, we in windows:
            if (we - ws) <= max_chunk_sec:
                final_windows.append((ws, we))
            else:
                cur = ws
                step = max(0.5, max_chunk_sec - overlap_sec)
                while cur < we:
                    end = min(we, cur + max_chunk_sec)
                    final_windows.append((round(cur, 3), round(end, 3)))
                    if end >= we:
                        break
                    cur += step
        return final_windows

    @staticmethod
    def _assign_speakers(
        audio: np.ndarray,
        sr: int,
        segments: List[SubtitleSegment],
        max_speakers: int = 4,
    ) -> List[str]:
        """Identify multiple speakers locally via acoustic MFCC embeddings + AgglomerativeClustering."""
        if not segments:
            return []
        if len(segments) == 1:
            segments[0].speaker = "Speaker 1"
            return ["Speaker 1"]

        try:
            import librosa  # type: ignore
            from sklearn.cluster import AgglomerativeClustering  # type: ignore
            from sklearn.preprocessing import StandardScaler  # type: ignore

            feats: List[np.ndarray] = []
            valid_idx: List[int] = []
            for idx, seg in enumerate(segments):
                s_i = max(0, int(seg.start_sec * sr))
                e_i = min(len(audio), int(seg.end_sec * sr))
                clip = audio[s_i:e_i]
                if len(clip) < int(0.15 * sr):
                    continue
                mfcc = librosa.feature.mfcc(y=clip, sr=sr, n_mfcc=20)
                delta = librosa.feature.delta(mfcc) if mfcc.shape[1] >= 9 else np.zeros_like(mfcc)
                vec = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1), delta.mean(axis=1)])
                feats.append(vec)
                valid_idx.append(idx)

            if len(feats) < 2:
                for seg in segments:
                    seg.speaker = "Speaker 1"
                return ["Speaker 1"]

            X = StandardScaler().fit_transform(np.vstack(feats))
            # Estimate speaker count conservatively using distance threshold
            n_cand = min(max_speakers, len(feats))
            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=11.5,
                metric="euclidean",
                linkage="ward",
            )
            labels = clustering.fit_predict(X)
            # Clamp extreme clusters if distance threshold split too finely
            if len(set(labels)) > n_cand:
                labels = AgglomerativeClustering(n_clusters=n_cand).fit_predict(X)

            # Renumber speakers in order of first appearance
            remap: Dict[int, str] = {}
            next_num = 1
            for seg_idx, raw_lbl in zip(valid_idx, labels):
                if int(raw_lbl) not in remap:
                    remap[int(raw_lbl)] = f"Speaker {next_num}"
                    next_num += 1
                segments[seg_idx].speaker = remap[int(raw_lbl)]

            # Fill any ultra-short skipped segments from nearest neighbor
            last_spk = "Speaker 1"
            for seg in segments:
                if seg.speaker:
                    last_spk = seg.speaker
                else:
                    seg.speaker = last_spk

            return sorted(set(s.speaker for s in segments if s.speaker))
        except Exception as exc:
            logger.warning("Acoustic speaker clustering fallback: %s", exc)
            for seg in segments:
                seg.speaker = "Speaker 1"
            return ["Speaker 1"]

    @staticmethod
    def _deduplicate_boundary_segments(segments: List[SubtitleSegment]) -> List[SubtitleSegment]:
        """Remove duplicate segments generated in overlapping chunk margins while preserving order."""
        if not segments:
            return []
        segments.sort(key=lambda s: (s.start_sec, s.end_sec))
        cleaned: List[SubtitleSegment] = []
        for seg in segments:
            if cleaned:
                prev = cleaned[-1]
                # Skip near-identical overlapping text from overlap zone
                if seg.start_sec < prev.end_sec and (
                    seg.text.strip().lower() == prev.text.strip().lower()
                    or (len(seg.text) > 8 and seg.text.strip().lower() in prev.text.strip().lower())
                ):
                    continue
                if seg.start_sec < prev.end_sec:
                    seg.start_sec = round(prev.end_sec, 3)
                    seg.end_sec = round(max(seg.start_sec + 0.1, seg.end_sec), 3)
            cleaned.append(seg)
        for i, s in enumerate(cleaned, start=1):
            s.index = i
        return cleaned

    def transcribe(
        self,
        media_path: str | Path,
        *,
        language: str = "Auto",
        model_size: str = "base",
        use_vad: bool = True,
        preprocess_audio: bool = True,
        diarize_speakers: bool = True,
        word_timestamps: bool = True,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> TranscriptionResult:
        """Transcribe audio or video file locally with VAD chunking, timestamps, and speaker identification."""
        src = Path(media_path)
        if not src.exists():
            return TranscriptionResult(success=False, error_message=f"Input file not found: {src}")

        try:
            if progress_cb:
                progress_cb(5, f"Preparing audio from {src.name}...")

            # Extract or load at 16 kHz mono for Whisper
            with tempfile.TemporaryDirectory(prefix="zack_stt_") as tmp_dir:
                work_wav = Path(tmp_dir) / "input_16k.wav"
                if src.suffix.lower() in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
                    AudioProcessor.extract_audio_from_video(src, work_wav, sample_rate=16000)
                else:
                    y, sr = AudioProcessor.load_audio(src, target_sr=16000)
                    AudioProcessor.save_wav(y, 16000, work_wav)

                if preprocess_audio:
                    if progress_cb:
                        progress_cb(12, "Preprocessing audio (noise gate & peak normalization)...")
                    AudioProcessor.apply_effects(
                        work_wav,
                        work_wav,
                        normalize=True,
                        reduce_noise=True,
                    )

                audio, sr = AudioProcessor.load_audio(work_wav, target_sr=16000)
                total_dur = round(len(audio) / float(sr), 3) if sr > 0 else 0.0
                lang_code = None if (not language or language == "Auto") else LANGUAGE_ISO_CODES.get(language)

                # Try backends in order: 1) faster-whisper, 2) openai-whisper, 3) HF transformers Whisper
                segments, detected_code, backend = self._run_asr_backend(
                    audio=audio,
                    sr=sr,
                    work_wav=work_wav,
                    model_size=model_size,
                    lang_code=lang_code,
                    use_vad=use_vad,
                    word_timestamps=word_timestamps,
                    progress_cb=progress_cb,
                    cancel_check=cancel_check,
                )

                if cancel_check and cancel_check():
                    return TranscriptionResult(success=False, error_message="Transcription cancelled by user.")

                segments = self._deduplicate_boundary_segments(segments)

                speakers: List[str] = []
                if diarize_speakers and segments:
                    if progress_cb:
                        progress_cb(90, "Identifying speakers...")
                    speakers = self._assign_speakers(audio, sr, segments)

                detected_lang = ISO_TO_LANGUAGE.get(detected_code, "English")
                if progress_cb:
                    progress_cb(100, f"Transcription complete ({len(segments)} segments, {detected_lang}).")

                return TranscriptionResult(
                    success=True,
                    detected_language=detected_lang,
                    language_code=detected_code,
                    duration_sec=total_dur,
                    segments=segments,
                    speakers=speakers,
                    backend_used=backend,
                )
        except Exception as exc:
            logger.exception("Transcription failed")
            return TranscriptionResult(success=False, error_message=str(exc))

    def _run_asr_backend(
        self,
        *,
        audio: np.ndarray,
        sr: int,
        work_wav: Path,
        model_size: str,
        lang_code: Optional[str],
        use_vad: bool,
        word_timestamps: bool,
        progress_cb: Optional[Callable[[int, str], None]],
        cancel_check: Optional[Callable[[], bool]],
    ) -> Tuple[List[SubtitleSegment], str, str]:
        device = "cpu"
        try:
            import torch  # type: ignore

            if self.settings.compute_device != "cpu" and torch.cuda.is_available():
                device = "cuda"
        except Exception:
            pass

        model_src = self._resolve_model_source(model_size)
        windows = self._build_vad_chunks(audio, sr, max_chunk_sec=30.0, overlap_sec=1.5, use_vad=use_vad)

        # 1. faster-whisper (primary local ASR engine)
        try:
            from faster_whisper import WhisperModel  # type: ignore

            key = f"fw:{model_src}:{device}"
            if self._loaded_key != key or self._model is None:
                if progress_cb:
                    progress_cb(20, f"Loading faster-whisper ({model_size}) on {device.upper()}...")
                compute_type = "float16" if device == "cuda" else "int8"
                self._model = WhisperModel(model_src, device=device, compute_type=compute_type)
                self._loaded_key = key

            all_segs: List[SubtitleSegment] = []
            detected = lang_code or "en"
            for idx, (ws, we) in enumerate(windows):
                if cancel_check and cancel_check():
                    return [], detected, "faster-whisper"
                chunk_wav = work_wav.with_name(f"chunk_{idx}.wav")
                s_i, e_i = int(ws * sr), int(we * sr)
                AudioProcessor.save_wav(audio[s_i:e_i], sr, chunk_wav)
                raw_segs, info = self._model.transcribe(
                    str(chunk_wav),
                    language=lang_code,
                    vad_filter=use_vad,
                    word_timestamps=word_timestamps,
                )
                if idx == 0 and getattr(info, "language", None):
                    detected = str(info.language)
                for rs in raw_segs:
                    words = [
                        WordTimestamp(
                            word=w.word.strip(),
                            start_sec=round(ws + float(w.start), 3),
                            end_sec=round(ws + float(w.end), 3),
                            confidence=round(float(getattr(w, "probability", 1.0)), 3),
                        )
                        for w in (getattr(rs, "words", None) or [])
                    ]
                    all_segs.append(
                        SubtitleSegment(
                            index=len(all_segs) + 1,
                            start_sec=round(ws + float(rs.start), 3),
                            end_sec=round(ws + float(rs.end), 3),
                            text=rs.text.strip(),
                            confidence=round(float(getattr(rs, "avg_logprob", -0.2)), 3),
                            words=words,
                        )
                    )
                chunk_wav.unlink(missing_ok=True)
                if progress_cb:
                    pct = 25 + int(((idx + 1) / max(1, len(windows))) * 62)
                    progress_cb(pct, f"Transcribed chunk {idx + 1}/{len(windows)}...")
            return all_segs, detected, "faster-whisper"
        except ImportError:
            pass

        # 2. openai-whisper fallback
        try:
            import whisper  # type: ignore

            key = f"oai:{model_size}:{device}"
            if self._loaded_key != key or self._model is None:
                if progress_cb:
                    progress_cb(20, f"Loading OpenAI Whisper ({model_size}) on {device.upper()}...")
                self._model = whisper.load_model(model_size, device=device)
                self._loaded_key = key

            all_segs = []
            detected = lang_code or "en"
            for idx, (ws, we) in enumerate(windows):
                if cancel_check and cancel_check():
                    return [], detected, "openai-whisper"
                chunk_wav = work_wav.with_name(f"chunk_{idx}.wav")
                AudioProcessor.save_wav(audio[int(ws * sr) : int(we * sr)], sr, chunk_wav)
                res = self._model.transcribe(str(chunk_wav), language=lang_code, word_timestamps=word_timestamps)
                if idx == 0 and res.get("language"):
                    detected = str(res["language"])
                for rs in res.get("segments", []):
                    words = [
                        WordTimestamp(
                            word=str(w.get("word", "")).strip(),
                            start_sec=round(ws + float(w.get("start", 0.0)), 3),
                            end_sec=round(ws + float(w.get("end", 0.0)), 3),
                        )
                        for w in rs.get("words", [])
                    ]
                    all_segs.append(
                        SubtitleSegment(
                            index=len(all_segs) + 1,
                            start_sec=round(ws + float(rs["start"]), 3),
                            end_sec=round(ws + float(rs["end"]), 3),
                            text=str(rs["text"]).strip(),
                            words=words,
                        )
                    )
                chunk_wav.unlink(missing_ok=True)
                if progress_cb:
                    pct = 25 + int(((idx + 1) / max(1, len(windows))) * 62)
                    progress_cb(pct, f"Transcribed chunk {idx + 1}/{len(windows)}...")
            return all_segs, detected, "openai-whisper"
        except ImportError:
            pass

        # 3. HuggingFace Transformers Whisper pipeline (transformers IS already installed in .venv!)
        try:
            import torch  # type: ignore
            from transformers import pipeline  # type: ignore

            hf_id = (
                model_src
                if Path(model_src).exists() and (Path(model_src) / "config.json").exists()
                else f"openai/whisper-{model_size}"
            )
            key = f"hf:{hf_id}:{device}"
            if self._loaded_key != key or self._model is None:
                if progress_cb:
                    progress_cb(20, f"Loading Transformers Whisper ({hf_id}) on {device.upper()}...")
                self._model = pipeline(
                    "automatic-speech-recognition",
                    model=hf_id,
                    device=0 if device == "cuda" else -1,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                )
                self._loaded_key = key

            all_segs = []
            detected = lang_code or "en"
            for idx, (ws, we) in enumerate(windows):
                if cancel_check and cancel_check():
                    return [], detected, "transformers-whisper"
                clip = audio[int(ws * sr) : int(we * sr)]
                gen_kw = {"language": lang_code} if lang_code else {}
                out = self._model(
                    {"array": clip, "sampling_rate": sr},
                    return_timestamps=True,
                    generate_kwargs=gen_kw,
                )
                chunks = out.get("chunks") or []
                if chunks:
                    for ch in chunks:
                        ts = ch.get("timestamp") or (0.0, len(clip) / float(sr))
                        s_t = float(ts[0] or 0.0)
                        e_t = float(ts[1] if ts[1] is not None else len(clip) / float(sr))
                        txt = str(ch.get("text", "")).strip()
                        if txt:
                            all_segs.append(
                                SubtitleSegment(
                                    index=len(all_segs) + 1,
                                    start_sec=round(ws + s_t, 3),
                                    end_sec=round(ws + e_t, 3),
                                    text=txt,
                                )
                            )
                elif out.get("text"):
                    all_segs.append(
                        SubtitleSegment(
                            index=len(all_segs) + 1,
                            start_sec=round(ws, 3),
                            end_sec=round(we, 3),
                            text=str(out["text"]).strip(),
                        )
                    )
                if progress_cb:
                    pct = 25 + int(((idx + 1) / max(1, len(windows))) * 62)
                    progress_cb(pct, f"Transcribed chunk {idx + 1}/{len(windows)}...")
            return all_segs, detected, "transformers-whisper"
        except Exception as exc:
            raise RuntimeError(
                f"Speech-to-Text requires 'faster-whisper' (recommended) or a downloaded Whisper model.\n"
                f"Install faster-whisper via: .venv\\Scripts\\pip.exe install faster-whisper\n"
                f"Or download Whisper from AI Models Manager. Details: {exc}"
            ) from exc

    @staticmethod
    def export_transcript(
        segments: List[SubtitleSegment],
        output_path: str | Path,
        fmt: str = "txt",
        include_speakers: bool = True,
    ) -> str:
        """Export transcription to TXT, SRT, VTT, DOCX, or JSON."""
        f = fmt.lower().lstrip(".")
        if f in ("srt", "vtt", "json", "ass"):
            return SubtitleService.export_subtitles(segments, output_path, fmt=f)

        lines = []
        for s in segments:
            prefix = f"[{s.start_sec:.2f}s - {s.end_sec:.2f}s] "
            spk = f"{s.speaker}: " if (include_speakers and s.speaker) else ""
            lines.append(f"{prefix}{spk}{s.text}")
        body = "\n".join(lines)
        return TextProcessor.export_text(body, output_path, fmt=f, title="Speech-to-Text Transcript")
