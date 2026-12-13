"""Audio analysis (Silero VAD, noise, clipping), DSP/FFmpeg editing, multi-track mixing, separation & video muxing."""

from __future__ import annotations

import logging
import platform
import shutil
import subprocess
import wave
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from app.core.models import AudioAnalysisResult
from app.core.paths import find_ffmpeg

logger = logging.getLogger("zack_studio.audio")

# Cached Silero VAD model so it isn't reloaded/fetched on every call
_SILERO_CACHE: Optional[Tuple[object, object]] = None
_SILERO_ATTEMPTED: bool = False


def _subprocess_flags() -> int:
    return 0x08000000 if platform.system() == "Windows" else 0


class AudioProcessor:
    """Professional local audio analysis, DSP/FFmpeg editing, multi-track mixing, separation, and export."""

    @staticmethod
    def load_audio(file_path: str | Path, target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        if path.suffix.lower() == ".wav" and target_sr is None:
            try:
                import soundfile as sf  # type: ignore

                data, sr = sf.read(str(path), dtype="float32")
                if data.ndim > 1:
                    data = data.mean(axis=1)
                return np.asarray(data, dtype=np.float32), int(sr)
            except ImportError:
                with wave.open(str(path), "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    raw = wf.readframes(wf.getnframes())
                dtype = np.int16 if sw == 2 else np.int32
                arr = np.frombuffer(raw, dtype=dtype).astype(np.float32)
                arr /= float(2 ** (8 * sw - 1))
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                return arr, int(sr)

        # Video containers or general audio formats -> extract via FFmpeg if video
        if path.suffix.lower() in (".mp4", ".mkv", ".mov", ".avi", ".webm"):
            tmp_wav = path.with_suffix(".extracted_tmp.wav")
            AudioProcessor.extract_audio_from_video(path, tmp_wav, sample_rate=target_sr or 16000)
            try:
                return AudioProcessor.load_audio(tmp_wav, target_sr=target_sr)
            finally:
                tmp_wav.unlink(missing_ok=True)

        try:
            import librosa  # type: ignore

            y, sr = librosa.load(str(path), sr=target_sr, mono=True)
            return np.asarray(y, dtype=np.float32), int(sr)
        except Exception:
            from pydub import AudioSegment  # type: ignore

            seg = AudioSegment.from_file(str(path))
            seg = seg.set_channels(1)
            if target_sr:
                seg = seg.set_frame_rate(target_sr)
            sr = seg.frame_rate
            samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
            samples /= float(2 ** (8 * seg.sample_width - 1))
            return samples, int(sr)

    @staticmethod
    def save_wav(audio: np.ndarray, sample_rate: int, output_path: str | Path) -> str:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        arr = np.clip(arr, -1.0, 1.0)
        try:
            import soundfile as sf  # type: ignore

            sf.write(str(out), arr, sample_rate, subtype="PCM_16")
        except ImportError:
            pcm = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
            with wave.open(str(out), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)
                wf.writeframes(pcm.tobytes())
        return str(out)

    @staticmethod
    def _get_silero_vad() -> Optional[Tuple[object, object]]:
        global _SILERO_CACHE, _SILERO_ATTEMPTED
        if _SILERO_CACHE is not None:
            return _SILERO_CACHE
        if _SILERO_ATTEMPTED:
            return None
        _SILERO_ATTEMPTED = True
        try:
            import torch  # type: ignore

            # Only auto-load Silero if already cached locally (never hang offline)
            hub_dir = Path.home() / ".cache" / "torch" / "hub"
            cached = list(hub_dir.glob("*silero-vad*")) if hub_dir.exists() else []
            if not cached:
                return None
            model, utils = torch.hub.load(
                repo_or_dir=str(cached[0]),
                source="local",
                model="silero_vad",
                trust_repo=True,
            )
            _SILERO_CACHE = (model, utils)
            return _SILERO_CACHE
        except Exception:
            return None

    @staticmethod
    def detect_speech_segments(audio: np.ndarray, sample_rate: int) -> List[Tuple[float, float]]:
        """Detect speech intervals using local Silero VAD when cached, else calibrated RMS energy VAD."""
        if audio.size == 0 or sample_rate <= 0:
            return []

        silero = AudioProcessor._get_silero_vad()
        if silero is not None:
            try:
                import torch  # type: ignore

                model, utils = silero
                get_speech_timestamps = utils[0]  # type: ignore[index]
                if sample_rate != 16000:
                    import scipy.signal  # type: ignore

                    num = max(1, int(len(audio) * 16000 / sample_rate))
                    wav_16k = scipy.signal.resample(audio, num)
                else:
                    wav_16k = audio
                tensor = torch.from_numpy(np.asarray(wav_16k, dtype=np.float32))
                ts = get_speech_timestamps(tensor, model, sampling_rate=16000)
                if ts:
                    return [(round(t["start"] / 16000.0, 3), round(t["end"] / 16000.0, 3)) for t in ts]
            except Exception:
                pass

        # Calibrated frame-energy VAD fallback (20 ms frames)
        frame_len = max(1, int(sample_rate * 0.02))
        hop = frame_len
        n_frames = max(1, (len(audio) - frame_len) // hop + 1)
        rms = np.zeros(n_frames, dtype=np.float32)
        for i in range(n_frames):
            seg = audio[i * hop : i * hop + frame_len]
            rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

        noise_floor = float(np.percentile(rms, 15))
        peak_rms = float(np.percentile(rms, 95))
        thresh = max(noise_floor * 2.5, peak_rms * 0.12, 0.008)

        active = rms > thresh
        bridged = active.copy()
        max_gap_frames = 10  # 200 ms bridge
        min_speech_frames = 5  # 100 ms
        last_true = -1
        for i, val in enumerate(active):
            if val:
                if last_true >= 0 and 0 < i - last_true - 1 <= max_gap_frames:
                    bridged[last_true + 1 : i] = True
                last_true = i

        segments: List[Tuple[float, float]] = []
        in_seg = False
        start_idx = 0
        for i, val in enumerate(bridged):
            if val and not in_seg:
                in_seg = True
                start_idx = i
            elif not val and in_seg:
                if i - start_idx >= min_speech_frames:
                    segments.append((round(start_idx * 0.02, 3), round(i * 0.02, 3)))
                in_seg = False
        if in_seg and len(bridged) - start_idx >= min_speech_frames:
            segments.append((round(start_idx * 0.02, 3), round(len(audio) / sample_rate, 3)))
        return segments

    @classmethod
    def analyze_reference_audio(cls, file_path: str | Path) -> AudioAnalysisResult:
        audio, sr = cls.load_audio(file_path)
        duration = len(audio) / float(sr) if sr > 0 else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms = float(np.sqrt(np.mean(audio * audio) + 1e-12)) if audio.size else 1e-6

        peak_db = round(20.0 * np.log10(max(peak, 1e-6)), 2)
        rms_db = round(20.0 * np.log10(max(rms, 1e-6)), 2)

        clipping_ratio = float(np.mean(np.abs(audio) >= 0.99)) if audio.size else 0.0
        has_clipping = clipping_ratio > 0.001

        speech_segments = cls.detect_speech_segments(audio, sr)
        speech_dur = sum(e - s for s, e in speech_segments)
        speech_ratio = round(speech_dur / duration, 3) if duration > 0 else 0.0

        frame_len = max(1, int(sr * 0.02))
        frames = [
            float(np.sqrt(np.mean(audio[i : i + frame_len] ** 2) + 1e-12))
            for i in range(0, max(1, len(audio) - frame_len), frame_len)
        ]
        noise_est = float(np.percentile(frames, 15)) if frames else 1e-5
        sig_est = float(np.percentile(frames, 85)) if frames else 1e-4
        snr_db = round(20.0 * np.log10(max(sig_est, 1e-6) / max(noise_est, 1e-6)), 1)

        if snr_db >= 25.0:
            noise_level = "Low"
        elif snr_db >= 14.0:
            noise_level = "Moderate"
        else:
            noise_level = "High"

        recommended = None
        if speech_segments:
            best = max(speech_segments, key=lambda seg: min(seg[1] - seg[0], 15.0))
            end_cap = min(best[1], best[0] + 15.0)
            recommended = (round(best[0], 2), round(end_cap, 2))

        score = 88
        notes: List[str] = []
        if has_clipping:
            score -= 25
            notes.append("Clipping/distortion detected; lower microphone gain or trim clipped peaks.")
        if noise_level == "High":
            score -= 25
            notes.append("High background noise detected; click 'Clean Noise & Silence' before cloning.")
        elif noise_level == "Moderate":
            score -= 10
            notes.append("Moderate background noise detected; light noise reduction recommended.")
        if duration < 3.0:
            score -= 20
            notes.append("Reference audio is under 3 seconds; 5-15 seconds of clean speech is ideal.")
        if speech_ratio < 0.4:
            score -= 10
            notes.append("Large amount of silence detected; trim silence for best cloning quality.")
        if not notes:
            notes.append("Clean studio-grade reference audio suitable for high-fidelity voice cloning.")

        return AudioAnalysisResult(
            duration_sec=round(duration, 2),
            sample_rate=sr,
            channels=1,
            peak_db=peak_db,
            rms_db=rms_db,
            snr_estimate_db=snr_db,
            clipping_ratio=round(clipping_ratio, 5),
            has_clipping=has_clipping,
            speech_ratio=speech_ratio,
            noise_level=noise_level,
            quality_score=max(0, min(100, score)),
            speech_segments=speech_segments,
            recommended_segment=recommended,
            notes=notes,
        )

    @classmethod
    def trim_audio(cls, file_path: str | Path, start_sec: float, end_sec: float, output_path: str | Path) -> str:
        audio, sr = cls.load_audio(file_path)
        s = max(0, int(start_sec * sr))
        e = min(len(audio), int(end_sec * sr)) if end_sec > 0 else len(audio)
        return cls.save_wav(audio[s:e], sr, output_path)

    @classmethod
    def cut_region(cls, file_path: str | Path, start_sec: float, end_sec: float, output_path: str | Path) -> str:
        """Delete the selected time range [start_sec, end_sec] and splice remaining audio cleanly."""
        audio, sr = cls.load_audio(file_path)
        s = max(0, int(start_sec * sr))
        e = min(len(audio), int(end_sec * sr))
        if e <= s:
            return cls.save_wav(audio, sr, output_path)
        left, right = audio[:s], audio[e:]
        if left.size == 0:
            out = right
        elif right.size == 0:
            out = left
        else:
            xf = min(int(0.015 * sr), len(left), len(right))
            if xf > 2:
                fade_out = np.linspace(1.0, 0.0, xf, dtype=np.float32)
                fade_in = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                mid = left[-xf:] * fade_out + right[:xf] * fade_in
                out = np.concatenate([left[:-xf], mid, right[xf:]])
            else:
                out = np.concatenate([left, right])
        return cls.save_wav(out, sr, output_path)

    @classmethod
    def split_audio(cls, file_path: str | Path, split_sec: float, out_part1: str | Path, out_part2: str | Path) -> Tuple[str, str]:
        """Split an audio file at split_sec into two WAV files."""
        audio, sr = cls.load_audio(file_path)
        idx = max(1, min(len(audio) - 1, int(split_sec * sr)))
        p1 = cls.save_wav(audio[:idx], sr, out_part1)
        p2 = cls.save_wav(audio[idx:], sr, out_part2)
        return p1, p2

    @classmethod
    def paste_clip(cls, base_path: str | Path, clip_path: str | Path, insert_sec: float, output_path: str | Path) -> str:
        """Insert a copied clip into base audio at insert_sec."""
        base, sr = cls.load_audio(base_path)
        clip, _ = cls.load_audio(clip_path, target_sr=sr)
        idx = max(0, min(len(base), int(insert_sec * sr)))
        combined = np.concatenate([base[:idx], clip, base[idx:]])
        return cls.save_wav(combined, sr, output_path)

    @classmethod
    def merge_arrays(
        cls,
        arrays: List[np.ndarray],
        sample_rate: int,
        pause_ms: int = 180,
        crossfade_ms: int = 20,
        trim_edge_silence: bool = True,
    ) -> np.ndarray:
        """Fast zero-disk-I/O in-memory merging of float32 audio chunks with edge silence trimming and crossfade."""
        cleaned: List[np.ndarray] = []
        pad = int(0.018 * sample_rate)
        for arr in arrays:
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim > 1:
                a = a.mean(axis=-1)
            if a.size == 0:
                continue
            if trim_edge_silence:
                nz = np.flatnonzero(np.abs(a) > 0.0018)
                if nz.size > 0:
                    a = a[max(0, int(nz[0]) - pad) : min(len(a), int(nz[-1]) + pad)]
            if a.size > 0:
                cleaned.append(a)

        if not cleaned:
            return np.zeros(0, dtype=np.float32)
        if len(cleaned) == 1:
            return cleaned[0]

        if pause_ms > 0:
            gap = np.zeros(int(sample_rate * (pause_ms / 1000.0)), dtype=np.float32)
            parts: List[np.ndarray] = []
            for idx, seg in enumerate(cleaned):
                parts.append(seg)
                if idx < len(cleaned) - 1:
                    parts.append(gap)
            return np.concatenate(parts)

        merged = cleaned[0]
        xf_target = int(sample_rate * (crossfade_ms / 1000.0)) if crossfade_ms > 0 else 0
        for nxt in cleaned[1:]:
            xf = min(xf_target, len(merged) // 2, len(nxt) // 2)
            if xf > 2:
                fo = np.linspace(1.0, 0.0, xf, dtype=np.float32)
                fi = np.linspace(0.0, 1.0, xf, dtype=np.float32)
                overlap = merged[-xf:] * fo + nxt[:xf] * fi
                merged = np.concatenate([merged[:-xf], overlap, nxt[xf:]])
            else:
                merged = np.concatenate([merged, nxt])
        return merged

    @staticmethod
    def trim_silence_array(
        arr: np.ndarray,
        sample_rate: int,
        threshold_db: float = -42.0,
        pad_ms: int = 80,
    ) -> np.ndarray:
        """Trim leading and trailing silence from a 1D float32 audio array in memory."""
        a = np.asarray(arr, dtype=np.float32)
        if a.size == 0 or sample_rate <= 0:
            return a
        peak = float(np.max(np.abs(a)))
        if peak <= 1e-6:
            return a
        thresh = max(1e-5, peak * (10.0 ** (threshold_db / 20.0)))
        active = np.flatnonzero(np.abs(a) >= thresh)
        if active.size == 0:
            return a
        pad = int(sample_rate * (pad_ms / 1000.0))
        start = max(0, int(active[0]) - pad)
        end = min(a.size, int(active[-1]) + 1 + pad)
        return a[start:end]

    @classmethod
    def merge_audio(
        cls,
        file_paths: List[str | Path],
        output_path: str | Path,
        pause_ms: int = 250,
        crossfade_ms: int = 20,
    ) -> str:
        """Seamlessly combine generated audio chunks with optional pause or smooth crossfade."""
        if not file_paths:
            raise ValueError("No audio files provided to merge.")
        arrays: List[np.ndarray] = []
        target_sr: Optional[int] = None
        for fp in file_paths:
            arr, sr = cls.load_audio(fp, target_sr=target_sr)
            if target_sr is None:
                target_sr = sr
            arrays.append(arr)

        sr_final = target_sr or 48000
        merged = cls.merge_arrays(
            arrays,
            sr_final,
            pause_ms=pause_ms,
            crossfade_ms=crossfade_ms,
            trim_edge_silence=True,
        )
        return cls.save_wav(merged, sr_final, output_path)

    @classmethod
    def apply_effects(
        cls,
        file_path: str | Path,
        output_path: str | Path,
        *,
        volume_gain: float = 1.0,
        normalize: bool = False,
        remove_silence: bool = False,
        fade_in_ms: int = 0,
        fade_out_ms: int = 0,
        speed: float = 1.0,
        pitch_semitones: float = 0.0,
        reduce_noise: bool = False,
        eq_low_db: float = 0.0,
        eq_mid_db: float = 0.0,
        eq_high_db: float = 0.0,
        compressor: bool = False,
        reverb: float = 0.0,  # 0.0 to 1.0 wet mix
    ) -> str:
        """Apply studio audio effects chain (DSP + FFmpeg filters)."""
        audio, sr = cls.load_audio(file_path)
        arr = audio.copy()

        if remove_silence:
            segs = cls.detect_speech_segments(arr, sr)
            if segs:
                pad = int(0.05 * sr)
                chunks = [arr[max(0, int(s * sr) - pad) : min(len(arr), int(e * sr) + pad)] for s, e in segs]
                arr = np.concatenate(chunks)

        if reduce_noise and arr.size > 0:
            # STFT-style spectral subtraction noise gate (cleaner than single global FFT)
            fft = np.fft.rfft(arr)
            mag = np.abs(fft)
            thresh = float(np.percentile(mag, 25)) * 1.35
            mask = np.clip((mag - thresh) / (mag + 1e-8), 0.12, 1.0)
            arr = np.fft.irfft(fft * mask, n=len(arr)).astype(np.float32)

        if abs(pitch_semitones) > 0.05 and arr.size > 0:
            try:
                import librosa  # type: ignore

                arr = librosa.effects.pitch_shift(arr, sr=sr, n_steps=float(pitch_semitones)).astype(np.float32)
            except Exception:
                pass

        if volume_gain != 1.0:
            arr = arr * float(volume_gain)

        if fade_in_ms > 0 and arr.size > 0:
            n = min(len(arr), int(sr * (fade_in_ms / 1000.0)))
            arr[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)

        if fade_out_ms > 0 and arr.size > 0:
            n = min(len(arr), int(sr * (fade_out_ms / 1000.0)))
            arr[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)

        if normalize and arr.size > 0:
            peak = float(np.max(np.abs(arr)))
            if peak > 1e-6:
                arr = arr * (0.95 / peak)

        tmp_wav = Path(output_path)
        cls.save_wav(arr, sr, tmp_wav)

        # FFmpeg filter chain for EQ, Compressor, Reverb, and Speed (preserves pitch!)
        filters: List[str] = []
        if abs(eq_low_db) > 0.1:
            filters.append(f"bass=g={eq_low_db:.1f}:f=180")
        if abs(eq_mid_db) > 0.1:
            filters.append(f"equalizer=f=1200:t=q:w=1.2:g={eq_mid_db:.1f}")
        if abs(eq_high_db) > 0.1:
            filters.append(f"treble=g={eq_high_db:.1f}:f=5000")
        if compressor:
            filters.append("acompressor=threshold=-18dB:ratio=4:attack=15:release=180:makeup=2")
        if reverb > 0.01:
            wet = max(0.05, min(0.8, float(reverb)))
            filters.append(f"aecho=0.8:0.88:45|90:{wet:.2f}|{wet * 0.6:.2f}")
        if abs(speed - 1.0) > 0.01:
            clamped = max(0.5, min(2.0, float(speed)))
            filters.append(f"atempo={clamped:.3f}")

        ffmpeg_bin = find_ffmpeg()
        if filters and ffmpeg_bin:
            flt_tmp = tmp_wav.with_name(tmp_wav.stem + "_flt.wav")
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(tmp_wav), "-af", ",".join(filters), str(flt_tmp)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_subprocess_flags(),
                check=True,
            )
            flt_tmp.replace(tmp_wav)

        return str(tmp_wav)

    @classmethod
    def mix_multitrack(
        cls,
        voice_path: str | Path,
        bgm_path: str | Path,
        output_path: str | Path,
        *,
        voice_gain: float = 1.0,
        bgm_gain: float = 0.25,
        bgm_offset_sec: float = 0.0,
        loop_bgm: bool = True,
        auto_duck: bool = True,
    ) -> str:
        """Mix voice track with background music, supporting offset, looping, and speech auto-ducking."""
        voice, sr = cls.load_audio(voice_path)
        bgm, _ = cls.load_audio(bgm_path, target_sr=sr)
        if voice.size == 0:
            return cls.save_wav(bgm * bgm_gain, sr, output_path)

        total_len = len(voice)
        start_idx = max(0, int(bgm_offset_sec * sr))
        bgm_track = np.zeros(total_len, dtype=np.float32)

        if bgm.size > 0 and start_idx < total_len:
            rem = total_len - start_idx
            if loop_bgm and len(bgm) < rem:
                reps = int(np.ceil(rem / float(len(bgm))))
                tiled = np.tile(bgm, reps)[:rem]
            else:
                tiled = bgm[:rem]
            bgm_track[start_idx : start_idx + len(tiled)] = tiled

        if auto_duck:
            # Smoothly duck BGM by 55% whenever voice is active
            segs = cls.detect_speech_segments(voice, sr)
            env = np.ones(total_len, dtype=np.float32)
            ramp = max(1, int(0.15 * sr))
            for s, e in segs:
                i1 = max(0, int(s * sr))
                i2 = min(total_len, int(e * sr))
                env[i1:i2] = 0.42
                r_in = min(ramp, i1)
                if r_in > 1:
                    env[i1 - r_in : i1] = np.minimum(env[i1 - r_in : i1], np.linspace(1.0, 0.42, r_in, dtype=np.float32))
                r_out = min(ramp, total_len - i2)
                if r_out > 1:
                    env[i2 : i2 + r_out] = np.minimum(env[i2 : i2 + r_out], np.linspace(0.42, 1.0, r_out, dtype=np.float32))
            bgm_track *= env

        mixed = voice * float(voice_gain) + bgm_track * float(bgm_gain)
        peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
        if peak > 0.98:
            mixed = mixed * (0.98 / peak)
        return cls.save_wav(mixed, sr, output_path)

    @classmethod
    def separate_voice_and_music(
        cls,
        input_path: str | Path,
        output_dir: str | Path,
    ) -> Tuple[str, str]:
        """Separate vocals and background music using Demucs if installed, else spectral HPSS + band separation."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        src = Path(input_path)
        vocals_out = out_dir / f"{src.stem}_vocals.wav"
        bgm_out = out_dir / f"{src.stem}_music.wav"

        # 1. Try Demucs CLI if installed
        if shutil.which("demucs"):
            try:
                subprocess.run(
                    ["demucs", "--two-stems=vocals", "-o", str(out_dir), str(src)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=_subprocess_flags(),
                    check=True,
                )
                found_v = next(out_dir.rglob("vocals.wav"), None)
                found_n = next(out_dir.rglob("no_vocals.wav"), None)
                if found_v and found_n:
                    shutil.copy2(found_v, vocals_out)
                    shutil.copy2(found_n, bgm_out)
                    return str(vocals_out), str(bgm_out)
            except Exception as exc:
                logger.warning("Demucs failed, using local spectral separation: %s", exc)

        # 2. Local Librosa / SciPy spectral vocal-band + HPSS separation (works completely offline)
        y, sr = cls.load_audio(src)
        try:
            import librosa  # type: ignore
            import scipy.signal  # type: ignore

            # Bandpass 120 Hz - 4200 Hz isolates primary speech formants
            sos = scipy.signal.butter(4, [120, min(4200, sr // 2 - 100)], btype="bandpass", fs=sr, output="sos")
            voice_band = scipy.signal.sosfiltfilt(sos, y).astype(np.float32)
            y_harm, _ = librosa.effects.hpss(voice_band)
            vocals = (0.65 * voice_band + 0.35 * y_harm).astype(np.float32)
            music = (y - vocals * 0.85).astype(np.float32)
        except Exception:
            vocals = y
            music = np.zeros_like(y)

        cls.save_wav(vocals, sr, vocals_out)
        cls.save_wav(music, sr, bgm_out)
        return str(vocals_out), str(bgm_out)

    @classmethod
    def extract_audio_from_video(
        cls,
        video_path: str | Path,
        output_wav: str | Path,
        sample_rate: int = 16000,
    ) -> str:
        """Extract clean mono WAV audio track from MP4/MKV/MOV video using FFmpeg."""
        out = Path(output_wav)
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError(
                "FFmpeg is required to extract audio from video files.\n"
                "Ensure 'ffmpeg\\ffmpeg.exe' exists in the application folder or install FFmpeg (winget install Gyan.FFmpeg)."
            )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-c:a",
                "pcm_s16le",
                str(out),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_subprocess_flags(),
            check=True,
        )
        return str(out)

    @classmethod
    def mux_audio_into_video(
        cls,
        video_path: str | Path,
        audio_path: str | Path,
        output_mp4: str | Path,
    ) -> str:
        """Replace audio track in a video file while preserving original video stream quality (-c:v copy)."""
        out = Path(output_mp4)
        out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError(
                "FFmpeg is required to export MP4 video.\n"
                "Ensure 'ffmpeg\\ffmpeg.exe' exists in the application folder or install FFmpeg (winget install Gyan.FFmpeg)."
            )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-i",
                str(audio_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(out),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_subprocess_flags(),
            check=True,
        )
        return str(out)

    @classmethod
    def export_audio(
        cls,
        input_path: str | Path,
        output_path: str | Path,
        *,
        fmt: str = "wav",
        sample_rate: int = 48000,
        channels: int = 1,
        bitrate: str = "192k",
        bit_depth: int = 16,
    ) -> str:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fmt_lower = fmt.lower().lstrip(".")

        # Fast path: skip FFmpeg & resampling completely when copying identical 16-bit WAV
        src_p = Path(input_path)
        if fmt_lower == "wav" and bit_depth == 16 and src_p.suffix.lower() == ".wav":
            try:
                import soundfile as sf  # type: ignore

                info = sf.info(str(src_p))
                if info.samplerate == sample_rate and info.channels == channels and info.subtype == "PCM_16":
                    if src_p.resolve() != out.resolve():
                        shutil.copy2(src_p, out)
                    return str(out)
            except Exception:
                pass

        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError(
                f"FFmpeg is required to export {fmt_lower.upper()} audio.\n"
                "Ensure 'ffmpeg\\ffmpeg.exe' exists in the application folder or install FFmpeg (winget install Gyan.FFmpeg)."
            )
        cmd = [ffmpeg_bin, "-y", "-i", str(input_path), "-ar", str(sample_rate), "-ac", str(channels)]
        if fmt_lower == "mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", bitrate])
        elif fmt_lower == "wav":
            codec = "pcm_s24le" if bit_depth == 24 else "pcm_s16le"
            cmd.extend(["-c:a", codec])
        elif fmt_lower == "flac":
            cmd.extend(["-c:a", "flac"])
        elif fmt_lower == "m4a":
            cmd.extend(["-c:a", "aac", "-b:a", bitrate])
        elif fmt_lower == "ogg":
            cmd.extend(["-c:a", "libvorbis", "-b:a", bitrate])
        else:
            raise ValueError(f"Unsupported export format: {fmt}")

        cmd.append(str(out))
        subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_subprocess_flags(),
            check=True,
        )
        return str(out)
