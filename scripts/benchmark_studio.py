"""Reproducible BEFORE/AFTER performance benchmark for ZACK AI VOICE STUDIO (VoxCPM2 + Audio Pipeline)."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import AppSettings
from app.core.models import GenerationRequest, VoiceProfile, VoiceSettings
from app.engines.voxcpm2_engine import VoxCPM2Engine
from app.services.audio_processor import AudioProcessor
from app.services.text_processor import TextProcessor


BASE_PARAGRAPH = (
    "Welcome to Zack AI Voice Studio, a professional local-first audio production suite built for natural speech. "
    "Modern neural speech synthesis transforms written stories, documentaries, and educational scripts into expressive studio narration. "
    "With GPU acceleration, intelligent text segmentation, and efficient memory management, creators can produce clear voiceovers rapidly without cloud latency. "
)


def make_text(target_chars: int) -> str:
    rep = (target_chars // len(BASE_PARAGRAPH)) + 2
    raw = (BASE_PARAGRAPH * rep)[:target_chars]
    # End cleanly on a word boundary with punctuation
    if not raw.endswith("."):
        raw = raw.rsplit(" ", 1)[0] + "."
    return raw


def audio_quality_stats(wav_path: Path) -> dict:
    y, sr = AudioProcessor.load_audio(wav_path)
    if y.size == 0:
        return {"sample_rate": sr, "rms_dbfs": -99.0, "peak_dbfs": -99.0, "clipped_pct": 0.0, "valid": False}
    rms = float(np.sqrt(np.mean(np.square(y))))
    peak = float(np.max(np.abs(y)))
    rms_db = round(20.0 * np.log10(max(rms, 1e-7)), 2)
    peak_db = round(20.0 * np.log10(max(peak, 1e-7)), 2)
    clipped_pct = round(float(np.mean(np.abs(y) >= 0.999) * 100.0), 4)
    return {
        "sample_rate": int(sr),
        "rms_dbfs": rms_db,
        "peak_dbfs": peak_db,
        "clipped_pct": clipped_pct,
        "valid": bool(rms_db > -45.0 and clipped_pct < 1.0),
    }


def peak_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024**3), 3)
    except Exception:
        pass
    return 0.0


def reserved_vram_gb() -> float:
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_reserved(0) / (1024**3), 3)
    except Exception:
        pass
    return 0.0


def current_ram_gb() -> float:
    return round(psutil.Process().memory_info().rss / (1024**3), 3)


def run_benchmark(label: str, mode: str, lengths: list[int], out_json: Path | None) -> dict:
    settings = AppSettings.load(ROOT)
    eng = VoxCPM2Engine(Path(settings.model_dir))
    if not eng.is_installed() or not eng.runtime_package_available():
        raise RuntimeError("VoxCPM2 weights and voxcpm package are required to run live benchmark.")

    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.reset_peak_memory_stats(0)

    t0 = time.perf_counter()
    eng.load("auto")
    init_sec = round(time.perf_counter() - t0, 3)
    print(f"[{label}] Model load time: {init_sec:.2f}s | Device: {eng.device} | Peak VRAM: {peak_vram_gb():.2f} GB | RAM: {current_ram_gb():.2f} GB", flush=True)

    results = {
        "label": label,
        "mode": mode,
        "device": eng.device,
        "init_sec": init_sec,
        "cases": [],
    }

    with tempfile.TemporaryDirectory(prefix="zack_bench_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Text length benchmarks
        for n_chars in lengths:
            text = make_text(n_chars)
            chunks = TextProcessor.chunk_text(text, max_chars=450) if mode == "baseline" else (
                TextProcessor.chunk_text(text, max_chars=520 if mode == "fast" else (420 if mode == "balanced" else 340))
            )
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)

            t_start = time.perf_counter()
            if hasattr(eng, "synthesize_chunks") and mode != "baseline":
                vs = VoiceSettings()
                if hasattr(vs, "render_mode"):
                    vs.render_mode = mode
                req = GenerationRequest(
                    text=text,
                    engine_id="voxcpm2",
                    language="English",
                    voice_id="voxcpm2_narrator_f",
                    settings=vs,
                    output_path=str(tmp_dir / f"out_{n_chars}.wav"),
                )
                res = eng.synthesize_chunks(chunks, req)
                if not res.success:
                    raise RuntimeError(res.error_message)
                audio_dur = res.duration_sec
            else:
                chunk_files = []
                for idx, ch in enumerate(chunks):
                    req = GenerationRequest(
                        text=ch,
                        engine_id="voxcpm2",
                        language="English",
                        voice_id="voxcpm2_narrator_f",
                        settings=VoiceSettings(),
                        output_path=str(tmp_dir / f"c_{n_chars}_{idx}.wav"),
                    )
                    res = eng.synthesize(req)
                    if not res.success:
                        raise RuntimeError(res.error_message)
                    chunk_files.append(res.audio_path)
                final_wav = tmp_dir / f"final_{n_chars}.wav"
                if len(chunk_files) == 1:
                    Path(chunk_files[0]).replace(final_wav)
                else:
                    AudioProcessor.merge_audio(chunk_files, final_wav, pause_ms=180)
                y, sr = AudioProcessor.load_audio(final_wav)
                audio_dur = len(y) / float(sr)

            elapsed = time.perf_counter() - t_start
            out_wav = Path(res.audio_path) if (hasattr(eng, "synthesize_chunks") and mode != "baseline") else final_wav
            infer_sec = float(res.metadata.get("inference_sec", elapsed)) if (hasattr(eng, "synthesize_chunks") and mode != "baseline") else elapsed
            qstats = audio_quality_stats(out_wav)
            rtf = round(elapsed / audio_dur, 3) if audio_dur > 0 else 999.0
            entry = {
                "case": f"tts_{n_chars}_chars",
                "chars": len(text),
                "chunks": len(chunks),
                "inference_sec": round(infer_sec, 3),
                "total_sec": round(elapsed, 3),
                "audio_sec": round(audio_dur, 3),
                "rtf": rtf,
                "peak_vram_gb": peak_vram_gb(),
                "reserved_vram_gb": reserved_vram_gb(),
                "ram_gb": current_ram_gb(),
                "audio_quality": qstats,
            }
            results["cases"].append(entry)
            print(
                f"  [{entry['case']}] chunks={entry['chunks']} | infer={entry['inference_sec']:.2f}s | total={entry['total_sec']:.2f}s | "
                f"audio={entry['audio_sec']:.2f}s | RTF={entry['rtf']:.3f} | VRAM={entry['peak_vram_gb']:.2f}GB (res {entry['reserved_vram_gb']:.2f}GB) | "
                f"SR={qstats['sample_rate']}Hz RMS={qstats['rms_dbfs']}dB",
                flush=True,
            )

        # 2. Voice Cloning + Consecutive Reuse Benchmark (2 consecutive tasks with same reference)
        ref_wav = tmp_dir / "ref_voice.wav"
        # Use the generated 100-char clip as clean realistic speech reference
        first_wav = next(tmp_dir.glob("*.wav"), None)
        if first_wav is not None:
            ref_wav.write_bytes(first_wav.read_bytes())
        else:
            sr_r = 24000
            t = np.linspace(0, 4.0, sr_r * 4, endpoint=False, dtype=np.float32)
            AudioProcessor.save_wav(0.3 * np.sin(2 * np.pi * 200 * t), sr_r, ref_wav)

        vp = VoiceProfile(
            voice_id="bench_clone",
            name="Bench Clone",
            description="Benchmark voice",
            engine_id="voxcpm2",
            model_version="2.0",
            reference_audio_path=str(ref_wav),
            consent_confirmed=True,
        )
        for run_i in (1, 2, 3):
            vs = VoiceSettings()
            if hasattr(vs, "render_mode") and mode != "baseline":
                vs.render_mode = mode
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(0)
            t_start = time.perf_counter()
            req = GenerationRequest(
                text=make_text(120),
                engine_id="voxcpm2",
                language="English",
                voice_profile=vp,
                settings=vs,
                output_path=str(tmp_dir / f"clone_{run_i}.wav"),
            )
            res = eng.synthesize(req)
            elapsed = time.perf_counter() - t_start
            infer_sec = float(res.metadata.get("inference_sec", elapsed)) if res.success else elapsed
            qstats = audio_quality_stats(Path(res.audio_path)) if res.success and res.audio_path else {}
            rtf = round(elapsed / res.duration_sec, 3) if res.success and res.duration_sec > 0 else 999.0
            entry = {
                "case": f"voice_clone_run_{run_i}",
                "chars": 120,
                "chunks": 1,
                "cache_hit": bool(res.metadata.get("cache_hit", False)) if res.success else False,
                "inference_sec": round(infer_sec, 3),
                "total_sec": round(elapsed, 3),
                "audio_sec": round(res.duration_sec, 3),
                "rtf": rtf,
                "peak_vram_gb": peak_vram_gb(),
                "reserved_vram_gb": reserved_vram_gb(),
                "ram_gb": current_ram_gb(),
                "audio_quality": qstats,
            }
            results["cases"].append(entry)
            print(
                f"  [{entry['case']}] cache_hit={entry['cache_hit']} | total={entry['total_sec']:.2f}s | "
                f"audio={entry['audio_sec']:.2f}s | RTF={entry['rtf']:.3f} | VRAM={entry['peak_vram_gb']:.2f}GB (res {entry['reserved_vram_gb']:.2f}GB)",
                flush=True,
            )

    eng.unload()
    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--mode", default="baseline", choices=["baseline", "fast", "balanced", "high_quality"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[100, 500, 1000])
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run_benchmark(args.label, args.mode, args.lengths, Path(args.out) if args.out else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
