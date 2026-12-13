"""Comprehensive automated unit, integration, and headless UI test suite for ZACK AI VOICE STUDIO."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import AppSettings
from app.core.database import DatabaseManager
from app.core.hardware import get_hardware_snapshot
from app.core.i18n import I18n
from app.core.models import (
    CharacterAssignment,
    EngineId,
    GenerationRequest,
    GenerationResult,
    NarrationMode,
    RENDER_MODE_PRESETS,
    RenderMode,
    RenderStage,
    SubtitleSegment,
    SubtitleStyle,
    VoiceProfile,
    VoiceSettings,
)
from app.engines.base import BaseTTSEngine, EngineStatus
from app.engines.model_manager import ModelManager
from app.engines.voxcpm2_engine import VoxCPM2Engine
from app.engines.zonos3_mini_engine import Zonos3MiniEngine
from app.services.audio_processor import AudioProcessor
from app.services.cache_manager import CacheManager
from app.services.character_narration_service import CharacterNarrationService
from app.services.export_service import ExportService, render_export_filename
from app.services.project_service import ProjectService
from app.services.render_queue import RenderQueueService
from app.services.stt_service import STTService
from app.services.subtitle_service import SubtitleService
from app.services.text_processor import TextProcessor
from app.services.voice_library_service import VoiceLibraryService
from app.services.voice_preview_service import VoicePreviewService


def _make_speech_like_wav(path: Path, sr: int = 24000, duration_sec: float = 3.2, f0: float = 180.0) -> Path:
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    env = np.zeros_like(t)
    env[(t >= 0.2) & (t <= 1.2)] = 0.45
    env[(t >= 1.6) & (t <= 2.8)] = 0.45
    sig = env * (0.6 * np.sin(2 * np.pi * f0 * t) + 0.3 * np.sin(2 * np.pi * (f0 * 2.0) * t))
    sig += np.random.default_rng(42).normal(0.0, 0.002, size=t.shape).astype(np.float32)
    AudioProcessor.save_wav(sig, sr, path)
    return path


class TestZackStudio(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.settings = AppSettings.load(self.base)
        self.db = DatabaseManager(self.settings.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_01_ast_syntax_all_python_files(self) -> None:
        py_files = list((ROOT / "app").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))
        self.assertGreater(len(py_files), 24)
        for fp in py_files:
            src = fp.read_text(encoding="utf-8")
            ast.parse(src, filename=str(fp))

    def test_02_settings_i18n_and_hardware(self) -> None:
        self.settings.default_sample_rate = 48000
        self.settings.ui_language = "km"
        self.settings.save()
        reloaded = AppSettings.load(self.base)
        self.assertEqual(reloaded.default_sample_rate, 48000)
        self.assertEqual(reloaded.ui_language, "km")

        # Temp cleanup test
        tmp_file = Path(reloaded.temp_dir) / "scratch.tmp"
        tmp_file.write_text("temp", encoding="utf-8")
        self.assertGreaterEqual(reloaded.clear_temp_files(), 1)
        self.assertFalse(tmp_file.exists())

        # Bilingual EN/KM i18n
        tr = I18n("en")
        self.assertEqual(tr.t("nav_dashboard"), "Dashboard")
        tr.set_language("km")
        self.assertIn("ផ្ទាំង", tr.t("nav_dashboard"))

        hw = get_hardware_snapshot("auto", use_cache=False)
        self.assertIn(hw.recommended_device, ("cuda", "cpu"))
        self.assertGreaterEqual(hw.cpu_count, 1)

    def test_03_model_manager_khmer_matrix_and_license(self) -> None:
        mm = ModelManager(self.settings)
        self.assertEqual(len(mm.list_engines()), 8)
        self.assertEqual(len(mm.list_auxiliary_models()), 4)

        # VoxCPM 2 officially verifies Khmer (km) per openbmb/VoxCPM2 model card; Kokoro & XTTS-v2 do not
        khmer_engines = [c.engine_id for c in mm.suggest_compatible_engines("Khmer")]
        self.assertIn(EngineId.VOXCPM2.value, khmer_engines)
        self.assertNotIn(EngineId.KOKORO.value, khmer_engines)
        self.assertNotIn(EngineId.XTTS_V2.value, khmer_engines)

        # Commercial license honesty: XTTS-v2 is CPML non-commercial
        xtts = mm.get_engine(EngineId.XTTS_V2.value)
        self.assertFalse(xtts.capabilities.commercial_use_allowed)

        # Zonos 3 Mini license gating
        zonos = mm.get_engine(EngineId.ZONOS3_MINI.value)
        assert isinstance(zonos, Zonos3MiniEngine)
        ok_before, _ = zonos.validate_availability_and_license()
        self.assertFalse(ok_before)

        zonos.local_model_path.mkdir(parents=True, exist_ok=True)
        (zonos.local_model_path / "LICENSE").write_text("Apache-2.0", encoding="utf-8")
        # Still blocked until model weights/config exist
        ok_no_weights, _ = zonos.validate_availability_and_license()
        self.assertFalse(ok_no_weights)
        (zonos.local_model_path / "config.json").write_text("{}", encoding="utf-8")
        ok_after, _ = zonos.validate_availability_and_license()
        self.assertTrue(ok_after)

        # Delete local weights cleanly
        mm.delete_model(EngineId.ZONOS3_MINI.value)
        self.assertFalse(zonos.is_installed())

    def test_04_text_processor_khmer_english_chinese_and_exports(self) -> None:
        self.assertEqual(TextProcessor.detect_language("សួស្តី ពិភពលោក កម្ពុជា"), "Khmer")
        self.assertEqual(TextProcessor.detect_language("こんにちは世界"), "Japanese")
        self.assertEqual(TextProcessor.detect_language("你好，欢迎使用语音工作室。"), "Chinese Mandarin")
        self.assertEqual(TextProcessor.detect_language("Hello, welcome to Zack AI Voice Studio."), "English")

        # Khmer sentence splitting on ។
        km_sents = TextProcessor.split_sentences("សួស្តីកម្ពុជា។ នេះគឺជាស្ទូឌីយោសំឡេង។")
        self.assertEqual(len(km_sents), 2)

        replaced = TextProcessor.apply_pronunciation_dictionary(
            "Use VoxCPM 2 in 2026.",
            [{"term": "VoxCPM", "replacement": "Vox C P M", "case_sensitive": True}],
        )
        self.assertIn("Vox C P M", replaced)
        norm = TextProcessor.normalize_punctuation_and_numbers("Save 50% and $100 [pause:500ms] today.", language="English")
        self.assertIn("50 percent", norm)
        self.assertIn("100 dollars", norm)

        chunks = TextProcessor.chunk_text("Sentence one. Sentence two. Sentence three.", max_chars=28)
        self.assertGreaterEqual(len(chunks), 2)

        # Export TXT, DOCX, JSON, PDF
        for fmt in ("txt", "docx", "json", "pdf"):
            out = TextProcessor.export_text("Hello studio!\nសួស្តី!", self.base / f"doc.{fmt}", fmt=fmt)
            self.assertTrue(Path(out).exists())
            self.assertGreater(Path(out).stat().st_size, 20)

    def test_05_audio_editor_effects_multitrack_separation_and_video_mux(self) -> None:
        wav_path = _make_speech_like_wav(self.base / "voice.wav", f0=180.0)
        bgm_path = _make_speech_like_wav(self.base / "bgm.wav", f0=310.0)

        analysis = AudioProcessor.analyze_reference_audio(wav_path)
        self.assertAlmostEqual(analysis.duration_sec, 3.2, delta=0.15)
        self.assertGreater(analysis.speech_ratio, 0.3)
        self.assertFalse(analysis.has_clipping)
        self.assertIsNotNone(analysis.recommended_segment)

        # Trim, Cut, Split, Copy/Paste, Merge
        trimmed = AudioProcessor.trim_audio(wav_path, 0.2, 1.2, self.base / "trim.wav")
        self.assertTrue(Path(trimmed).exists())

        cut = AudioProcessor.cut_region(wav_path, 1.0, 1.8, self.base / "cut.wav")
        y_cut, sr_cut = AudioProcessor.load_audio(cut)
        self.assertLess(len(y_cut) / sr_cut, 2.7)

        p1, p2 = AudioProcessor.split_audio(wav_path, 1.5, self.base / "p1.wav", self.base / "p2.wav")
        self.assertTrue(Path(p1).exists() and Path(p2).exists())

        pasted = AudioProcessor.paste_clip(p1, p2, 0.5, self.base / "pasted.wav")
        self.assertTrue(Path(pasted).exists())

        merged = AudioProcessor.merge_audio([p1, p2], self.base / "merged.wav", pause_ms=0, crossfade_ms=20)
        self.assertTrue(Path(merged).exists())

        # Full Studio Effects (EQ, Compressor, Reverb, Pitch, Speed, Noise Reduction, Normalize)
        fx = AudioProcessor.apply_effects(
            wav_path,
            self.base / "fx.wav",
            volume_gain=1.1,
            normalize=True,
            remove_silence=True,
            fade_in_ms=50,
            fade_out_ms=50,
            speed=1.05,
            pitch_semitones=1.0,
            reduce_noise=True,
            eq_low_db=2.0,
            eq_mid_db=-1.0,
            eq_high_db=1.5,
            compressor=True,
            reverb=0.2,
        )
        self.assertTrue(Path(fx).exists())

        # Multi-track mixing with auto-ducking
        mixed = AudioProcessor.mix_multitrack(wav_path, bgm_path, self.base / "mixed.wav", bgm_gain=0.25, auto_duck=True)
        self.assertTrue(Path(mixed).exists())

        # Voice / Music separation
        voc, mus = AudioProcessor.separate_voice_and_music(mixed, self.base / "stems")
        self.assertTrue(Path(voc).exists() and Path(mus).exists())

        # Multi-format audio export
        for fmt in ("wav", "mp3", "flac", "ogg", "m4a"):
            out = AudioProcessor.export_audio(fx, self.base / f"out.{fmt}", fmt=fmt, sample_rate=44100)
            self.assertTrue(Path(out).exists())
            self.assertGreater(Path(out).stat().st_size, 100)

        # Synthetic tiny MP4 video -> extract audio & mux replaced audio
        tiny_mp4 = self.base / "sample.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=320x240:d=2",
                "-i", str(wav_path),
                "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                str(tiny_mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        extracted = AudioProcessor.extract_audio_from_video(tiny_mp4, self.base / "ext.wav")
        self.assertTrue(Path(extracted).exists())
        dubbed_mp4 = AudioProcessor.mux_audio_into_video(tiny_mp4, mixed, self.base / "dubbed.mp4")
        self.assertTrue(Path(dubbed_mp4).exists() and Path(dubbed_mp4).stat().st_size > 1000)

    def test_06_stt_chunking_speaker_clustering_and_exports(self) -> None:
        # Build 2-speaker synthetic audio (different pitch/spectral profiles)
        sr = 16000
        t = np.linspace(0, 4.0, sr * 4, endpoint=False, dtype=np.float32)
        a1 = 0.4 * np.sin(2 * np.pi * 130 * t[: sr * 2]) + 0.2 * np.sin(2 * np.pi * 260 * t[: sr * 2])
        a2 = 0.4 * np.sin(2 * np.pi * 320 * t[: sr * 2]) + 0.2 * np.sin(2 * np.pi * 640 * t[: sr * 2])
        audio = np.concatenate([a1, a2]).astype(np.float32)

        windows = STTService._build_vad_chunks(audio, sr, max_chunk_sec=2.0, overlap_sec=0.3, use_vad=False)
        self.assertGreaterEqual(len(windows), 2)

        segs = [
            SubtitleSegment(1, 0.0, 1.9, "Hello from speaker one."),
            SubtitleSegment(2, 2.0, 3.9, "សួស្តី ពីអ្នកនិយាយទីពីរ។"),
        ]
        speakers = STTService._assign_speakers(audio, sr, segs)
        self.assertGreaterEqual(len(speakers), 1)
        self.assertTrue(all(s.speaker.startswith("Speaker ") for s in segs))

        # Export transcript in TXT, SRT, VTT, DOCX, JSON
        for fmt in ("txt", "srt", "vtt", "docx", "json"):
            out = STTService.export_transcript(segs, self.base / f"tr.{fmt}", fmt=fmt)
            self.assertTrue(Path(out).exists())

    def test_07_subtitle_service_khmer_ass_shift_and_roundtrip(self) -> None:
        wav_path = _make_speech_like_wav(self.base / "narration.wav")
        script = "Across the Mekong basin, morning light settles. សួស្តី កម្ពុជា។"
        segs = SubtitleService.align_audio_with_text(wav_path, script)
        self.assertEqual(len(segs), 2)
        self.assertLess(segs[0].start_sec, segs[0].end_sec)

        # Shift timestamps
        old_start = segs[0].start_sec
        SubtitleService.shift_timestamps(segs, 1.5)
        self.assertAlmostEqual(segs[0].start_sec, old_start + 1.5, places=2)

        style = SubtitleStyle(font_name="Khmer OS Siemreap", font_size=28, primary_color="#FFFF00", position="Bottom")
        for fmt in ("srt", "vtt", "ass", "txt", "json"):
            out = SubtitleService.export_subtitles(segs, self.base / f"out.{fmt}", fmt=fmt, style=style)
            self.assertTrue(Path(out).exists())

        ass_content = (self.base / "out.ass").read_text(encoding="utf-8-sig")
        self.assertIn("Khmer OS Siemreap", ass_content)
        self.assertIn("សួស្តី កម្ពុជា", ass_content)

        reloaded_srt = SubtitleService.import_subtitles(self.base / "out.srt")
        reloaded_ass = SubtitleService.import_subtitles(self.base / "out.ass")
        self.assertEqual(len(reloaded_srt), 2)
        self.assertEqual(len(reloaded_ass), 2)

        split = SubtitleService.split_segment(reloaded_srt, 0)
        self.assertEqual(len(split), 3)
        merged = SubtitleService.merge_with_next(split, 0)
        self.assertEqual(len(merged), 2)
        replaced = SubtitleService.search_and_replace(merged, "Mekong", "Tonle Sap")
        self.assertEqual(replaced, 1)

    def test_08_voice_library_projects_recovery_and_export_center(self) -> None:
        vlib = VoiceLibraryService(self.settings, self.db)
        psvc = ProjectService(self.settings, self.db)

        ref = _make_speech_like_wav(self.base / "speaker_ref.wav")
        unconsented = VoiceProfile(
            voice_id="v_no_consent",
            name="Unconsented",
            description="Test",
            engine_id=EngineId.VOXCPM2.value,
            model_version="2.0",
            reference_audio_path=str(ref),
            consent_confirmed=False,
        )
        with self.assertRaises(PermissionError):
            vlib.save_voice(unconsented)

        consented = VoiceProfile(
            voice_id="v_ok",
            name="Zack Narrator",
            description="Warm narrator",
            engine_id=EngineId.VOXCPM2.value,
            model_version="2.0",
            category="Documentary",
            reference_audio_path=str(ref),
            reference_transcript="This is a sample reference.",
            settings=VoiceSettings(emotion="Documentary", similarity=0.85),
            tags=["narration"],
            consent_confirmed=True,
        )
        saved = vlib.save_voice(consented)
        self.assertTrue(Path(saved.reference_audio_path).exists())
        self.assertEqual(len(vlib.list_voices(category="Documentary")), 1)

        pkg = vlib.export_voice_bundle(saved.voice_id, self.base / "zack_narrator.zackvoice")
        imported = vlib.import_voice_bundle(pkg)
        self.assertNotEqual(imported.voice_id, saved.voice_id)

        # Project create, save state, recovery, save-as, open folder, delete
        proj = psvc.create_project("Test Documentary")
        psvc.save_project_state(proj, {"tts": {"script": "Saved narration text."}}, is_recovery=True)
        restored = psvc.load_project_state(proj)
        self.assertEqual(restored["tts"]["script"], "Saved narration text.")

        copy_proj = psvc.save_project_as(proj.project_id, "Doc Copy", self.base / "CopiedProjects")
        self.assertIsNotNone(copy_proj)
        assert copy_proj is not None
        opened = psvc.open_project_from_folder(copy_proj.root_path)
        self.assertEqual(opened.name, "Doc Copy")

        psvc.clear_project_workspace(proj.project_id)
        self.assertEqual(len(vlib.list_voices()), 2)  # VoiceLibrary completely preserved

        psvc.delete_project(copy_proj.project_id, delete_files=True)
        self.assertFalse(Path(copy_proj.root_path).exists())

        # Export Center batch audio + naming template
        fname = render_export_filename("{project}_{name}_{index}", project="My Show", name="ep1", index=3, ext="mp3")
        self.assertEqual(fname, "My_Show_ep1_003.mp3")
        outs = ExportService.batch_export_audio(
            [ref],
            self.base / "BatchExp",
            fmt="mp3",
            sample_rate=44100,
            project_name="My Show",
        )
        self.assertEqual(len(outs), 1)
        self.assertTrue(Path(outs[0]).exists())

    def test_09_headless_ui_main_window_and_all_12_modules(self) -> None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from app.ui.app_context import AppContext
        from app.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        ctx = AppContext(self.settings)
        win = MainWindow(ctx)

        # Verify all 13 sidebar modules exist (including Character Manager) and switch cleanly
        self.assertEqual(win.nav_list.count(), 13)
        self.assertEqual(win.stack.count(), 13)
        for idx in range(13):
            win.nav_list.setCurrentRow(idx)
            self.assertEqual(win.stack.currentIndex(), idx)

        # Verify beginner-friendly collapsible Advanced Settings starts collapsed & AudioPlayerBar has Resume/Replay
        self.assertFalse(win.page_tts.adv_panel.isVisibleTo(win.page_tts))
        self.assertIsNotNone(win.page_tts.player.btn_resume)
        self.assertIsNotNone(win.page_tts.player.btn_replay)

        # Verify Khmer <-> English UI switching
        ctx.set_ui_language("km")
        self.assertIn("ផ្ទាំង", win.nav_list.item(0).text())
        ctx.set_ui_language("en")
        self.assertIn("Dashboard", win.nav_list.item(0).text())

        # Verify previously broken Voice -> TTS routing works cleanly
        ref = _make_speech_like_wav(self.base / "ui_ref.wav")
        vp = ctx.voice_library.save_voice(
            VoiceProfile(
                voice_id="v_ui",
                name="UI Test Voice",
                description="Test",
                engine_id=EngineId.VOXCPM2.value,
                model_version="2.0",
                reference_audio_path=str(ref),
                consent_confirmed=True,
            )
        )
        ctx.openVoiceInTTS.emit(vp)
        self.assertEqual(win.stack.currentIndex(), 1)

        # Verify LiveRenderMonitor and Render Mode controls exist on TTS page
        self.assertIsNotNone(win.page_tts.render_monitor)
        self.assertEqual(win.page_tts.cmb_render_mode.count(), 3)

        # Stop timers & render queue before closing in headless test
        win.page_dashboard._timer.stop()
        win.page_tts.render_monitor.stop_polling()
        win._autosave_timer.stop()
        ctx.render_queue.shutdown()
        win.close()
        app.processEvents()

    def test_10_cache_manager_validation_and_eviction(self) -> None:
        cm = CacheManager(max_prompt_entries=2, max_audio_entries=4)
        ref = _make_speech_like_wav(self.base / "cache_ref.wav")
        calls = {"n": 0}

        def _builder():
            calls["n"] += 1
            return {"embedding": np.ones((4, 8), dtype=np.float32)}

        val1, hit1 = cm.get_or_build_prompt_feature(
            engine_id="voxcpm2",
            reference_path=str(ref),
            prompt_path=None,
            prompt_text="",
            builder=_builder,
        )
        self.assertFalse(hit1)
        self.assertEqual(calls["n"], 1)

        # Second call with unchanged file must HIT cache
        val2, hit2 = cm.get_or_build_prompt_feature(
            engine_id="voxcpm2",
            reference_path=str(ref),
            prompt_path=None,
            prompt_text="",
            builder=_builder,
        )
        self.assertTrue(hit2)
        self.assertIs(val1, val2)
        self.assertEqual(calls["n"], 1)

        # Modifying source WAV changes file_fingerprint -> automatic cache invalidation
        _make_speech_like_wav(ref, duration_sec=3.6, f0=220.0)
        _, hit3 = cm.get_or_build_prompt_feature(
            engine_id="voxcpm2",
            reference_path=str(ref),
            prompt_path=None,
            prompt_text="",
            builder=_builder,
        )
        self.assertFalse(hit3)
        self.assertEqual(calls["n"], 2)

        # Audio array cache + stats + clear_all
        arr = np.zeros(1024, dtype=np.float32)
        cm.set_audio_array(ref, 48000, arr, 48000)
        cached_arr = cm.get_audio_array(ref, 48000)
        self.assertIsNotNone(cached_arr)
        st = cm.stats()
        self.assertGreaterEqual(st["hits"], 2)
        self.assertGreater(st["hit_rate_percent"], 0.0)

        removed = cm.clear_all()
        self.assertGreaterEqual(removed, 2)
        self.assertEqual(cm.stats()["total_entries"], 0)

    def test_11_render_modes_memory_merge_and_serialized_queue(self) -> None:
        # 1. Verify all 3 render modes are defined cleanly
        for m in (RenderMode.FAST.value, RenderMode.BALANCED.value, RenderMode.HIGH_QUALITY.value):
            self.assertIn(m, RENDER_MODE_PRESETS)
            self.assertGreater(RENDER_MODE_PRESETS[m]["inference_timesteps"], 0)
        self.assertLess(
            RENDER_MODE_PRESETS[RenderMode.FAST.value]["inference_timesteps"],
            RENDER_MODE_PRESETS[RenderMode.BALANCED.value]["inference_timesteps"],
        )
        self.assertLess(
            RENDER_MODE_PRESETS[RenderMode.BALANCED.value]["inference_timesteps"],
            RENDER_MODE_PRESETS[RenderMode.HIGH_QUALITY.value]["inference_timesteps"],
        )

        # 2. Verify in-memory AudioProcessor.merge_arrays avoids disk round-trip and merges cleanly
        sr = 48000
        a1 = np.full(sr, 0.25, dtype=np.float32)
        a2 = np.full(sr, 0.25, dtype=np.float32)
        merged_pause = AudioProcessor.merge_arrays([a1, a2], sr, pause_ms=100, crossfade_ms=20, trim_edge_silence=False)
        self.assertAlmostEqual(len(merged_pause), sr + int(sr * 0.1) + sr, delta=32)
        merged_xfade = AudioProcessor.merge_arrays([a1, a2], sr, pause_ms=0, crossfade_ms=20, trim_edge_silence=False)
        self.assertAlmostEqual(len(merged_xfade), sr + sr - int(sr * 0.02), delta=32)

        # 3. Verify WAV fast-copy export preserves identical 48 kHz PCM16 without FFmpeg re-encode
        src_wav = self.base / "native48.wav"
        dst_wav = self.base / "copy48.wav"
        AudioProcessor.save_wav(a1, sr, src_wav)
        AudioProcessor.export_audio(src_wav, dst_wav, fmt="wav", sample_rate=48000, channels=1)
        self.assertEqual(src_wav.stat().st_size, dst_wav.stat().st_size)

        # 4. Verify RenderQueueService executes 3 queued jobs strictly sequentially (no GPU contention)
        import threading
        import time

        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication

        _ = QApplication.instance() or QApplication([])
        rq = RenderQueueService()
        order: list[str] = []
        active_now = {"count": 0, "max_concurrent": 0}
        done_evt = threading.Event()

        def _make_job(tag: str):
            def _run(report_cb=None, cancel_check=None):
                active_now["count"] += 1
                active_now["max_concurrent"] = max(active_now["max_concurrent"], active_now["count"])
                if report_cb:
                    report_cb(50, f"Working {tag}", stage=RenderStage.AI_GENERATION.value, audio_dur=2.0)
                time.sleep(0.05)
                order.append(tag)
                active_now["count"] -= 1
                if tag == "job3":
                    done_evt.set()
                return GenerationResult(success=True, duration_sec=2.0)

            return _run

        rq.enqueue("Job 1", _make_job("job1"))
        rq.enqueue("Job 2", _make_job("job2"))
        rq.enqueue("Job 3", _make_job("job3"))
        self.assertTrue(done_evt.wait(timeout=5.0))
        self.assertEqual(order, ["job1", "job2", "job3"])
        self.assertEqual(active_now["max_concurrent"], 1)
        rq.shutdown()

    def _make_recording_stub_engine(self, recorded_calls: list) -> VoxCPM2Engine:
        """Build a lightweight deterministic VoxCPM2Engine with mock tts_model to test anchor locking & chunk routing."""
        import types

        eng = VoxCPM2Engine(self.base / "models", anchor_dir=self.base / "preset_anchors")
        eng.status = EngineStatus.READY
        sr = 24000

        class _FakeTTSModel:
            sample_rate = sr
            config = types.SimpleNamespace(max_length=2048, dtype="bfloat16")
            device = "cpu"

            def text_tokenizer(self, s: str):
                return list(range(max(1, len(s) // 2)))

            def build_prompt_cache(self, prompt_text=None, prompt_wav_path=None, reference_wav_path=None):
                return {"mode": "reference", "ref_wav": str(reference_wav_path or prompt_wav_path or "")}

            def generate_with_prompt_cache(self, target_text="", prompt_cache=None, **kwargs):
                import torch

                recorded_calls.append(
                    {
                        "text": target_text,
                        "has_prompt_cache": prompt_cache is not None,
                        "ref_wav": (prompt_cache or {}).get("ref_wav", ""),
                    }
                )
                # 2.2s non-silent tone so anchor saver trims & persists a valid reference clip
                t = np.linspace(0, 2.2, int(sr * 2.2), endpoint=False, dtype=np.float32)
                wav = 0.25 * np.sin(2 * np.pi * 220.0 * t)
                return torch.from_numpy(wav).unsqueeze(0), None, None

        eng._model = types.SimpleNamespace(tts_model=_FakeTTSModel())
        return eng

    def test_12_single_voice_20_sentences_consistency(self) -> None:
        """TEST 1: 20-sentence story in Single Voice mode uses 100% identical voice ID & locked anchor."""
        recorded: list = []
        mm = ModelManager(self.settings)
        stub = self._make_recording_stub_engine(recorded)
        mm._engines[EngineId.VOXCPM2.value] = stub
        vlib = VoiceLibraryService(self.settings, self.db)
        narr = CharacterNarrationService(mm, vlib)

        sentences = [f"Sentence number {i} tells the inspiring story of Dara in his quiet village." for i in range(1, 21)]
        story = " ".join(sentences)
        blocks = narr.parse_script(story, NarrationMode.SINGLE_VOICE.value)
        valid, missing, bound = narr.validate_assignments(
            blocks,
            {},
            mode=NarrationMode.SINGLE_VOICE.value,
            single_voice_id="voxcpm2_khmer_m01",
            single_voice_name="Khmer Male 01 — Narrator",
            single_engine_id=EngineId.VOXCPM2.value,
        )
        self.assertTrue(valid)
        self.assertEqual(missing, [])
        self.assertTrue(all(b.voice_id == "voxcpm2_khmer_m01" for b in bound))

        out_wav = self.base / "single_20.wav"
        res = narr.render_narration(
            bound,
            mode=NarrationMode.SINGLE_VOICE.value,
            default_engine_id=EngineId.VOXCPM2.value,
            language="English",
            settings=VoiceSettings(max_chunk_chars=220),
            output_path=out_wav,
        )
        self.assertTrue(res.success, res.error_message)
        self.assertTrue(out_wav.exists())
        self.assertGreaterEqual(len(recorded), 4)
        # Chunk 1 creates anchor WAV; EVERY subsequent chunk MUST use that exact locked anchor prompt_cache!
        self.assertTrue(res.metadata.get("voice_anchor_locked"))
        self.assertEqual(set(res.metadata.get("chunk_voice_ids", [])), {"voxcpm2_km_sokha"})
        anchor_refs = {c["ref_wav"] for c in recorded[1:]}
        self.assertEqual(len(anchor_refs), 1)
        self.assertTrue(next(iter(anchor_refs)).endswith("voxcpm2_km_sokha.wav"))

    def test_13_multi_voice_three_characters_consistency_and_export(self) -> None:
        """TEST 2: Multi-voice dialogue with 3 characters preserves each character's voice & blocks unassigned."""
        recorded: list = []
        mm = ModelManager(self.settings)
        stub = self._make_recording_stub_engine(recorded)
        mm._engines[EngineId.VOXCPM2.value] = stub
        vlib = VoiceLibraryService(self.settings, self.db)
        narr = CharacterNarrationService(mm, vlib)

        script = (
            "[NARRATOR]\n"
            "នៅក្នុងភូមិតូចមួយ មានក្មេងប្រុសម្នាក់ឈ្មោះ ដារ៉ា។\n\n"
            "[FATHER]\n"
            "កូនអើយ! ជីវិតមិនមែនវាស់តម្លៃមនុស្សតាមភាពមានបាននោះទេ។\n\n"
            "[DARA]\n"
            "ថ្ងៃនេះ ក្តីសុបិនរបស់ខ្ញុំចាប់ផ្តើមក្លាយជាការពិតហើយ!\n\n"
            "[NARRATOR]\n"
            "ឪពុកម្តាយរបស់គាត់ញញឹមដោយក្តីរំភើប។\n\n"
            "[FATHER]\n"
            "ប៉ាមានមោទនភាពចំពោះកូនណាស់។"
        )
        blocks = narr.parse_script(script, NarrationMode.MULTI_VOICE.value)
        self.assertEqual(len(blocks), 5)
        self.assertEqual([b.character_name for b in blocks], ["Narrator", "Father", "Dara", "Narrator", "Father"])

        # Missing Dara MUST fail validation (never randomly assign!)
        partial_chars = {
            "Narrator": CharacterAssignment("Narrator", "voxcpm2_khmer_m01", "Khmer Male 01", EngineId.VOXCPM2.value),
            "Father": CharacterAssignment("Father", "voxcpm2_khmer_m03", "Khmer Male 03", EngineId.VOXCPM2.value),
        }
        ok_partial, missing_partial, _ = narr.validate_assignments(
            blocks, partial_chars, mode=NarrationMode.MULTI_VOICE.value
        )
        self.assertFalse(ok_partial)
        self.assertEqual(missing_partial, ["Dara"])

        # Assign all 3 characters cleanly
        full_chars = dict(partial_chars)
        full_chars["Dara"] = CharacterAssignment("Dara", "voxcpm2_khmer_m02", "Khmer Male 02", EngineId.VOXCPM2.value)
        ok_full, missing_full, bound = narr.validate_assignments(
            blocks, full_chars, mode=NarrationMode.MULTI_VOICE.value
        )
        self.assertTrue(ok_full)
        self.assertEqual(missing_full, [])

        out_wav = self.base / "multi_story.wav"
        char_dir = self.base / "char_tracks"
        res = narr.render_narration(
            bound,
            mode=NarrationMode.MULTI_VOICE.value,
            default_engine_id=EngineId.VOXCPM2.value,
            language="Khmer",
            settings=VoiceSettings(),
            output_path=out_wav,
            export_per_character_dir=char_dir,
        )
        self.assertTrue(res.success, res.error_message)
        self.assertTrue(out_wav.exists())

        out_blocks = res.metadata.get("dialogue_blocks", [])
        self.assertEqual(len(out_blocks), 5)
        # Verify each character consistently kept their exact voice ID across repeated appearances
        by_char_vids: dict[str, set[str]] = {}
        for ob in out_blocks:
            by_char_vids.setdefault(ob["character_name"], set()).add(ob["voice_id"])
        self.assertEqual(by_char_vids["Narrator"], {"voxcpm2_khmer_m01"})
        self.assertEqual(by_char_vids["Father"], {"voxcpm2_khmer_m03"})
        self.assertEqual(by_char_vids["Dara"], {"voxcpm2_khmer_m02"})

        # Verify separate per-character audio files + full bundle export (WAV/MP3/SRT/VTT/TXT)
        char_files = res.metadata.get("character_audio_files", {})
        self.assertEqual(set(char_files.keys()), {"Narrator", "Father", "Dara"})
        for fp in char_files.values():
            self.assertTrue(Path(fp).exists())

        subs = [SubtitleSegment.from_dict(s) for s in res.metadata.get("subtitle_segments", [])]
        bundle = CharacterNarrationService.export_narration_bundle(
            combined_audio_path=out_wav,
            output_dir=self.base / "bundle_out",
            base_name="dara_story",
            audio_format="mp3",
            script_text=script,
            subtitle_segments=subs,
            character_audio_files=char_files,
            include_srt=True,
            include_vtt=True,
            include_txt=True,
            include_character_tracks=True,
        )
        for key in ("combined_audio", "srt", "vtt", "txt", "character:Narrator", "character:Father", "character:Dara"):
            self.assertIn(key, bundle)
            self.assertTrue(Path(bundle[key]).exists())

    def test_14_long_story_multi_chunk_no_voice_drift(self) -> None:
        """TEST 3: Long multi-paragraph story across many chunks preserves order and single voice identity."""
        recorded: list = []
        mm = ModelManager(self.settings)
        stub = self._make_recording_stub_engine(recorded)
        mm._engines[EngineId.VOXCPM2.value] = stub
        vlib = VoiceLibraryService(self.settings, self.db)
        narr = CharacterNarrationService(mm, vlib)

        paragraphs = [
            f"Paragraph {p}: " + " ".join(f"Line {p}.{s} continues the journey." for s in range(1, 6))
            for p in range(1, 13)
        ]
        long_story = "\n\n".join(paragraphs)
        self.assertGreater(len(long_story), 2000)

        blocks = narr.parse_script(long_story, NarrationMode.SINGLE_VOICE.value)
        self.assertEqual(len(blocks), 12)
        ok, _, bound = narr.validate_assignments(
            blocks,
            {},
            mode=NarrationMode.SINGLE_VOICE.value,
            single_voice_id="voxcpm2_narrator_m",
            single_voice_name="Studio Narrator (Male)",
            single_engine_id=EngineId.VOXCPM2.value,
        )
        self.assertTrue(ok)
        res = narr.render_narration(
            bound,
            mode=NarrationMode.SINGLE_VOICE.value,
            default_engine_id=EngineId.VOXCPM2.value,
            language="English",
            settings=VoiceSettings(max_chunk_chars=300),
            output_path=self.base / "long_story.wav",
        )
        self.assertTrue(res.success, res.error_message)
        self.assertGreaterEqual(len(recorded), 8)
        self.assertEqual(set(res.metadata.get("chunk_voice_ids", [])), {"voxcpm2_narrator_m"})
        # Every chunk after chunk 1 reuses the exact same locked anchor file
        self.assertEqual(len({c["ref_wav"] for c in recorded[1:]}), 1)
        # Paragraph order preserved
        self.assertIn("Paragraph 1:", recorded[0]["text"])
        self.assertIn("Paragraph 12:", recorded[-1]["text"])

    def test_15_project_save_and_reopen_voice_assignments(self) -> None:
        """TEST 4: Saving and reopening a project restores narration mode, voice settings, and all character mappings."""
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from app.ui.app_context import AppContext
        from app.ui.pages.text_to_voice_page import TextToVoicePage

        app = QApplication.instance() or QApplication([])
        ctx = AppContext(self.settings)
        page1 = TextToVoicePage(ctx)
        page1.set_narration_mode(NarrationMode.MULTI_VOICE.value)
        page1.txt_input.setPlainText("[NARRATOR]\nHello.\n\n[DARA]\nHi!\n\n[FATHER]\nStay strong.")
        page1.spn_speed.setValue(1.15)
        page1.spn_pitch.setValue(-1.0)
        page1.cmb_language.setCurrentText("Khmer")
        page1._characters = {
            "Narrator": CharacterAssignment("Narrator", "voxcpm2_khmer_m01", "Khmer Male 01 — Narrator", EngineId.VOXCPM2.value),
            "Dara": CharacterAssignment("Dara", "voxcpm2_khmer_m02", "Khmer Male 02 — Youth (Dara)", EngineId.VOXCPM2.value),
            "Father": CharacterAssignment("Father", "voxcpm2_khmer_m03", "Khmer Male 03 — Elder (Father)", EngineId.VOXCPM2.value),
            "Mother": CharacterAssignment("Mother", "voxcpm2_khmer_f01", "Khmer Female 01 — Warm (Mother)", EngineId.VOXCPM2.value),
        }

        proj = ctx.project_service.create_project("Khmer Multi-Voice Project")
        ctx.project_service.save_project_state(proj, {"tts": page1.get_project_state()}, is_recovery=False)

        # Reopen into brand new page instance
        reloaded_state = ctx.project_service.load_project_state(proj)
        page2 = TextToVoicePage(ctx)
        page2.restore_project_state(reloaded_state["tts"])

        self.assertEqual(page2._narration_mode, NarrationMode.MULTI_VOICE.value)
        self.assertTrue(page2.rb_multi_voice.isChecked())
        self.assertAlmostEqual(page2.spn_speed.value(), 1.15, places=2)
        self.assertAlmostEqual(page2.spn_pitch.value(), -1.0, places=2)
        self.assertEqual(page2.cmb_language.currentText(), "Khmer")
        self.assertEqual(page2._characters["Narrator"].voice_id, "voxcpm2_khmer_m01")
        self.assertEqual(page2._characters["Dara"].voice_id, "voxcpm2_khmer_m02")
        self.assertEqual(page2._characters["Father"].voice_id, "voxcpm2_khmer_m03")
        self.assertEqual(page2._characters["Mother"].voice_id, "voxcpm2_khmer_f01")

        page1.render_monitor.stop_polling()
        page2.render_monitor.stop_polling()
        ctx.render_queue.shutdown()
        app.processEvents()

    def test_16_switch_single_to_multi_voice_no_random_assignment_and_library(self) -> None:
        """TEST 5: Switching Single -> Multi-Voice enables manual assignment with ZERO random voices + Library catalog."""
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from app.ui.app_context import AppContext
        from app.ui.pages.text_to_voice_page import TextToVoicePage

        app = QApplication.instance() or QApplication([])
        ctx = AppContext(self.settings)
        page = TextToVoicePage(ctx)

        # Default mode must be Single Voice
        self.assertEqual(page._narration_mode, NarrationMode.SINGLE_VOICE.value)
        self.assertTrue(page.rb_single_voice.isChecked())
        self.assertFalse(page.char_panel.isVisibleTo(page))

        page.txt_input.setPlainText("[NARRATOR]\nLine 1.\n\n[DARA]\nLine 2.\n\n[FATHER]\nLine 3.")
        # Switch to Multi-Voice mode
        page.rb_multi_voice.setChecked(True)
        self.assertEqual(page._narration_mode, NarrationMode.MULTI_VOICE.value)
        self.assertTrue(page.char_panel.isVisibleTo(page))
        self.assertEqual(set(page._characters.keys()), {"Narrator", "Dara", "Father"})
        # CRITICAL: Every newly discovered character MUST start Unassigned (no random voice!)
        for cname, ca in page._characters.items():
            self.assertFalse(ca.is_assigned, f"Character '{cname}' must not be randomly assigned!")
            self.assertEqual(ca.voice_id, "")

        # Verify VoicePreviewService catalog filtering, favorites, and speaker detection
        all_cards = ctx.voice_preview.list_catalog_voices()
        self.assertGreaterEqual(len(all_cards), 10)
        km_male = ctx.voice_preview.list_catalog_voices(language="Khmer", gender="Male")
        self.assertGreaterEqual(len(km_male), 3)
        fav_state = ctx.voice_preview.toggle_favorite(km_male[0])
        self.assertTrue(fav_state)
        favs = ctx.voice_preview.list_catalog_voices(favorites_only=True)
        self.assertTrue(any(c.voice_id == km_male[0].voice_id for c in favs))

        # Speaker detector proposes tagged dialogue for review without assigning voices
        proposed, det_chars = CharacterNarrationService.detect_speakers_for_review(
            "ឪពុកប្រាប់គាត់ថា «កូនអើយ! ខិតខំរៀនណា!» ដារ៉ាឆ្លើយថា «បាទប៉ា!»"
        )
        self.assertIn("[FATHER]", proposed)
        self.assertIn("[DARA]", proposed)
        self.assertIn("Father", det_chars)
        self.assertIn("Dara", det_chars)

        page.render_monitor.stop_polling()
        ctx.render_queue.shutdown()
        app.processEvents()

    def test_17_khmer_30_voices_engine_discovery_comparison_and_invalid_id_guard(self) -> None:
        """Section J Tests 1, 2, 6, 7: Khmer discovery (zero load), exact preview IDs, 4-voice compare, & invalid ID rejection."""
        recorded: list = []
        mm = ModelManager(self.settings)
        vlib = VoiceLibraryService(self.settings, self.db)
        prev = VoicePreviewService(self.settings, mm, vlib)

        # 1. Real Engine Discovery runs WITHOUT loading any model into memory
        discovery = prev.discover_engines()
        self.assertEqual(len(discovery), 8)
        self.assertEqual(len(mm.get_loaded_engines()), 0)
        by_id = {d["engine_id"]: d for d in discovery}
        self.assertTrue(by_id["voxcpm2"]["supports_khmer"])
        self.assertEqual(by_id["voxcpm2"]["khmer_fixed_speakers_count"], 0)  # Honest: Voice-Design, not fixed speaker table
        self.assertGreaterEqual(by_id["voxcpm2"]["khmer_voice_design_presets_count"], 33)  # 15M + 15F + 3 archetypes
        self.assertFalse(by_id["kokoro"]["supports_khmer"])
        self.assertEqual(by_id["kokoro"]["khmer_fixed_speakers_count"], 0)

        # Verify all 15 named Khmer Male & 15 named Khmer Female + archetypes exist in catalog
        km_male = prev.list_catalog_voices(language="Khmer", gender="Male")
        km_female = prev.list_catalog_voices(language="Khmer", gender="Female")
        km_all = prev.list_catalog_voices(language="Khmer")
        self.assertGreaterEqual(len(km_male), 16)  # 15 named males + Young Boy
        self.assertGreaterEqual(len(km_female), 16)  # 15 named females + Young Girl
        self.assertGreaterEqual(len(km_all), 33)
        names = {c.name for c in km_all}
        for expected_prefix in ("Sokha", "Dara", "Piseth", "Chenda", "Sreymom", "Sophea", "Chansophal", "Koma", "Bormey", "Touk"):
            self.assertTrue(any(n.startswith(expected_prefix) for n in names), f"Missing Khmer character: {expected_prefix}")

        # Verify Age Style & Narration Style filters work
        elderly = prev.list_catalog_voices(language="Khmer", age_style="Elderly")
        self.assertGreaterEqual(len(elderly), 2)
        news = prev.list_catalog_voices(language="Khmer", narration_style="News Presenter")
        self.assertGreaterEqual(len(news), 2)

        # 2. Voice previews use exact requested voice IDs + 4-voice side-by-side comparison + cache
        stub = self._make_recording_stub_engine(recorded)
        mm._engines[EngineId.VOXCPM2.value] = stub
        four_ids = ["voxcpm2_km_sokha", "voxcpm2_km_dara", "voxcpm2_km_piseth", "voxcpm2_km_sreymom"]
        four_cards = [prev.get_card(vid) for vid in four_ids]
        self.assertTrue(all(c is not None for c in four_cards))

        cmp_res = prev.compare_voices(four_cards, text="សួស្តីកម្ពុជា!", language="Khmer")
        self.assertEqual(len(cmp_res), 4)
        self.assertTrue(all(r["success"] for r in cmp_res))
        self.assertEqual([r["voice_id"] for r in cmp_res], four_ids)

        # Re-running same preview hits disk cache immediately
        hit_res = prev.generate_preview(four_cards[0], text="សួស្តីកម្ពុជា!", language="Khmer", use_cache=True)
        self.assertTrue(hit_res.success)
        self.assertTrue(hit_res.metadata.get("cache_hit"))
        self.assertEqual(hit_res.metadata.get("voice_id"), "voxcpm2_km_sokha")

        # 3. Invalid voice IDs MUST NOT silently fall back to random voices!
        self.assertFalse(prev.is_valid_voice_id("fake_nonexistent_voice_999", "voxcpm2"))
        bad_req = GenerationRequest(
            text="សួស្តី!",
            engine_id="voxcpm2",
            language="Khmer",
            voice_id="fake_nonexistent_voice_999",
            output_path=str(self.base / "bad.wav"),
        )
        bad_res = stub.synthesize(bad_req)
        self.assertFalse(bad_res.success)
        self.assertIn("Invalid or unknown voice ID", bad_res.error_message)

        # CharacterNarrationService.validate_assignments also strictly rejects invalid voice IDs!
        narr = CharacterNarrationService(mm, vlib)
        blks = narr.parse_script("សួស្តីកម្ពុជា!", NarrationMode.SINGLE_VOICE.value)
        ok_bad, errs_bad, _ = narr.validate_assignments(
            blks,
            {},
            mode=NarrationMode.SINGLE_VOICE.value,
            single_voice_id="fake_nonexistent_voice_999",
            single_engine_id="voxcpm2",
            voice_validator=prev.is_valid_voice_id,
        )
        self.assertFalse(ok_bad)
        self.assertTrue(any("Invalid" in e for e in errs_bad))

    def test_18_redesigned_5step_ui_collapsible_panels_and_resolutions(self) -> None:
        """Verify redesigned commercial UI: 5-step workflow, collapsible panels, Khmer categories, and 1920/1600/1366 fit."""
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from app.ui.app_context import AppContext
        from app.ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        qss_path = ROOT / "app" / "ui" / "theme.qss"
        self.assertTrue(qss_path.exists())
        app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

        ctx = AppContext(self.settings)
        win = MainWindow(ctx)
        win.show()
        app.processEvents()

        tts = win.page_tts
        lib = win.page_library

        # 1. Verify 5-Step Workflow Stepper & Clean Layout
        self.assertEqual(len(tts._step_buttons), 5)
        for step_idx in range(1, 6):
            tts._set_active_step(step_idx)
            self.assertEqual(tts._current_step, step_idx)

        # 2. Verify Collapsible Panels (Main Sidebar, Left Voices, Right Settings, Waveform, Progress Details, Audition)
        self.assertTrue(win.sidebar.isVisibleTo(win))
        win.btn_toggle_sidebar.click()
        app.processEvents()
        self.assertFalse(win.sidebar.isVisibleTo(win))
        win.btn_toggle_sidebar.click()
        app.processEvents()
        self.assertTrue(win.sidebar.isVisibleTo(win))

        tts.btn_toggle_left.click()
        app.processEvents()
        self.assertFalse(tts.left_panel.isVisibleTo(tts))
        tts.btn_toggle_left.click()
        app.processEvents()
        self.assertTrue(tts.left_panel.isVisibleTo(tts))

        tts.btn_toggle_right.click()
        app.processEvents()
        self.assertFalse(tts.right_panel.isVisibleTo(tts))
        tts.btn_toggle_right.click()
        app.processEvents()
        self.assertTrue(tts.right_panel.isVisibleTo(tts))

        # Collapsible Waveform & Progress Details
        self.assertTrue(tts.player.waveform.isVisibleTo(tts.player))
        tts.player.btn_toggle_wave.click()
        app.processEvents()
        self.assertFalse(tts.player.waveform.isVisibleTo(tts.player))
        tts.player.btn_toggle_wave.click()
        app.processEvents()
        self.assertTrue(tts.player.waveform.isVisibleTo(tts.player))

        self.assertFalse(tts.render_monitor.details_widget.isVisibleTo(tts.render_monitor))
        tts.render_monitor.btn_details.click()
        app.processEvents()
        self.assertTrue(tts.render_monitor.details_widget.isVisibleTo(tts.render_monitor))

        # 3. Script Editor Zoom & Live Khmer Stats
        init_zoom = tts._script_font_px
        tts._adjust_editor_zoom(2)
        self.assertEqual(tts._script_font_px, init_zoom + 2)
        tts.txt_input.setPlainText("សួស្តីកម្ពុជា! នេះជាការសាកល្បងអត្ថបទខ្មែរ។\n\nកថាខណ្ឌទីពីរ។")
        app.processEvents()
        self.assertIn("2 paragraphs", tts.lbl_stats.text())
        self.assertIn("Khmer", tts.lbl_detected.text())

        # 4. Recently Used Voices + All 13 Khmer Categories + Available-Only Default
        win.ctx.voice_preview.record_recent_voice("voxcpm2_km_sokha")
        win.ctx.voice_preview.record_recent_voice("voxcpm2_km_sreymom")
        recent = win.ctx.voice_preview.list_recent_voices()
        self.assertGreaterEqual(len(recent), 2)
        self.assertEqual(recent[0].voice_id, "voxcpm2_km_sreymom")
        self.assertEqual(recent[1].voice_id, "voxcpm2_km_sokha")

        self.assertTrue(lib.chk_avail_only.isChecked())
        # Honest availability: in empty temp sandbox (no model weights installed), Available Only shows 0 fake voices
        self.assertEqual(len(lib._cards), 0)
        # Once VoxCPM2 local weights + runtime exist (as on installed workstation), all 13 Khmer categories show genuine ready voices
        v_eng = win.ctx.model_manager.get_engine(EngineId.VOXCPM2.value)
        v_eng.local_model_path.mkdir(parents=True, exist_ok=True)
        (v_eng.local_model_path / "config.json").write_text("{}", encoding="utf-8")
        v_eng.runtime_package_available = lambda: True
        expected_cats = [
            "Male Narrator",
            "Female Narrator",
            "Young Male",
            "Young Female",
            "Mature Male",
            "Mature Female",
            "Documentary",
            "News Presenter",
            "Professional",
            "Friendly",
            "Conversational",
            "Storytelling",
            "Cartoon / Character",
        ]
        for cat in expected_cats:
            matched = win.ctx.voice_preview.list_catalog_voices(language="Khmer", category=cat, available_only=True)
            self.assertGreaterEqual(len(matched), 1, f"Khmer category '{cat}' returned 0 available voices")
        lib.cmb_category.setCurrentText("Documentary")
        app.processEvents()
        self.assertGreaterEqual(len(lib._cards), 1)
        lib.btn_toggle_audition.click()
        app.processEvents()
        self.assertFalse(lib.right_scroll.isVisibleTo(lib))
        lib.btn_toggle_audition.click()
        app.processEvents()

        # 5. Responsive Desktop Resolutions: 1920x1080, 1600x900, 1366x768 + Switch All Pages
        for w, h in ((1920, 1080), (1600, 900), (1366, 768)):
            win.resize(w, h)
            app.processEvents()
            for nav_row in range(win.nav_list.count()):
                win.nav_list.setCurrentRow(nav_row)
                app.processEvents()
            min_hint = win.minimumSizeHint()
            self.assertLessEqual(
                min_hint.width(),
                1366,
                f"Window minimumSizeHint width {min_hint.width()} exceeds 1366px at {w}x{h}!",
            )
            self.assertLessEqual(
                min_hint.height(),
                768,
                f"Window minimumSizeHint height {min_hint.height()} exceeds 768px at {w}x{h}!",
            )

        # Clean teardown of background timers & worker threads
        tts.render_monitor.stop_polling()
        win.page_dashboard.stop_polling() if hasattr(win.page_dashboard, "stop_polling") else None
        win.ctx.render_queue.shutdown()
        win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
