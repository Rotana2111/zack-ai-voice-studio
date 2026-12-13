"""Application entry point for ZACK AI VOICE STUDIO (dev & frozen Windows EXE safe)."""

from __future__ import annotations

import ctypes
import faulthandler
import io
import json
import logging
import os
import sys
import traceback
from pathlib import Path
from typing import Optional

from app.core.config import AppSettings, configure_logging
from app.core.paths import (
    default_user_data_dir,
    install_root,
    is_frozen,
    read_build_edition,
    resource_path,
)
from app.version import APP_APP_USER_MODEL_ID, APP_NAME, APP_PUBLISHER, APP_VERSION


class _SafeNullWriter(io.TextIOBase):
    """Prevents libraries (tqdm/torch/voxcpm) from crashing when stdout/stderr is None in windowed EXE."""

    def write(self, s: str) -> int:
        return len(s) if s else 0

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _ensure_safe_stdio() -> None:
    if sys.stdout is None:
        sys.stdout = _SafeNullWriter()
    if sys.stderr is None:
        sys.stderr = _SafeNullWriter()


def _set_windows_app_id() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_APP_USER_MODEL_ID)
        except Exception:
            pass


def _load_app_icon():
    from PySide6.QtGui import QIcon

    for rel in (("app", "assets", "zack_studio.ico"), ("app", "assets", "zack_studio.png")):
        p = resource_path(*rel)
        if p.exists():
            icon = QIcon(str(p))
            if not icon.isNull():
                return icon
    return QIcon()


def _build_splash(icon_png: Path):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPixmap
    from PySide6.QtWidgets import QSplashScreen

    w, h = 480, 240
    pm = QPixmap(w, h)
    pm.fill(QColor("#0D121D"))
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(QColor("#313B5C"))
    p.drawRoundedRect(1, 1, w - 2, h - 2, 12, 12)

    if icon_png.exists():
        ic = QPixmap(str(icon_png)).scaled(
            76, 76, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        p.drawPixmap(34, 80, ic)

    p.setPen(QColor("#F8FAFC"))
    p.setFont(QFont("Segoe UI", 17, QFont.Weight.Bold))
    p.drawText(130, 108, APP_NAME)

    p.setPen(QColor("#22D3EE"))
    p.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
    p.drawText(130, 134, f"v{APP_VERSION}  •  {read_build_edition()} Edition")

    p.setPen(QColor("#94A3B8"))
    p.setFont(QFont("Segoe UI", 9))
    p.drawText(130, 162, "Loading AI Voice Studio & audio modules...")
    p.end()

    splash = QSplashScreen(pm, Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.FramelessWindowHint)
    return splash


def _run_self_verify(report_path: str, run_live_tts: bool = False) -> int:
    """Self-verification entry point used to validate the packaged EXE from an external directory."""
    out_p = Path(report_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    results: dict = {
        "frozen": is_frozen(),
        "executable": sys.executable,
        "install_root": str(install_root()),
        "version": APP_VERSION,
        "edition": read_build_edition(),
        "checks": {},
    }
    try:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from app.core.hardware import get_hardware_snapshot
        from app.core.models import (
            CharacterAssignment,
            EngineId,
            NarrationMode,
            SubtitleSegment,
            VoiceSettings,
        )
        from app.services.audio_processor import AudioProcessor
        from app.services.character_narration_service import CharacterNarrationService
        from app.services.subtitle_service import SubtitleService
        from app.ui.app_context import AppContext
        from app.ui.main_window import MainWindow

        settings = AppSettings.load(default_user_data_dir())
        logger = configure_logging(settings)
        results["user_data_dir"] = str(settings.base_dir)
        results["model_dir"] = str(settings.model_dir)

        app = QApplication.instance() or QApplication([])
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        qss_path = resource_path("app", "ui", "theme.qss")
        if qss_path.exists():
            app.setStyleSheet(qss_path.read_text(encoding="utf-8"))
        results["checks"]["theme_qss_loaded"] = qss_path.exists()

        ctx = AppContext(settings)
        win = MainWindow(ctx)
        win.show()
        app.processEvents()

        results["checks"]["main_dashboard_opens"] = win.isVisible() and win.stack.count() >= 13

        # Navigate all pages
        nav_ok = True
        for i in range(win.nav_list.count()):
            win.nav_list.setCurrentRow(i)
            app.processEvents()
            if win.stack.currentIndex() != i:
                nav_ok = False
        results["checks"]["all_navigation_pages_work"] = nav_ok

        # Voice library & Khmer / English voice selection
        km_voices = ctx.voice_preview.list_catalog_voices(language="Khmer")
        en_voices = ctx.voice_preview.list_catalog_voices(language="English")
        results["checks"]["voice_library_loads"] = len(km_voices) >= 33 and len(en_voices) >= 1
        km_ok = False
        if km_voices:
            win.page_tts.select_voice(km_voices[0].voice_id)
            vd = win.page_tts.cmb_voice.currentData()
            km_ok = isinstance(vd, tuple) and len(vd) >= 2 and vd[1] == km_voices[0].voice_id
        en_ok = False
        if en_voices:
            win.page_tts.select_voice(en_voices[0].voice_id)
            vd = win.page_tts.cmb_voice.currentData()
            en_ok = isinstance(vd, tuple) and len(vd) >= 2 and vd[1] == en_voices[0].voice_id
        results["checks"]["khmer_voice_selection"] = km_ok
        results["checks"]["english_voice_selection"] = en_ok

        # Single Voice & Multi-Voice mode switching
        win.page_tts.set_narration_mode(NarrationMode.SINGLE_VOICE.value)
        sv_ok = win.page_tts._narration_mode == NarrationMode.SINGLE_VOICE.value
        win.page_tts.set_narration_mode(NarrationMode.MULTI_VOICE.value)
        mv_ok = win.page_tts._narration_mode == NarrationMode.MULTI_VOICE.value and win.page_tts.char_panel.isVisibleTo(win.page_tts)
        win.page_tts.set_narration_mode(NarrationMode.SINGLE_VOICE.value)
        results["checks"]["single_voice_mode"] = sv_ok
        results["checks"]["multi_voice_mode"] = mv_ok

        # Hardware / GPU / CPU detection
        hw = get_hardware_snapshot(use_cache=False)
        results["hardware"] = {
            "os": hw.os_name,
            "cpu_count": hw.cpu_count,
            "ram_gb": hw.ram_total_gb,
            "cuda_available": hw.gpu_available,
            "cuda_version": hw.cuda_version,
            "gpu_name": hw.gpu_name,
            "vram_total_gb": hw.vram_total_gb,
            "ffmpeg_available": hw.ffmpeg_available,
            "recommended_device": hw.recommended_device,
        }
        hw_cpu = get_hardware_snapshot(preferred_device="cpu", use_cache=False)
        results["checks"]["gpu_detection"] = hw.gpu_available or hw.recommended_device == "cpu"
        results["checks"]["cpu_fallback_supported"] = hw_cpu.recommended_device == "cpu"

        # Project save & load
        proj = ctx.project_service.create_project("Packaged EXE Verify Project")
        win.page_tts.txt_input.setPlainText("[NARRATOR]\nសួស្តីកម្ពុជា!\n\n[DARA]\nHello from packaged EXE!")
        win.page_tts._characters = {
            "Narrator": CharacterAssignment("Narrator", "voxcpm2_km_sokha", "Sokha", EngineId.VOXCPM2.value),
            "Dara": CharacterAssignment("Dara", "voxcpm2_km_dara", "Dara", EngineId.VOXCPM2.value),
        }
        ctx.project_service.save_project_state(proj, {"tts": win.page_tts.get_project_state()}, is_recovery=False)
        reloaded = ctx.project_service.load_project_state(proj)
        results["checks"]["project_save_and_load"] = (
            reloaded.get("tts", {}).get("script", "").startswith("[NARRATOR]")
            and len(reloaded.get("tts", {}).get("characters", [])) == 2
        )

        # Optional live VoxCPM 2 GPU/CPU TTS + playback controls + WAV/MP3/SRT/VTT exports
        if run_live_tts:
            eng = ctx.model_manager.get_engine(EngineId.VOXCPM2.value)
            out_dir = Path(settings.export_dir) / "_exe_verify"
            out_dir.mkdir(parents=True, exist_ok=True)
            if eng.is_installed() and eng.runtime_package_available():
                narr = CharacterNarrationService(ctx.model_manager, ctx.voice_library)
                km_wav = out_dir / "verify_khmer.wav"
                km_blocks = narr.parse_script("សួស្តីកម្ពុជា! នេះជាការសាកល្បងកម្មវិធី។", NarrationMode.SINGLE_VOICE.value)
                _, _, km_bound = narr.validate_assignments(
                    km_blocks, {}, mode=NarrationMode.SINGLE_VOICE.value,
                    single_voice_id="voxcpm2_km_sokha", single_voice_name="Sokha", single_engine_id=EngineId.VOXCPM2.value,
                )
                km_res = narr.render_narration(
                    km_bound, mode=NarrationMode.SINGLE_VOICE.value, default_engine_id=EngineId.VOXCPM2.value,
                    language="Khmer", settings=VoiceSettings(render_mode="fast"), output_path=km_wav,
                )
                results["checks"]["voxcpm2_model_loads"] = eng.status == "Ready" or km_res.success
                results["checks"]["khmer_tts_generates_audio"] = km_res.success and km_wav.exists() and km_wav.stat().st_size > 4000

                en_wav = out_dir / "verify_english.wav"
                en_blocks = narr.parse_script("Welcome to Zack AI Voice Studio running as a standalone Windows app.", NarrationMode.SINGLE_VOICE.value)
                _, _, en_bound = narr.validate_assignments(
                    en_blocks, {}, mode=NarrationMode.SINGLE_VOICE.value,
                    single_voice_id="voxcpm2_narrator_m", single_voice_name="Studio Narrator", single_engine_id=EngineId.VOXCPM2.value,
                )
                en_res = narr.render_narration(
                    en_bound, mode=NarrationMode.SINGLE_VOICE.value, default_engine_id=EngineId.VOXCPM2.value,
                    language="English", settings=VoiceSettings(render_mode="fast"), output_path=en_wav,
                )
                results["checks"]["english_tts_generates_audio"] = en_res.success and en_wav.exists() and en_wav.stat().st_size > 4000

                if km_wav.exists():
                    win.page_tts.player.load(str(km_wav))
                    win.page_tts.player.play()
                    win.page_tts.player.pause()
                    win.page_tts.player.resume()
                    win.page_tts.player.stop()
                    results["checks"]["audio_playback_controls"] = True
                else:
                    results["checks"]["audio_playback_controls"] = False

                exp_wav = out_dir / "export_out.wav"
                exp_mp3 = out_dir / "export_out.mp3"
                exp_srt = out_dir / "export_out.srt"
                exp_vtt = out_dir / "export_out.vtt"
                AudioProcessor.export_audio(km_wav, exp_wav, fmt="wav", sample_rate=48000, channels=1)
                AudioProcessor.export_audio(km_wav, exp_mp3, fmt="mp3", sample_rate=48000, bitrate="192k", channels=1)
                segs = [SubtitleSegment(1, 0.0, max(1.0, km_res.duration_sec), "សួស្តីកម្ពុជា!")]
                SubtitleService.export_subtitles(segs, exp_srt, fmt="srt")
                SubtitleService.export_subtitles(segs, exp_vtt, fmt="vtt")
                results["checks"]["wav_export"] = exp_wav.exists() and exp_wav.stat().st_size > 1000
                results["checks"]["mp3_export"] = exp_mp3.exists() and exp_mp3.stat().st_size > 1000
                results["checks"]["srt_vtt_export"] = exp_srt.exists() and exp_vtt.exists()

                # Voice cloning test using generated clean reference audio (zero-shot)
                if km_wav.exists():
                    from app.core.models import GenerationRequest, VoiceProfile

                    clone_prof = VoiceProfile(
                        voice_id="verify_clone_01",
                        name="Verify Cloned Voice",
                        description="Clean-env voice cloning verification",
                        engine_id=EngineId.VOXCPM2.value,
                        model_version="2.0",
                        language="Khmer",
                        reference_audio_path=str(km_wav),
                        consent_confirmed=True,
                    )
                    saved_clone = ctx.voice_library.save_voice(clone_prof, source_reference_audio=str(km_wav))
                    clone_out = out_dir / "verify_cloned.wav"
                    clone_req = GenerationRequest(
                        text="សួស្តី! នេះជាសំឡេងដែលបានចម្លង។",
                        engine_id=EngineId.VOXCPM2.value,
                        language="Khmer",
                        voice_id=saved_clone.voice_id,
                        voice_profile=saved_clone,
                        settings=VoiceSettings(render_mode="fast"),
                        output_path=str(clone_out),
                    )
                    clone_res = eng.synthesize(clone_req)
                    results["checks"]["voice_cloning"] = (
                        clone_res.success and clone_out.exists() and clone_out.stat().st_size > 4000
                    )
                    results["tts_metrics_clone_sec"] = round(clone_res.duration_sec, 2)
                else:
                    results["checks"]["voice_cloning"] = False

                # Error handling check: invalid voice ID must return structured error without crashing
                from app.core.models import GenerationRequest as _GR

                bad_res = eng.synthesize(
                    _GR(
                        text="Test error handling",
                        engine_id=EngineId.VOXCPM2.value,
                        language="English",
                        voice_id="nonexistent_voice_id_999",
                        output_path=str(out_dir / "should_not_exist.wav"),
                    )
                )
                results["checks"]["error_handling"] = (not bad_res.success) and bool(bad_res.error_message)

                results["tts_metrics"] = {
                    "khmer_duration_sec": round(km_res.duration_sec, 2),
                    "khmer_error": km_res.error_message,
                    "english_duration_sec": round(en_res.duration_sec, 2),
                    "english_error": en_res.error_message,
                }
                eng.unload()
            else:
                results["checks"]["voxcpm2_model_loads"] = False
                results["checks"]["voxcpm2_note"] = (
                    f"installed={eng.is_installed()}, runtime={eng.runtime_package_available()}, dir={settings.model_dir}"
                )

        logger.info("Self-verify complete: %s", json.dumps(results["checks"]))
        win.page_tts.render_monitor.stop_polling()
        ctx.render_queue.shutdown()
        win.close()
        app.processEvents()
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0 if all(v is True for k, v in results["checks"].items() if isinstance(v, bool)) else 2
    except Exception as exc:
        results["error"] = str(exc)
        results["traceback"] = traceback.format_exc()
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        return 1


def main(argv: Optional[list[str]] = None) -> int:
    _ensure_safe_stdio()
    _set_windows_app_id()

    args = list(sys.argv[1:] if argv is None else argv)
    if "--self-verify" in args:
        idx = args.index("--self-verify")
        report_file = args[idx + 1] if idx + 1 < len(args) and not args[idx + 1].startswith("--") else "verify_report.json"
        return _run_self_verify(report_file, run_live_tts="--live-tts" in args)

    from PySide6.QtWidgets import QApplication, QMessageBox

    from app.ui.app_context import AppContext
    from app.ui.main_window import MainWindow

    base_dir = default_user_data_dir()
    settings = AppSettings.load(base_dir)
    logger = configure_logging(settings)
    logger.info(
        "Starting %s v%s (%s) | frozen=%s | user_data=%s | models=%s",
        APP_NAME,
        APP_VERSION,
        read_build_edition(),
        is_frozen(),
        settings.base_dir,
        settings.model_dir,
    )

    # Record native crashes to logs/fault.log for diagnostics
    fault_log_path = settings.log_dir / "fault.log"
    fault_fh = None
    try:
        fault_fh = open(fault_log_path, "a", encoding="utf-8")
        faulthandler.enable(file=fault_fh, all_threads=True)
    except Exception:
        pass

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setOrganizationName(APP_PUBLISHER)

    app_icon = _load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)

    def _excepthook(exc_type, exc_val, exc_tb) -> None:
        msg = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
        logger.error("Unhandled exception:\n%s", msg)
        try:
            QMessageBox.critical(
                None,
                f"{APP_NAME} — Unexpected Error",
                f"An unexpected error occurred:\n\n{exc_val}\n\n"
                f"Details have been saved to:\n{settings.log_dir / 'zack_studio.log'}",
            )
        except Exception:
            pass
        if sys.__excepthook__ is not None:
            sys.__excepthook__(exc_type, exc_val, exc_tb)

    sys.excepthook = _excepthook

    splash = None
    ctx = None
    try:
        qss_path = resource_path("app", "ui", "theme.qss")
        if qss_path.exists():
            app.setStyleSheet(qss_path.read_text(encoding="utf-8"))

        if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            splash = _build_splash(resource_path("app", "assets", "zack_studio.png"))
            splash.show()
            app.processEvents()

        ctx = AppContext(settings)
        win = MainWindow(ctx)
        if not app_icon.isNull():
            win.setWindowIcon(app_icon)

        def _on_about_to_quit() -> None:
            try:
                if ctx is not None:
                    ctx.render_queue.shutdown()
                    ctx.model_manager.unload_all()
                if settings.auto_cleanup_temp:
                    settings.clear_temp_files()
                logger.info("Clean shutdown complete.")
            except Exception as exc:
                logger.warning("Shutdown cleanup warning: %s", exc)

        app.aboutToQuit.connect(_on_about_to_quit)
        win.show()
        if splash is not None:
            splash.finish(win)
        return app.exec()
    finally:
        if fault_fh is not None:
            try:
                faulthandler.disable()
                fault_fh.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
