"""AI Voice Translator & Dubbing Studio: 10-step audio/video translation with speaker voice matching, BGM preservation, A/B preview."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models import SUPPORTED_LANGUAGES, SubtitleSegment, VoiceProfile
from app.services.audio_processor import AudioProcessor
from app.services.stt_service import STTService, TranscriptionResult
from app.services.translator_service import DubbingResult
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class VoiceTranslatorPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self._media_path: str = ""
        self._source_lang: str = "English"
        self._segments: List[SubtitleSegment] = []
        self._dub_result: Optional[DubbingResult] = None
        self._speaker_combos: Dict[str, QComboBox] = {}
        self._active_worker: Optional[TaskWorker] = None
        self._build_ui()

        self.ctx.voiceLibraryChanged.connect(self._refresh_speaker_voice_choices)
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("translator_title")))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            fp = Path(url.toLocalFile())
            if fp.suffix.lower() in STTService.SUPPORTED_EXTENSIONS:
                self.load_media(str(fp))
                break

    def load_media(self, file_path: str) -> None:
        p = Path(file_path)
        if not p.exists():
            return
        self._media_path = str(p)
        self.lbl_file.setText(f"Source: {p.name}")
        if p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
            self.player.load(p)
        self.ctx.statusMessage.emit(f"Translator loaded: {p.name}")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("translator_title"))
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_file = QLabel("Import audio or video to translate & dub")
        self.lbl_file.setObjectName("MutedText")
        btn_import = QPushButton("1. Import Audio / Video")
        btn_import.clicked.connect(self._browse_media)
        self.btn_transcribe = QPushButton("2. Detect & Transcribe")
        self.btn_transcribe.clicked.connect(self._step_transcribe)
        self.btn_translate = QPushButton("3. Translate Script")
        self.btn_translate.setObjectName("AccentButton")
        self.btn_translate.clicked.connect(self._step_translate)
        self.btn_dub = QPushButton("4. Generate Dubbed Audio / Video")
        self.btn_dub.setObjectName("PrimaryButton")
        self.btn_dub.clicked.connect(self._step_dub)

        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_file)
        hdr.addStretch()
        hdr.addWidget(btn_import)
        hdr.addWidget(self.btn_transcribe)
        hdr.addWidget(self.btn_translate)
        hdr.addWidget(self.btn_dub)
        root.addLayout(hdr)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Dialogue Alignment & Translation Table
        left_card = QFrame()
        left_card.setObjectName("Card")
        l_lay = QVBoxLayout(left_card)
        lbl_tbl = QLabel("Dialogue Timeline (Original vs Translated — Double-click to edit translation)")
        lbl_tbl.setObjectName("SectionTitle")
        l_lay.addWidget(lbl_tbl)

        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Speaker", "Start", "End", "Original Dialogue", "Translated Dialogue"])
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tbl.itemChanged.connect(self._on_cell_edited)
        l_lay.addWidget(self.tbl, 1)
        splitter.addWidget(left_card)

        # Right: Language, Speaker Voice Matching & BGM Settings
        right_card = QFrame()
        right_card.setObjectName("Card")
        r_lay = QVBoxLayout(right_card)

        form = QFormLayout()
        self.cmb_src_lang = QComboBox()
        self.cmb_src_lang.addItems(["Auto"] + SUPPORTED_LANGUAGES)
        self.cmb_tgt_lang = QComboBox()
        self.cmb_tgt_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_tgt_lang.setCurrentText("Khmer")

        self.cmb_engine = QComboBox()
        for eng in self.ctx.model_manager.list_engines():
            self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)

        self.chk_preserve_bgm = QCheckBox("Preserve Background Music & SFX")
        self.chk_preserve_bgm.setChecked(True)
        self.spn_bgm_vol = QDoubleSpinBox()
        self.spn_bgm_vol.setRange(0.0, 1.5)
        self.spn_bgm_vol.setSingleStep(0.05)
        self.spn_bgm_vol.setValue(0.75)

        self.chk_fit_timing = QCheckBox("Auto-Synchronize Speech Timing")
        self.chk_fit_timing.setChecked(True)
        self.spn_speed = QDoubleSpinBox()
        self.spn_speed.setRange(0.7, 1.5)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setValue(1.0)

        self.chk_remux_video = QCheckBox("Export Dubbed MP4 Video (Preserve Video Quality)")
        self.chk_remux_video.setChecked(True)

        form.addRow("Source Language:", self.cmb_src_lang)
        form.addRow("Target Language:", self.cmb_tgt_lang)
        form.addRow("TTS / Dubbing Engine:", self.cmb_engine)
        form.addRow(self.chk_preserve_bgm)
        form.addRow("BGM Mix Volume:", self.spn_bgm_vol)
        form.addRow(self.chk_fit_timing)
        form.addRow("Base Speech Timing:", self.spn_speed)
        form.addRow(self.chk_remux_video)
        r_lay.addLayout(form)

        lbl_spk = QLabel("Speaker Voice Matching (Authorized Voice Profiles)")
        lbl_spk.setObjectName("SectionTitle")
        r_lay.addWidget(lbl_spk)

        self.tbl_speakers = QTableWidget(0, 2)
        self.tbl_speakers.setHorizontalHeaderLabels(["Detected Speaker", "Assigned Voice Profile"])
        self.tbl_speakers.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl_speakers.setMaximumHeight(160)
        r_lay.addWidget(self.tbl_speakers)

        exp_row = QHBoxLayout()
        btn_exp_final = QPushButton("Export Final Audio")
        btn_exp_tracks = QPushButton("Export Separate Tracks")
        btn_exp_final.clicked.connect(self._export_final)
        btn_exp_tracks.clicked.connect(self._export_separate_tracks)
        exp_row.addWidget(btn_exp_final)
        exp_row.addWidget(btn_exp_tracks)
        r_lay.addLayout(exp_row)

        splitter.addWidget(right_card)
        splitter.setSizes([720, 380])
        root.addWidget(splitter, 1)

        # Progress + A/B Original vs Translated Preview Player
        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

        ab_bar = QHBoxLayout()
        ab_bar.addWidget(QLabel("Preview Track:"))
        self.btn_play_orig = QPushButton("Original Audio")
        self.btn_play_dub_only = QPushButton("Translated Dialogue Only")
        self.btn_play_mixed = QPushButton("Translated + BGM (Final)")
        self.btn_play_mixed.setObjectName("AccentButton")
        self.btn_play_orig.clicked.connect(lambda: self._switch_preview("orig"))
        self.btn_play_dub_only.clicked.connect(lambda: self._switch_preview("dialogue"))
        self.btn_play_mixed.clicked.connect(lambda: self._switch_preview("mixed"))
        for b in (self.btn_play_orig, self.btn_play_dub_only, self.btn_play_mixed):
            ab_bar.addWidget(b)
        ab_bar.addStretch()
        root.addLayout(ab_bar)

        self.player = AudioPlayerBar()
        root.addWidget(self.player)

    def _browse_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio or Video",
            "",
            "Media Files (*.mp3 *.wav *.m4a *.flac *.ogg *.mp4 *.mkv *.mov *.webm);;All Files (*)",
        )
        if path:
            self.load_media(path)

    def _step_transcribe(self) -> None:
        if not self._media_path:
            QMessageBox.warning(self, "No Media", "Import an audio or video file first.")
            return
        self.btn_transcribe.setEnabled(False)
        self.progress.setValue(5)
        worker = TaskWorker(
            self.ctx.stt_service.transcribe,
            self._media_path,
            language=self.cmb_src_lang.currentText(),
            model_size=self.ctx.settings.stt_model_size,
            use_vad=True,
            preprocess_audio=True,
            diarize_speakers=True,
            pass_progress=True,
        )
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_transcribed)
        worker.signals.error.connect(lambda e: (self.btn_transcribe.setEnabled(True), QMessageBox.critical(self, "STT Error", e)))
        self.ctx.thread_pool.start(worker)

    def _on_transcribed(self, res: TranscriptionResult) -> None:
        self.btn_transcribe.setEnabled(True)
        if not res.success:
            QMessageBox.warning(self, "Transcription Failed", res.error_message)
            return
        self._segments = res.segments
        self._source_lang = res.detected_language
        idx = self.cmb_src_lang.findText(res.detected_language)
        if idx >= 0:
            self.cmb_src_lang.setCurrentIndex(idx)
        self._populate_dialogue_table()
        self._populate_speaker_table(res.speakers or ["Speaker 1"])
        self.progress.setValue(100)
        self.ctx.statusMessage.emit(f"Detected {res.detected_language} with {len(res.speakers)} speaker(s).")

    def _populate_dialogue_table(self) -> None:
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self._segments))
        for r, seg in enumerate(self._segments):
            self.tbl.setItem(r, 0, QTableWidgetItem(seg.speaker or "Speaker 1"))
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{seg.start_sec:.2f}"))
            self.tbl.setItem(r, 2, QTableWidgetItem(f"{seg.end_sec:.2f}"))
            self.tbl.setItem(r, 3, QTableWidgetItem(seg.text))
            self.tbl.setItem(r, 4, QTableWidgetItem(seg.translated_text))
        self.tbl.blockSignals(False)

    def _populate_speaker_table(self, speakers: List[str]) -> None:
        self._speaker_combos.clear()
        self.tbl_speakers.setRowCount(len(speakers))
        voices = self.ctx.voice_library.list_voices()
        for r, spk in enumerate(speakers):
            it = QTableWidgetItem(spk)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl_speakers.setItem(r, 0, it)
            cmb = QComboBox()
            cmb.addItem("Default Engine Voice", "")
            for v in voices:
                cmb.addItem(f"{v.name} ({v.language})", v.voice_id)
            self.tbl_speakers.setCellWidget(r, 1, cmb)
            self._speaker_combos[spk] = cmb

    def _refresh_speaker_voice_choices(self) -> None:
        voices = self.ctx.voice_library.list_voices()
        for cmb in self._speaker_combos.values():
            cur = cmb.currentData()
            cmb.clear()
            cmb.addItem("Default Engine Voice", "")
            for v in voices:
                cmb.addItem(f"{v.name} ({v.language})", v.voice_id)
            idx = cmb.findData(cur)
            if idx >= 0:
                cmb.setCurrentIndex(idx)

    def _on_cell_edited(self, item: QTableWidgetItem) -> None:
        r, c = item.row(), item.column()
        if 0 <= r < len(self._segments):
            seg = self._segments[r]
            if c == 0:
                seg.speaker = item.text().strip()
            elif c == 3:
                seg.text = item.text()
            elif c == 4:
                seg.translated_text = item.text()

    def _step_translate(self) -> None:
        if not self._segments:
            QMessageBox.warning(self, "No Dialogue", "Transcribe the source audio/video first.")
            return
        src_lang = self.cmb_src_lang.currentText()
        if src_lang == "Auto":
            src_lang = self._source_lang
        tgt_lang = self.cmb_tgt_lang.currentText()
        texts = [s.text for s in self._segments]

        self.btn_translate.setEnabled(False)
        self.progress.setValue(10)
        worker = TaskWorker(
            self.ctx.translator_service.translate_texts,
            texts,
            src_lang,
            tgt_lang,
            pass_progress=True,
        )
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_translated)
        worker.signals.error.connect(lambda e: (self.btn_translate.setEnabled(True), QMessageBox.warning(self, "Translation Info", e)))
        self.ctx.thread_pool.start(worker)

    def _on_translated(self, translated_lines: List[str]) -> None:
        self.btn_translate.setEnabled(True)
        for seg, tr in zip(self._segments, translated_lines):
            seg.translated_text = tr
        self._populate_dialogue_table()
        self.progress.setValue(100)
        self.ctx.statusMessage.emit(f"Translated {len(translated_lines)} lines -> {self.cmb_tgt_lang.currentText()}.")

    def _step_dub(self) -> None:
        if not self._media_path or not self._segments:
            QMessageBox.warning(self, "Not Ready", "Import media and transcribe/translate dialogue first.")
            return
        speaker_map: Dict[str, Optional[VoiceProfile]] = {}
        for spk, cmb in self._speaker_combos.items():
            vid = cmb.currentData()
            speaker_map[spk] = self.ctx.voice_library.get_voice(vid) if vid else None

        out_dir = Path(self.ctx.current_project.root_path) / "translations" / f"dub_{uuid.uuid4().hex[:6]}"
        self.btn_dub.setEnabled(False)
        self.progress.setValue(5)

        worker = TaskWorker(
            self.ctx.translator_service.synthesize_dubbed_timeline,
            source_media_path=self._media_path,
            segments=self._segments,
            target_language=self.cmb_tgt_lang.currentText(),
            engine_id=self.cmb_engine.currentData(),
            speaker_voice_map=speaker_map,
            output_dir=out_dir,
            preserve_bgm=self.chk_preserve_bgm.isChecked(),
            bgm_volume=self.spn_bgm_vol.value(),
            fit_timing=self.chk_fit_timing.isChecked(),
            speed_scale=self.spn_speed.value(),
            export_video=self.chk_remux_video.isChecked(),
            pass_progress=True,
            pass_cancel=True,
        )
        self._active_worker = worker
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_dub_done)
        worker.signals.error.connect(lambda e: (self.btn_dub.setEnabled(True), QMessageBox.critical(self, "Dubbing Error", e)))
        self.ctx.thread_pool.start(worker)

    def _on_dub_done(self, res: DubbingResult) -> None:
        self.btn_dub.setEnabled(True)
        if not res.success:
            QMessageBox.warning(self, "Dubbing Failed", res.error_message)
            return
        self._dub_result = res
        self.player.load(res.final_mixed_audio_path)
        self.progress.setValue(100)
        msg = f"Dubbed audio ready:\n{res.final_mixed_audio_path}"
        if res.final_video_path:
            msg += f"\n\nDubbed MP4 video:\n{res.final_video_path}"
        QMessageBox.information(self, "Translation Complete", msg)

    def _switch_preview(self, mode: str) -> None:
        if mode == "orig" and self._media_path:
            if Path(self._media_path).suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
                self.player.load(self._media_path)
                self.player.play()
        elif self._dub_result:
            path = (
                self._dub_result.translated_dialogue_path
                if mode == "dialogue"
                else self._dub_result.final_mixed_audio_path
            )
            if path and Path(path).exists():
                self.player.load(path)
                self.player.play()

    def _export_final(self) -> None:
        if not self._dub_result or not self._dub_result.final_mixed_audio_path:
            QMessageBox.information(self, "No Result", "Generate dubbed audio first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self,
            "Export Translated Audio",
            str(Path(self.ctx.current_project.root_path) / "exports" / "translated_output.wav"),
            "WAV (*.wav);;MP3 (*.mp3);;FLAC (*.flac);;M4A (*.m4a);;OGG (*.ogg)",
        )
        if out:
            fmt = Path(out).suffix.lstrip(".") or "wav"
            AudioProcessor.export_audio(self._dub_result.final_mixed_audio_path, out, fmt=fmt)
            QMessageBox.information(self, "Exported", f"Saved translated audio:\n{out}")

    def _export_separate_tracks(self) -> None:
        if not self._dub_result:
            QMessageBox.information(self, "No Result", "Generate dubbed audio first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder for Separate Tracks", self.ctx.settings.export_dir)
        if not folder:
            return
        dst = Path(folder)
        if self._dub_result.translated_dialogue_path:
            AudioProcessor.export_audio(self._dub_result.translated_dialogue_path, dst / "translated_dialogue.wav", fmt="wav")
        if self._dub_result.bgm_track_path and Path(self._dub_result.bgm_track_path).exists():
            AudioProcessor.export_audio(self._dub_result.bgm_track_path, dst / "background_music_sfx.wav", fmt="wav")
        QMessageBox.information(self, "Tracks Exported", f"Exported separate audio tracks to:\n{folder}")
