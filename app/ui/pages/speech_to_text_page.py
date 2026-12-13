"""Speech-to-Text (STT) Studio: multilingual transcription, VAD overlap chunking, speakers, timestamps, export."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models import SUPPORTED_LANGUAGES, SubtitleSegment
from app.services.stt_service import STTService, TranscriptionResult
from app.services.subtitle_service import SubtitleService
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class SpeechToTextPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self._media_path: str = ""
        self._segments: List[SubtitleSegment] = []
        self._detected_language: str = "English"
        self._active_worker: Optional[TaskWorker] = None
        self._build_ui()
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("stt_title")))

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
        self.lbl_file.setText(f"Loaded: {p.name}")
        if p.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
            self.player.load(p)
        self.ctx.statusMessage.emit(f"STT loaded media: {p.name}")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("stt_title"))
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_file = QLabel("Drop MP3 / WAV / M4A / FLAC / MP4 / MKV / MOV here")
        self.lbl_file.setObjectName("MutedText")
        btn_open = QPushButton("Import Audio / Video")
        btn_open.clicked.connect(self._browse_media)
        self.btn_transcribe = QPushButton("Start Transcription")
        self.btn_transcribe.setObjectName("PrimaryButton")
        self.btn_transcribe.clicked.connect(self._start_transcription)
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_transcription)

        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_file)
        hdr.addStretch()
        hdr.addWidget(btn_open)
        hdr.addWidget(self.btn_transcribe)
        hdr.addWidget(self.btn_cancel)
        root.addLayout(hdr)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Search/Replace + Editable Transcript Table
        left_card = QFrame()
        left_card.setObjectName("Card")
        l_lay = QVBoxLayout(left_card)

        tools = QHBoxLayout()
        self.edt_find = QLineEdit()
        self.edt_find.setPlaceholderText("Find word or phrase...")
        self.edt_replace = QLineEdit()
        self.edt_replace.setPlaceholderText("Replace with...")
        btn_rep = QPushButton("Replace All")
        btn_rep.clicked.connect(self._replace_all)
        self.lbl_meta = QLabel("Language: - | Speakers: 0 | Segments: 0")
        self.lbl_meta.setObjectName("Badge")
        tools.addWidget(self.edt_find)
        tools.addWidget(self.edt_replace)
        tools.addWidget(btn_rep)
        tools.addWidget(self.lbl_meta)
        l_lay.addLayout(tools)

        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["#", "Speaker", "Start (s)", "End (s)", "Transcript (Editable)"])
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.itemChanged.connect(self._on_cell_edited)
        self.tbl.cellDoubleClicked.connect(self._play_row)
        l_lay.addWidget(self.tbl, 1)
        splitter.addWidget(left_card)

        # Right: Recognition Settings & Export
        right_card = QFrame()
        right_card.setObjectName("Card")
        r_lay = QFormLayout(right_card)

        self.cmb_model = QComboBox()
        self.cmb_model.addItems(["tiny", "base", "small", "medium", "large-v3"])
        self.cmb_model.setCurrentText(self.ctx.settings.stt_model_size)

        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(["Auto"] + SUPPORTED_LANGUAGES)

        self.chk_vad = QCheckBox("VAD + Overlapping Chunks (Long Recordings)")
        self.chk_vad.setChecked(True)
        self.chk_preproc = QCheckBox("Preprocess Audio (Noise Gate & Normalize)")
        self.chk_preproc.setChecked(True)
        self.chk_speakers = QCheckBox("Identify Multiple Speakers")
        self.chk_speakers.setChecked(True)
        self.chk_words = QCheckBox("Word-Level Timestamps")
        self.chk_words.setChecked(True)

        r_lay.addRow("Whisper Model:", self.cmb_model)
        r_lay.addRow("Language:", self.cmb_lang)
        r_lay.addRow(self.chk_vad)
        r_lay.addRow(self.chk_preproc)
        r_lay.addRow(self.chk_speakers)
        r_lay.addRow(self.chk_words)

        self.cmb_export_fmt = QComboBox()
        self.cmb_export_fmt.addItems(["txt", "srt", "vtt", "docx", "json"])
        btn_export = QPushButton("Export Transcript")
        btn_export.setObjectName("PrimaryButton")
        btn_export.clicked.connect(self._export_transcript)

        btn_to_subs = QPushButton("→ Open in Subtitle Studio")
        btn_to_subs.clicked.connect(self._send_to_subtitles)
        btn_to_trans = QPushButton("→ Open in AI Voice Translator")
        btn_to_trans.setObjectName("AccentButton")
        btn_to_trans.clicked.connect(self._send_to_translator)

        r_lay.addRow("Export Format:", self.cmb_export_fmt)
        r_lay.addRow(btn_export)
        r_lay.addRow(btn_to_subs)
        r_lay.addRow(btn_to_trans)

        splitter.addWidget(right_card)
        splitter.setSizes([760, 340])
        root.addWidget(splitter, 1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.player = AudioPlayerBar()
        root.addWidget(self.player)

    def _browse_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Audio or Video File",
            "",
            "Media Files (*.mp3 *.wav *.m4a *.flac *.ogg *.mp4 *.mkv *.mov *.webm);;All Files (*)",
        )
        if path:
            self.load_media(path)

    def _start_transcription(self) -> None:
        if not self._media_path:
            QMessageBox.warning(self, "No Media", "Import an audio or video file first.")
            return
        self.btn_transcribe.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(5)

        worker = TaskWorker(
            self.ctx.stt_service.transcribe,
            self._media_path,
            language=self.cmb_lang.currentText(),
            model_size=self.cmb_model.currentText(),
            use_vad=self.chk_vad.isChecked(),
            preprocess_audio=self.chk_preproc.isChecked(),
            diarize_speakers=self.chk_speakers.isChecked(),
            word_timestamps=self.chk_words.isChecked(),
            pass_progress=True,
            pass_cancel=True,
        )
        self._active_worker = worker
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_done)
        worker.signals.error.connect(self._on_error)
        self.ctx.thread_pool.start(worker)

    def _cancel_transcription(self) -> None:
        if self._active_worker is not None:
            self._active_worker.cancel()
            self.ctx.statusMessage.emit("Cancelling transcription...")

    def _on_error(self, err: str) -> None:
        self.btn_transcribe.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setValue(0)
        QMessageBox.critical(self, "Transcription Error", err)

    def _on_done(self, res: TranscriptionResult) -> None:
        self.btn_transcribe.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        if not res.success:
            self.progress.setValue(0)
            QMessageBox.warning(self, "Transcription Failed", res.error_message)
            return
        self._segments = res.segments
        self._detected_language = res.detected_language
        self.lbl_meta.setText(
            f"Language: {res.detected_language} | Speakers: {len(res.speakers)} | Segments: {len(res.segments)} ({res.backend_used})"
        )
        self._populate_table()
        self.progress.setValue(100)
        self.ctx.statusMessage.emit(f"Transcribed {len(res.segments)} segments ({res.detected_language}).")

    def _populate_table(self) -> None:
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self._segments))
        for r, seg in enumerate(self._segments):
            it_i = QTableWidgetItem(str(seg.index))
            it_i.setFlags(it_i.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 0, it_i)
            self.tbl.setItem(r, 1, QTableWidgetItem(seg.speaker or "Speaker 1"))
            self.tbl.setItem(r, 2, QTableWidgetItem(f"{seg.start_sec:.3f}"))
            self.tbl.setItem(r, 3, QTableWidgetItem(f"{seg.end_sec:.3f}"))
            self.tbl.setItem(r, 4, QTableWidgetItem(seg.text))
        self.tbl.blockSignals(False)

    def _on_cell_edited(self, item: QTableWidgetItem) -> None:
        r, c = item.row(), item.column()
        if r < 0 or r >= len(self._segments):
            return
        seg = self._segments[r]
        try:
            if c == 1:
                seg.speaker = item.text().strip()
            elif c == 2:
                seg.start_sec = float(item.text())
            elif c == 3:
                seg.end_sec = float(item.text())
            elif c == 4:
                seg.text = item.text()
        except ValueError:
            pass

    def _play_row(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._segments):
            self.player.play_segment(self._segments[row].start_sec)

    def _replace_all(self) -> None:
        f = self.edt_find.text()
        if not f:
            return
        cnt = SubtitleService.search_and_replace(self._segments, f, self.edt_replace.text())
        self._populate_table()
        QMessageBox.information(self, "Search & Replace", f"Replaced {cnt} occurrence(s).")

    def _export_transcript(self) -> None:
        if not self._segments:
            QMessageBox.information(self, "No Transcript", "Transcribe a file first.")
            return
        fmt = self.cmb_export_fmt.currentText()
        out_dir = Path(self.ctx.current_project.root_path) / "transcripts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Transcript", str(out_dir / f"transcript.{fmt}"), f"*.{fmt}"
        )
        if not out_path:
            return
        try:
            STTService.export_transcript(self._segments, out_path, fmt=fmt)
            QMessageBox.information(self, "Exported", f"Transcript saved to:\n{out_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

    def _send_to_subtitles(self) -> None:
        if not self._segments:
            QMessageBox.information(self, "No Transcript", "Transcribe audio first.")
            return
        self.ctx.openSegmentsInSubtitles.emit(self._media_path, self._segments)

    def _send_to_translator(self) -> None:
        if self._media_path:
            self.ctx.openMediaInTranslator.emit(self._media_path)
