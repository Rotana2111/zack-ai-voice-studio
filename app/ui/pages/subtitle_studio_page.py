"""Subtitle Studio: auto-generate (STT) or align, translate, shift timing, Khmer Unicode ASS styling, video preview & burn-in."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.models import SUPPORTED_LANGUAGES, SubtitleSegment, SubtitleStyle
from app.services.subtitle_service import SubtitleService
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class SubtitleStudioPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._audio_path: str = ""
        self._video_path: str = ""
        self._segments: List[SubtitleSegment] = []
        self._style = SubtitleStyle()
        self._video_player = None
        self._video_audio = None
        self._video_widget = None
        self._build_ui()
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("subtitles_title")))

    def load_audio_and_script(self, audio_path: str, script_text: str = "") -> None:
        p = Path(audio_path)
        self._audio_path = str(p)
        self.lbl_audio.setText(p.name)
        if p.suffix.lower() in (".mp4", ".mkv", ".mov", ".webm"):
            self._load_video(str(p))
        else:
            self.player.load(audio_path)
        if script_text:
            self.edt_script.setPlainText(script_text)

    def load_segments(self, media_path: str, segments: List[SubtitleSegment]) -> None:
        if media_path:
            self.load_audio_and_script(media_path)
        self._segments = list(segments)
        self._populate_table()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("subtitles_title"))
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_audio = QLabel("No media loaded")
        self.lbl_audio.setObjectName("MutedText")
        btn_load_audio = QPushButton("Load Audio / Video")
        btn_load_audio.clicked.connect(self._browse_media)
        btn_import_sub = QPushButton("Import SRT/VTT/ASS")
        btn_import_sub.clicked.connect(self._import_subtitles)
        btn_stt_sub = QPushButton("Auto-Generate (STT)")
        btn_stt_sub.setObjectName("AccentButton")
        btn_stt_sub.clicked.connect(self._generate_from_stt)
        btn_align = QPushButton("Align Script to Audio")
        btn_align.setObjectName("PrimaryButton")
        btn_align.clicked.connect(self._run_alignment)

        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_audio)
        hdr.addStretch()
        for b in (btn_load_audio, btn_import_sub, btn_stt_sub, btn_align):
            hdr.addWidget(b)
        root.addLayout(hdr)

        self.edt_script = QTextEdit()
        self.edt_script.setMaximumHeight(64)
        self.edt_script.setPlaceholderText("Optional script text for forced alignment (Khmer Unicode / English / Multilingual)...")
        root.addWidget(self.edt_script)

        # Toolbar: Find/Replace, Split/Merge, Shift Timing, Translate
        tools = QHBoxLayout()
        self.edt_find = QLineEdit()
        self.edt_find.setPlaceholderText("Find...")
        self.edt_replace = QLineEdit()
        self.edt_replace.setPlaceholderText("Replace...")
        btn_rep = QPushButton("Replace")
        btn_rep.clicked.connect(self._replace_all)
        btn_split = QPushButton("Split")
        btn_split.clicked.connect(self._split_selected)
        btn_merge = QPushButton("Merge")
        btn_merge.clicked.connect(self._merge_selected)

        self.spn_shift = QDoubleSpinBox()
        self.spn_shift.setRange(-300.0, 300.0)
        self.spn_shift.setSingleStep(0.1)
        self.spn_shift.setSuffix(" s")
        btn_shift = QPushButton("Shift Time")
        btn_shift.clicked.connect(self._shift_timing)

        self.cmb_tr_lang = QComboBox()
        self.cmb_tr_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_tr_lang.setCurrentText("Khmer")
        btn_tr = QPushButton("Translate Subs")
        btn_tr.clicked.connect(self._translate_subtitles)

        for w in (self.edt_find, self.edt_replace, btn_rep, btn_split, btn_merge, self.spn_shift, btn_shift, self.cmb_tr_lang, btn_tr):
            tools.addWidget(w)
        root.addLayout(tools)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Subtitle table
        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["#", "Start (s)", "End (s)", "Subtitle Text (Khmer / Unicode)"])
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tbl.itemChanged.connect(self._on_cell_edited)
        self.tbl.cellDoubleClicked.connect(self._play_row)
        self.tbl.currentCellChanged.connect(lambda r, _c, _pr, _pc: self._update_live_caption(r))
        splitter.addWidget(self.tbl)

        # Right: Style Customizer & Video Preview
        right_panel = QWidget()
        rp_lay = QVBoxLayout(right_panel)
        rp_lay.setContentsMargins(0, 0, 0, 0)

        # Video + Subtitle Live Preview Box
        vid_box = QGroupBox("Video & Live Subtitle Preview")
        v_lay = QVBoxLayout(vid_box)
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
            from PySide6.QtMultimediaWidgets import QVideoWidget

            self._video_widget = QVideoWidget()
            self._video_widget.setMinimumHeight(150)
            self._video_player = QMediaPlayer(self)
            self._video_audio = QAudioOutput(self)
            self._video_player.setAudioOutput(self._video_audio)
            self._video_player.setVideoOutput(self._video_widget)
            self._video_player.positionChanged.connect(self._on_video_pos)
            v_lay.addWidget(self._video_widget)
        except Exception:
            placeholder = QLabel("Video preview available when QtMultimedia is active.")
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v_lay.addWidget(placeholder)

        self.lbl_live_caption = QLabel("Subtitle preview appears here (សួស្តី កម្ពុជា!)")
        self.lbl_live_caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_live_caption.setWordWrap(True)
        self.lbl_live_caption.setStyleSheet("background-color: #05070B; padding: 8px; border-radius: 6px;")
        v_lay.addWidget(self.lbl_live_caption)

        v_ctrl = QHBoxLayout()
        btn_vplay = QPushButton("▶ Preview Video")
        btn_vstop = QPushButton("⏹ Stop Video")
        btn_burn = QPushButton("Burn Subtitles to MP4")
        btn_burn.setObjectName("AccentButton")
        btn_vplay.clicked.connect(self._play_video)
        btn_vstop.clicked.connect(self._stop_video)
        btn_burn.clicked.connect(self._burn_into_video)
        for b in (btn_vplay, btn_vstop, btn_burn):
            v_ctrl.addWidget(b)
        v_lay.addLayout(v_ctrl)
        rp_lay.addWidget(vid_box)

        # Style Settings Box (ASS / Burn-in)
        style_box = QGroupBox("Khmer & Subtitle Styling (ASS / Video Burn-in)")
        sf = QFormLayout(style_box)
        self.cmb_font = QComboBox()
        self.cmb_font.setEditable(True)
        self.cmb_font.addItems(["Khmer OS Siemreap", "Khmer OS Battambang", "Noto Sans Khmer", "Leelawadee UI", "Segoe UI", "Arial"])
        self.cmb_font.currentTextChanged.connect(self._sync_style)

        self.spn_fsize = QSpinBox()
        self.spn_fsize.setRange(12, 72)
        self.spn_fsize.setValue(24)
        self.spn_fsize.valueChanged.connect(self._sync_style)

        self.spn_outline = QDoubleSpinBox()
        self.spn_outline.setRange(0.0, 6.0)
        self.spn_outline.setSingleStep(0.5)
        self.spn_outline.setValue(2.0)
        self.spn_outline.valueChanged.connect(self._sync_style)

        self.cmb_pos = QComboBox()
        self.cmb_pos.addItems(["Bottom", "Middle", "Top"])
        self.cmb_pos.currentTextChanged.connect(self._sync_style)

        self.chk_bold = QCheckBox("Bold Text")
        self.chk_bold.toggled.connect(self._sync_style)

        color_row = QHBoxLayout()
        self.btn_color_primary = QPushButton("Text Color")
        self.btn_color_outline = QPushButton("Outline Color")
        self.btn_color_primary.clicked.connect(self._pick_primary_color)
        self.btn_color_outline.clicked.connect(self._pick_outline_color)
        color_row.addWidget(self.btn_color_primary)
        color_row.addWidget(self.btn_color_outline)

        sf.addRow("Font:", self.cmb_font)
        sf.addRow("Size:", self.spn_fsize)
        sf.addRow("Outline:", self.spn_outline)
        sf.addRow("Position:", self.cmb_pos)
        sf.addRow("Colors:", color_row)
        sf.addRow(self.chk_bold)
        rp_lay.addWidget(style_box)

        splitter.addWidget(right_panel)
        splitter.setSizes([660, 440])
        root.addWidget(splitter, 1)

        # Export bar
        exp = QHBoxLayout()
        btn_play_line = QPushButton("▶ Play Selected Line")
        btn_play_line.clicked.connect(self._play_selected)
        self.cmb_fmt = QComboBox()
        self.cmb_fmt.addItems(["srt", "vtt", "ass", "txt", "json"])
        btn_export = QPushButton("Export Subtitles")
        btn_export.setObjectName("PrimaryButton")
        btn_export.clicked.connect(self._export_subtitles)

        exp.addWidget(btn_play_line)
        exp.addStretch()
        exp.addWidget(QLabel("Export Format:"))
        exp.addWidget(self.cmb_fmt)
        exp.addWidget(btn_export)
        root.addLayout(exp)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

        self.player = AudioPlayerBar()
        root.addWidget(self.player)
        self._sync_style()

    def _sync_style(self) -> None:
        self._style.font_name = self.cmb_font.currentText()
        self._style.font_size = self.spn_fsize.value()
        self._style.outline_width = self.spn_outline.value()
        self._style.position = self.cmb_pos.currentText()
        self._style.bold = self.chk_bold.isChecked()
        f = QFont(self._style.font_name, min(22, max(12, int(self._style.font_size * 0.65))))
        f.setBold(self._style.bold)
        self.lbl_live_caption.setFont(f)
        self.lbl_live_caption.setStyleSheet(
            f"background-color: #05070B; color: {self._style.primary_color}; "
            f"border: 1px solid {self._style.outline_color}; padding: 8px; border-radius: 6px;"
        )

    def _pick_primary_color(self) -> None:
        c = QColorDialog.getColor(QColor(self._style.primary_color), self, "Subtitle Text Color")
        if c.isValid():
            self._style.primary_color = c.name()
            self._sync_style()

    def _pick_outline_color(self) -> None:
        c = QColorDialog.getColor(QColor(self._style.outline_color), self, "Subtitle Outline Color")
        if c.isValid():
            self._style.outline_color = c.name()
            self._sync_style()

    def _browse_media(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio or Video", "", "Media (*.wav *.mp3 *.flac *.m4a *.ogg *.mp4 *.mkv *.mov)"
        )
        if path:
            self.load_audio_and_script(path)

    def _load_video(self, path: str) -> None:
        self._video_path = path
        if self._video_player is not None:
            self._video_player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))

    def _play_video(self) -> None:
        if self._video_player is not None and self._video_path:
            self._video_player.play()
        elif self._audio_path:
            self.player.play()

    def _stop_video(self) -> None:
        if self._video_player is not None:
            self._video_player.stop()
        self.player.stop()

    def _on_video_pos(self, ms: int) -> None:
        sec = ms / 1000.0
        for seg in self._segments:
            if seg.start_sec <= sec <= seg.end_sec:
                self.lbl_live_caption.setText(seg.text)
                return
        self.lbl_live_caption.setText("")

    def _update_live_caption(self, row: int) -> None:
        if 0 <= row < len(self._segments):
            self.lbl_live_caption.setText(self._segments[row].text)

    def _generate_from_stt(self) -> None:
        if not self._audio_path:
            QMessageBox.warning(self, "No Media", "Load an audio or video file first.")
            return
        self.progress.setValue(10)
        worker = TaskWorker(
            self.ctx.stt_service.transcribe,
            self._audio_path,
            model_size=self.ctx.settings.stt_model_size,
            use_vad=True,
            diarize_speakers=False,
            pass_progress=True,
        )
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_stt_done)
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Subtitle STT Error", e))
        self.ctx.thread_pool.start(worker)

    def _on_stt_done(self, res) -> None:
        if not res.success:
            self.progress.setValue(0)
            QMessageBox.warning(self, "STT Failed", res.error_message)
            return
        self._segments = res.segments
        self._populate_table()
        self.progress.setValue(100)

    def _run_alignment(self) -> None:
        if not self._audio_path:
            QMessageBox.warning(self, "No Audio", "Load an audio or video file first.")
            return
        script = self.edt_script.toPlainText().strip()
        if not script:
            QMessageBox.warning(self, "No Script", "Enter spoken script text to align, or click 'Auto-Generate (STT)'.")
            return
        self.progress.setValue(25)
        worker = TaskWorker(SubtitleService.align_audio_with_text, self._audio_path, script)
        worker.signals.finished.connect(self._on_align_done)
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Alignment Error", e))
        self.ctx.thread_pool.start(worker)

    def _on_align_done(self, segs: List[SubtitleSegment]) -> None:
        self._segments = segs
        self._populate_table()
        self.progress.setValue(100)
        self.ctx.statusMessage.emit(f"Aligned {len(segs)} subtitle segments.")

    def _populate_table(self) -> None:
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(self._segments))
        for r, seg in enumerate(self._segments):
            it_idx = QTableWidgetItem(str(seg.index))
            it_idx.setFlags(it_idx.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 0, it_idx)
            self.tbl.setItem(r, 1, QTableWidgetItem(f"{seg.start_sec:.3f}"))
            self.tbl.setItem(r, 2, QTableWidgetItem(f"{seg.end_sec:.3f}"))
            self.tbl.setItem(r, 3, QTableWidgetItem(seg.text))
        self.tbl.blockSignals(False)

    def _on_cell_edited(self, item: QTableWidgetItem) -> None:
        r, c = item.row(), item.column()
        if r < 0 or r >= len(self._segments):
            return
        seg = self._segments[r]
        try:
            if c == 1:
                seg.start_sec = float(item.text())
            elif c == 2:
                seg.end_sec = float(item.text())
            elif c == 3:
                seg.text = item.text()
                self.lbl_live_caption.setText(seg.text)
        except ValueError:
            pass

    def _play_row(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._segments):
            sec = self._segments[row].start_sec
            self.lbl_live_caption.setText(self._segments[row].text)
            if self._video_player is not None and self._video_path:
                self._video_player.setPosition(int(sec * 1000))
                self._video_player.play()
            else:
                self.player.play_segment(sec)

    def _play_selected(self) -> None:
        self._play_row(self.tbl.currentRow(), 0)

    def _split_selected(self) -> None:
        r = self.tbl.currentRow()
        if 0 <= r < len(self._segments):
            self._segments = SubtitleService.split_segment(self._segments, r)
            self._populate_table()

    def _merge_selected(self) -> None:
        r = self.tbl.currentRow()
        if 0 <= r < len(self._segments) - 1:
            self._segments = SubtitleService.merge_with_next(self._segments, r)
            self._populate_table()

    def _shift_timing(self) -> None:
        if not self._segments:
            return
        self._segments = SubtitleService.shift_timestamps(self._segments, self.spn_shift.value())
        self._populate_table()
        self.ctx.statusMessage.emit(f"Shifted all subtitle timestamps by {self.spn_shift.value():+.2f}s.")

    def _translate_subtitles(self) -> None:
        if not self._segments:
            QMessageBox.information(self, "No Subtitles", "Generate or import subtitles first.")
            return
        tgt = self.cmb_tr_lang.currentText()
        texts = [s.text for s in self._segments]
        self.progress.setValue(15)
        worker = TaskWorker(self.ctx.translator_service.translate_texts, texts, "English", tgt, pass_progress=True)
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_translated)
        worker.signals.error.connect(lambda e: QMessageBox.warning(self, "Subtitle Translation", e))
        self.ctx.thread_pool.start(worker)

    def _on_translated(self, lines: List[str]) -> None:
        for seg, tr in zip(self._segments, lines):
            if tr.strip():
                seg.text = tr
        self._populate_table()
        self.progress.setValue(100)

    def _replace_all(self) -> None:
        f = self.edt_find.text()
        if not f:
            return
        cnt = SubtitleService.search_and_replace(self._segments, f, self.edt_replace.text())
        self._populate_table()
        QMessageBox.information(self, "Search & Replace", f"Replaced {cnt} occurrence(s).")

    def _import_subtitles(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Subtitles", "", "Subtitles (*.srt *.vtt *.ass *.json)")
        if path:
            self._segments = SubtitleService.import_subtitles(path)
            self._populate_table()

    def _export_subtitles(self) -> None:
        if not self._segments:
            QMessageBox.warning(self, "No Subtitles", "Generate or import subtitles first.")
            return
        fmt = self.cmb_fmt.currentText()
        default_dir = Path(self.ctx.current_project.root_path) / "subtitles"
        default_dir.mkdir(parents=True, exist_ok=True)
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Subtitles", str(default_dir / f"subtitles.{fmt}"), f"*.{fmt}"
        )
        if out_path:
            SubtitleService.export_subtitles(self._segments, out_path, fmt=fmt, style=self._style)
            QMessageBox.information(self, "Exported", f"Subtitles saved to:\n{out_path}")

    def _burn_into_video(self) -> None:
        if not self._video_path or not self._segments:
            QMessageBox.warning(self, "Video & Subtitles Required", "Load an MP4/MKV/MOV video and create subtitles first.")
            return
        out_mp4, _ = QFileDialog.getSaveFileName(
            self,
            "Export Video with Subtitles",
            str(Path(self.ctx.current_project.root_path) / "exports" / "video_subtitled.mp4"),
            "MP4 Video (*.mp4)",
        )
        if not out_mp4:
            return
        ass_tmp = Path(self.ctx.settings.temp_dir) / f"burn_{uuid.uuid4().hex[:6]}.ass"
        SubtitleService.export_subtitles(self._segments, ass_tmp, fmt="ass", style=self._style)
        self.progress.setValue(30)
        worker = TaskWorker(SubtitleService.burn_subtitles_into_video, self._video_path, ass_tmp, out_mp4)
        worker.signals.finished.connect(
            lambda p: (self.progress.setValue(100), QMessageBox.information(self, "Video Exported", f"Subtitled video saved to:\n{p}"))
        )
        worker.signals.error.connect(lambda e: (self.progress.setValue(0), QMessageBox.critical(self, "Burn-in Error", e)))
        self.ctx.thread_pool.start(worker)
