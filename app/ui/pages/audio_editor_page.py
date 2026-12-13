"""Multi-Track Audio Editor & Mastering Studio: cut/trim/split/copy/paste/merge, EQ, compressor, reverb, pitch, BGM mix, separation."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.services.audio_processor import AudioProcessor
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class AudioEditorPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self._current_audio: str = ""
        self._bgm_audio: str = ""
        self._clipboard_clip: str = ""
        self._undo_stack: List[str] = []
        self._redo_stack: List[str] = []
        self._build_ui()
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("editor_title")))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            fp = Path(url.toLocalFile())
            if fp.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
                self.load_audio(str(fp))
                break

    def load_audio(self, file_path: str, push_undo: bool = False) -> None:
        if push_undo and self._current_audio and self._current_audio != file_path:
            self._undo_stack.append(self._current_audio)
            self._redo_stack.clear()
        self._current_audio = file_path
        self.lbl_file.setText(Path(file_path).name)
        self.player.load(file_path)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("editor_title"))
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_file = QLabel("No audio loaded — drag & drop or click Open")
        self.lbl_file.setObjectName("MutedText")
        btn_open = QPushButton("Open Voice Track")
        btn_open.clicked.connect(self._open_file)
        btn_merge = QPushButton("Merge Files...")
        btn_merge.clicked.connect(self._merge_files)
        btn_sep = QPushButton("Separate Voice / Music")
        btn_sep.setObjectName("AccentButton")
        btn_sep.clicked.connect(self._separate_stems)
        btn_undo = QPushButton("↶ Undo")
        btn_undo.clicked.connect(self._undo)
        btn_redo = QPushButton("↷ Redo")
        btn_redo.clicked.connect(self._redo)

        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_file)
        hdr.addStretch()
        for b in (btn_open, btn_merge, btn_sep, btn_undo, btn_redo):
            hdr.addWidget(b)
        root.addLayout(hdr)

        # Waveform & Timeline Controls
        wave_card = QFrame()
        wave_card.setObjectName("Card")
        w_lay = QVBoxLayout(wave_card)
        self.player = AudioPlayerBar()
        self.player.waveform.selectionChanged.connect(self._on_wave_select)
        w_lay.addWidget(self.player)

        edit_bar = QHBoxLayout()
        self.spn_start = QDoubleSpinBox()
        self.spn_start.setRange(0.0, 36000.0)
        self.spn_start.setSuffix(" s")
        self.spn_end = QDoubleSpinBox()
        self.spn_end.setRange(0.0, 36000.0)
        self.spn_end.setSuffix(" s")

        btn_trim = QPushButton("Trim Keep")
        btn_cut = QPushButton("Cut Delete")
        btn_split = QPushButton("Split at Start")
        btn_copy = QPushButton("Copy Clip")
        btn_paste = QPushButton("Paste at Start")
        btn_trim.clicked.connect(self._trim_audio)
        btn_cut.clicked.connect(self._cut_region)
        btn_split.clicked.connect(self._split_audio)
        btn_copy.clicked.connect(self._copy_clip)
        btn_paste.clicked.connect(self._paste_clip)

        edit_bar.addWidget(QLabel("Start:"))
        edit_bar.addWidget(self.spn_start)
        edit_bar.addWidget(QLabel("End:"))
        edit_bar.addWidget(self.spn_end)
        for b in (btn_trim, btn_cut, btn_split, btn_copy, btn_paste):
            edit_bar.addWidget(b)
        edit_bar.addStretch()
        w_lay.addLayout(edit_bar)
        root.addWidget(wave_card)

        # Lower split: Effects Rack | Multi-Track BGM + Export
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Effects Rack (scrollable so it fits cleanly on 1080p & smaller laptops)
        fx_scroll = QScrollArea()
        fx_scroll.setWidgetResizable(True)
        fx_box = QGroupBox("Studio Effects Rack (EQ, Compressor, Reverb, Pitch, Denoise)")
        fx_form = QFormLayout(fx_box)

        self.spn_gain = QDoubleSpinBox()
        self.spn_gain.setRange(0.1, 4.0)
        self.spn_gain.setSingleStep(0.1)
        self.spn_gain.setValue(1.0)
        fx_form.addRow("Volume Gain:", self.spn_gain)

        self.spn_speed = QDoubleSpinBox()
        self.spn_speed.setRange(0.5, 2.0)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setValue(1.0)
        fx_form.addRow("Speed (Tempo):", self.spn_speed)

        self.spn_pitch = QDoubleSpinBox()
        self.spn_pitch.setRange(-12.0, 12.0)
        self.spn_pitch.setSingleStep(0.5)
        self.spn_pitch.setValue(0.0)
        self.spn_pitch.setSuffix(" st")
        fx_form.addRow("Pitch Shift:", self.spn_pitch)

        eq_row = QHBoxLayout()
        self.spn_eq_low = QDoubleSpinBox()
        self.spn_eq_low.setRange(-12.0, 12.0)
        self.spn_eq_low.setSuffix(" dB")
        self.spn_eq_mid = QDoubleSpinBox()
        self.spn_eq_mid.setRange(-12.0, 12.0)
        self.spn_eq_mid.setSuffix(" dB")
        self.spn_eq_high = QDoubleSpinBox()
        self.spn_eq_high.setRange(-12.0, 12.0)
        self.spn_eq_high.setSuffix(" dB")
        eq_row.addWidget(QLabel("Bass"))
        eq_row.addWidget(self.spn_eq_low)
        eq_row.addWidget(QLabel("Mid"))
        eq_row.addWidget(self.spn_eq_mid)
        eq_row.addWidget(QLabel("Treble"))
        eq_row.addWidget(self.spn_eq_high)
        fx_form.addRow("3-Band EQ:", eq_row)

        self.spn_reverb = QDoubleSpinBox()
        self.spn_reverb.setRange(0.0, 0.8)
        self.spn_reverb.setSingleStep(0.05)
        self.spn_reverb.setValue(0.0)
        fx_form.addRow("Reverb Wet Mix:", self.spn_reverb)

        fade_row = QHBoxLayout()
        self.spn_fade_in = QSpinBox()
        self.spn_fade_in.setRange(0, 10000)
        self.spn_fade_in.setSuffix(" ms")
        self.spn_fade_out = QSpinBox()
        self.spn_fade_out.setRange(0, 10000)
        self.spn_fade_out.setSuffix(" ms")
        fade_row.addWidget(QLabel("In:"))
        fade_row.addWidget(self.spn_fade_in)
        fade_row.addWidget(QLabel("Out:"))
        fade_row.addWidget(self.spn_fade_out)
        fx_form.addRow("Fade In / Out:", fade_row)

        self.chk_comp = QCheckBox("Broadcast Dynamic Compressor")
        self.chk_norm = QCheckBox("Normalize Peak (-0.5 dB)")
        self.chk_silence = QCheckBox("Remove Long Silence (VAD)")
        self.chk_noise = QCheckBox("Reduce Background Noise")
        fx_form.addRow(self.chk_comp)
        fx_form.addRow(self.chk_norm)
        fx_form.addRow(self.chk_silence)
        fx_form.addRow(self.chk_noise)

        self.btn_apply = QPushButton("Apply Studio Effects")
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_apply.clicked.connect(self._apply_effects)
        fx_form.addRow(self.btn_apply)
        fx_scroll.setWidget(fx_box)
        splitter.addWidget(fx_scroll)

        # Right side: Multi-Track Background Music + Export Studio
        right_col = QWidget()
        rc_lay = QVBoxLayout(right_col)
        rc_lay.setContentsMargins(0, 0, 0, 0)

        bgm_box = QGroupBox("Track 2: Background Music Mixer")
        bgm_form = QFormLayout(bgm_box)
        bgm_pick = QHBoxLayout()
        self.lbl_bgm = QLabel("No BGM loaded")
        self.lbl_bgm.setObjectName("MutedText")
        btn_bgm = QPushButton("Load BGM...")
        btn_bgm.clicked.connect(self._load_bgm)
        bgm_pick.addWidget(self.lbl_bgm, 1)
        bgm_pick.addWidget(btn_bgm)
        bgm_form.addRow("Music File:", bgm_pick)

        self.spn_bgm_gain = QDoubleSpinBox()
        self.spn_bgm_gain.setRange(0.05, 1.5)
        self.spn_bgm_gain.setSingleStep(0.05)
        self.spn_bgm_gain.setValue(0.25)
        self.spn_bgm_offset = QDoubleSpinBox()
        self.spn_bgm_offset.setRange(0.0, 3600.0)
        self.spn_bgm_offset.setSuffix(" s")
        self.chk_bgm_loop = QCheckBox("Loop BGM to Match Voice Length")
        self.chk_bgm_loop.setChecked(True)
        self.chk_bgm_duck = QCheckBox("Auto-Duck Music Under Speech")
        self.chk_bgm_duck.setChecked(True)
        btn_mix = QPushButton("Mix Voice + Background Music")
        btn_mix.setObjectName("AccentButton")
        btn_mix.clicked.connect(self._mix_bgm)

        bgm_form.addRow("Music Volume:", self.spn_bgm_gain)
        bgm_form.addRow("Start Offset:", self.spn_bgm_offset)
        bgm_form.addRow(self.chk_bgm_loop)
        bgm_form.addRow(self.chk_bgm_duck)
        bgm_form.addRow(btn_mix)
        rc_lay.addWidget(bgm_box)

        exp_box = QGroupBox("Quick Export")
        exp_form = QFormLayout(exp_box)
        self.cmb_fmt = QComboBox()
        self.cmb_fmt.addItems(["wav", "mp3", "flac", "m4a", "ogg"])
        self.cmb_sr = QComboBox()
        for sr in (22050, 24000, 44100, 48000):
            self.cmb_sr.addItem(f"{sr} Hz", sr)
        self.cmb_sr.setCurrentIndex(3)
        self.cmb_ch = QComboBox()
        self.cmb_ch.addItem("Mono", 1)
        self.cmb_ch.addItem("Stereo", 2)
        self.cmb_bitrate = QComboBox()
        self.cmb_bitrate.addItems(["128k", "192k", "256k", "320k"])
        self.cmb_bitrate.setCurrentText("192k")
        self.cmb_depth = QComboBox()
        self.cmb_depth.addItem("16-bit PCM", 16)
        self.cmb_depth.addItem("24-bit PCM", 24)
        btn_export = QPushButton("Export Master Audio")
        btn_export.setObjectName("PrimaryButton")
        btn_export.clicked.connect(self._export_audio)

        exp_form.addRow("Format:", self.cmb_fmt)
        exp_form.addRow("Sample Rate:", self.cmb_sr)
        exp_form.addRow("Channels:", self.cmb_ch)
        exp_form.addRow("Bitrate:", self.cmb_bitrate)
        exp_form.addRow("WAV Depth:", self.cmb_depth)
        exp_form.addRow(btn_export)
        rc_lay.addWidget(exp_box)

        splitter.addWidget(right_col)
        splitter.setSizes([600, 500])
        root.addWidget(splitter, 1)

        self.progress = QProgressBar()
        self.progress.setValue(0)
        root.addWidget(self.progress)

    def _on_wave_select(self, s: float, e: float) -> None:
        self.spn_start.setValue(s)
        self.spn_end.setValue(e)

    def _run_async(self, fn, on_ok, status_msg: str) -> None:
        self.progress.setValue(25)
        self.ctx.statusMessage.emit(status_msg)
        worker = TaskWorker(fn)
        worker.signals.finished.connect(lambda res: (self.progress.setValue(100), on_ok(res)))
        worker.signals.error.connect(lambda err: (self.progress.setValue(0), QMessageBox.critical(self, "Audio Editor Error", err)))
        self.ctx.thread_pool.start(worker)

    def _open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open Audio", "", "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg)")
        if path:
            self.load_audio(path, push_undo=True)

    def _undo(self) -> None:
        if self._undo_stack:
            if self._current_audio:
                self._redo_stack.append(self._current_audio)
            prev = self._undo_stack.pop()
            self.load_audio(prev, push_undo=False)
            self.ctx.statusMessage.emit("Undid last audio edit.")

    def _redo(self) -> None:
        if self._redo_stack:
            if self._current_audio:
                self._undo_stack.append(self._current_audio)
            nxt = self._redo_stack.pop()
            self.load_audio(nxt, push_undo=False)
            self.ctx.statusMessage.emit("Redid audio edit.")

    def _trim_audio(self) -> None:
        if not self._current_audio:
            return
        out = Path(self.ctx.current_project.root_path) / "generated_audio" / f"trim_{uuid.uuid4().hex[:6]}.wav"
        self._run_async(
            lambda: AudioProcessor.trim_audio(self._current_audio, self.spn_start.value(), self.spn_end.value(), out),
            lambda p: self.load_audio(str(p), push_undo=True),
            "Trimming selection...",
        )

    def _cut_region(self) -> None:
        if not self._current_audio:
            return
        s, e = self.spn_start.value(), self.spn_end.value()
        if e <= s:
            QMessageBox.warning(self, "Select Region", "Drag on waveform or set Start < End to cut.")
            return
        out = Path(self.ctx.current_project.root_path) / "generated_audio" / f"cut_{uuid.uuid4().hex[:6]}.wav"
        self._run_async(
            lambda: AudioProcessor.cut_region(self._current_audio, s, e, out),
            lambda p: self.load_audio(str(p), push_undo=True),
            "Cutting selected region...",
        )

    def _split_audio(self) -> None:
        if not self._current_audio:
            return
        split_at = self.spn_start.value()
        if split_at <= 0.05:
            QMessageBox.warning(self, "Split Point", "Set Start time > 0.05s for the split point.")
            return
        base_dir = Path(self.ctx.current_project.root_path) / "generated_audio"
        uid = uuid.uuid4().hex[:6]
        p1 = base_dir / f"split_part1_{uid}.wav"
        p2 = base_dir / f"split_part2_{uid}.wav"
        self._run_async(
            lambda: AudioProcessor.split_audio(self._current_audio, split_at, p1, p2),
            lambda res: (
                self.load_audio(res[0], push_undo=True),
                QMessageBox.information(self, "Audio Split", f"Saved 2 clips:\n1) {res[0]}\n2) {res[1]}"),
            ),
            "Splitting audio...",
        )

    def _copy_clip(self) -> None:
        if not self._current_audio:
            return
        s, e = self.spn_start.value(), self.spn_end.value()
        if e <= s:
            QMessageBox.warning(self, "Select Range", "Set Start < End to copy a clip.")
            return
        clip_path = Path(self.ctx.settings.temp_dir) / f"clip_{uuid.uuid4().hex[:6]}.wav"
        AudioProcessor.trim_audio(self._current_audio, s, e, clip_path)
        self._clipboard_clip = str(clip_path)
        self.ctx.statusMessage.emit(f"Copied {e - s:.2f}s clip to clipboard.")

    def _paste_clip(self) -> None:
        if not self._current_audio or not self._clipboard_clip or not Path(self._clipboard_clip).exists():
            QMessageBox.information(self, "Clipboard Empty", "Copy a clip region first.")
            return
        out = Path(self.ctx.current_project.root_path) / "generated_audio" / f"paste_{uuid.uuid4().hex[:6]}.wav"
        self._run_async(
            lambda: AudioProcessor.paste_clip(self._current_audio, self._clipboard_clip, self.spn_start.value(), out),
            lambda p: self.load_audio(str(p), push_undo=True),
            "Pasting clip...",
        )

    def _merge_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Audio Files to Merge", "", "Audio Files (*.wav *.mp3 *.flac *.m4a *.ogg)"
        )
        if len(paths) < 2:
            return
        out = Path(self.ctx.current_project.root_path) / "generated_audio" / f"merged_{uuid.uuid4().hex[:6]}.wav"
        self._run_async(
            lambda: AudioProcessor.merge_audio(paths, out, pause_ms=200),
            lambda p: (self.load_audio(str(p), push_undo=True), QMessageBox.information(self, "Merged", f"Merged {len(paths)} files.")),
            "Merging audio files...",
        )

    def _apply_effects(self) -> None:
        if not self._current_audio:
            QMessageBox.warning(self, "No Audio", "Load an audio file first.")
            return
        out = Path(self.ctx.current_project.root_path) / "generated_audio" / f"fx_{uuid.uuid4().hex[:6]}.wav"
        self._run_async(
            lambda: AudioProcessor.apply_effects(
                self._current_audio,
                out,
                volume_gain=self.spn_gain.value(),
                normalize=self.chk_norm.isChecked(),
                remove_silence=self.chk_silence.isChecked(),
                fade_in_ms=self.spn_fade_in.value(),
                fade_out_ms=self.spn_fade_out.value(),
                speed=self.spn_speed.value(),
                pitch_semitones=self.spn_pitch.value(),
                reduce_noise=self.chk_noise.isChecked(),
                eq_low_db=self.spn_eq_low.value(),
                eq_mid_db=self.spn_eq_mid.value(),
                eq_high_db=self.spn_eq_high.value(),
                compressor=self.chk_comp.isChecked(),
                reverb=self.spn_reverb.value(),
            ),
            lambda p: (self.load_audio(str(p), push_undo=True), self.ctx.statusMessage.emit(f"Effects applied: {Path(p).name}")),
            "Applying audio effects...",
        )

    def _load_bgm(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select Background Music", "", "Audio (*.wav *.mp3 *.flac *.m4a *.ogg)")
        if path:
            self._bgm_audio = path
            self.lbl_bgm.setText(Path(path).name)
            self.player.waveform.load_bgm_overlay(path)

    def _mix_bgm(self) -> None:
        if not self._current_audio or not self._bgm_audio:
            QMessageBox.warning(self, "Missing Track", "Load both Voice Track and Background Music first.")
            return
        out = Path(self.ctx.current_project.root_path) / "generated_audio" / f"mix_{uuid.uuid4().hex[:6]}.wav"
        self._run_async(
            lambda: AudioProcessor.mix_multitrack(
                self._current_audio,
                self._bgm_audio,
                out,
                voice_gain=self.spn_gain.value(),
                bgm_gain=self.spn_bgm_gain.value(),
                bgm_offset_sec=self.spn_bgm_offset.value(),
                loop_bgm=self.chk_bgm_loop.isChecked(),
                auto_duck=self.chk_bgm_duck.isChecked(),
            ),
            lambda p: (self.load_audio(str(p), push_undo=True), self.ctx.statusMessage.emit("Mixed voice + BGM.")),
            "Mixing multi-track audio...",
        )

    def _separate_stems(self) -> None:
        if not self._current_audio:
            QMessageBox.warning(self, "No Audio", "Load an audio file first.")
            return
        stems_dir = Path(self.ctx.current_project.root_path) / "generated_audio" / f"stems_{uuid.uuid4().hex[:6]}"
        self._run_async(
            lambda: AudioProcessor.separate_voice_and_music(self._current_audio, stems_dir),
            lambda res: (
                self.load_audio(res[0], push_undo=True),
                setattr(self, "_bgm_audio", res[1]),
                self.lbl_bgm.setText(Path(res[1]).name),
                self.player.waveform.load_bgm_overlay(res[1]),
                QMessageBox.information(self, "Voice/Music Separated", f"Vocals:\n{res[0]}\n\nMusic/BGM:\n{res[1]}"),
            ),
            "Separating voice and background music...",
        )

    def _export_audio(self) -> None:
        if not self._current_audio:
            QMessageBox.warning(self, "No Audio", "Load an audio file first.")
            return
        fmt = self.cmb_fmt.currentText()
        exp_dir = Path(self.ctx.current_project.root_path) / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        out_path, _ = QFileDialog.getSaveFileName(
            self, "Export Audio", str(exp_dir / f"export_{uuid.uuid4().hex[:6]}.{fmt}"), f"*.{fmt}"
        )
        if not out_path:
            return
        self._run_async(
            lambda: AudioProcessor.export_audio(
                self._current_audio,
                out_path,
                fmt=fmt,
                sample_rate=self.cmb_sr.currentData(),
                channels=self.cmb_ch.currentData(),
                bitrate=self.cmb_bitrate.currentText(),
                bit_depth=self.cmb_depth.currentData(),
            ),
            lambda p: QMessageBox.information(self, "Export Complete", f"Exported audio to:\n{p}"),
            f"Exporting {fmt.upper()}...",
        )
