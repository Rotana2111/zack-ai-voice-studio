"""AI Voice Cloning Studio: drag-drop upload, real Start/Stop mic recorder, noise/silence cleanup, cloning controls, consent gate."""

from __future__ import annotations

import uuid
import wave
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QBuffer, QIODevice, Qt, QTimer, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.models import (
    SUPPORTED_LANGUAGES,
    GenerationRequest,
    VoiceProfile,
    VoiceSettings,
)
from app.services.audio_processor import AudioProcessor
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class VoiceCloningPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self._ref_audio_path: str = ""
        self._test_audio_path: str = ""
        self._recording = False
        self._rec_seconds = 0
        self._rec_out_path: Optional[Path] = None
        self._capture_session = None
        self._audio_input = None
        self._recorder = None
        self._audio_source = None
        self._rec_buffer: Optional[QBuffer] = None
        self._rec_sample_rate = 48000
        self._rec_channels = 1

        self._rec_timer = QTimer(self)
        self._rec_timer.setInterval(1000)
        self._rec_timer.timeout.connect(self._tick_recording)

        self._build_ui()
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("cloning_title")))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            fp = Path(url.toLocalFile())
            if fp.suffix.lower() in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
                self._load_reference(str(fp))
                break

    def _slider_row(self, default_val: int) -> tuple[QWidget, QSlider, QLabel]:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(0, 100)
        sld.setValue(default_val)
        lbl = QLabel(f"{default_val}%")
        lbl.setFixedWidth(36)
        sld.valueChanged.connect(lambda v: lbl.setText(f"{v}%"))
        lay.addWidget(sld, 1)
        lay.addWidget(lbl)
        return w, sld, lbl

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        self.lbl_title = QLabel(self.ctx.i18n.t("cloning_title"))
        self.lbl_title.setObjectName("PageTitle")
        root.addWidget(self.lbl_title)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Reference Audio, Mic Recorder, Noise/Silence Cleanup & VAD Analysis
        ref_card = QFrame()
        ref_card.setObjectName("Card")
        r_lay = QVBoxLayout(ref_card)

        btn_row = QHBoxLayout()
        btn_upload = QPushButton("Upload Reference")
        self.btn_record = QPushButton("● Record Mic")
        self.btn_record.setObjectName("AccentButton")
        btn_clean = QPushButton("Clean Noise & Silence")
        btn_analyze = QPushButton("Analyze Quality")
        btn_trim = QPushButton("Trim Selection")
        btn_upload.clicked.connect(self._upload_ref)
        self.btn_record.clicked.connect(self._toggle_record_mic)
        btn_clean.clicked.connect(self._clean_reference)
        btn_analyze.clicked.connect(self._analyze_ref)
        btn_trim.clicked.connect(self._trim_ref)
        for b in (btn_upload, self.btn_record, btn_clean, btn_analyze, btn_trim):
            btn_row.addWidget(b)
        r_lay.addLayout(btn_row)

        self.player_ref = AudioPlayerBar()
        self.player_ref.waveform.selectionChanged.connect(self._on_waveform_selection)
        r_lay.addWidget(self.player_ref)

        trim_row = QHBoxLayout()
        self.spn_trim_start = QDoubleSpinBox()
        self.spn_trim_start.setRange(0.0, 3600.0)
        self.spn_trim_start.setSuffix(" s")
        self.spn_trim_end = QDoubleSpinBox()
        self.spn_trim_end.setRange(0.0, 3600.0)
        self.spn_trim_end.setSuffix(" s")
        trim_row.addWidget(QLabel("Selection Start:"))
        trim_row.addWidget(self.spn_trim_start)
        trim_row.addWidget(QLabel("End:"))
        trim_row.addWidget(self.spn_trim_end)
        r_lay.addLayout(trim_row)

        self.edt_ref_transcript = QLineEdit()
        self.edt_ref_transcript.setPlaceholderText(
            "Optional exact transcript of reference clip (enables VoxCPM 2 Ultimate Cloning & F5-TTS fidelity)"
        )
        r_lay.addWidget(QLabel("Reference Audio Transcript (Optional):"))
        r_lay.addWidget(self.edt_ref_transcript)

        self.txt_analysis = QTextEdit()
        self.txt_analysis.setReadOnly(True)
        self.txt_analysis.setMaximumHeight(115)
        self.txt_analysis.setPlaceholderText(
            "Upload or record 5-15s of clean speech. Quality score, SNR, speech ratio, clipping, and recommended clip appear here."
        )
        r_lay.addWidget(self.txt_analysis)
        splitter.addWidget(ref_card)

        # Right: Profile Metadata, Cloning Sliders & Consent Gate
        prof_card = QFrame()
        prof_card.setObjectName("Card")
        p_lay = QFormLayout(prof_card)

        self.edt_name = QLineEdit()
        self.edt_name.setPlaceholderText("e.g., Zack Documentary Voice")
        self.cmb_category = QComboBox()
        self.cmb_category.addItems(["General", "Narration", "Documentary", "Podcast", "Commercial", "Character", "News", "Khmer Studio"])
        self.edt_desc = QLineEdit()
        self.edt_desc.setPlaceholderText("Warm, clear studio voice")
        self.cmb_engine = QComboBox()
        for eng in self.ctx.model_manager.list_engines():
            if eng.capabilities.supports_zero_shot_cloning:
                self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(SUPPORTED_LANGUAGES)
        self.edt_accent = QLineEdit()
        self.cmb_gender = QComboBox()
        self.cmb_gender.addItems(["Unspecified", "Male", "Female", "Neutral"])
        self.edt_tags = QLineEdit()
        self.edt_tags.setPlaceholderText("narration, studio, calm")

        w_sim, self.sld_similarity, _ = self._slider_row(82)
        w_con, self.sld_consistency, _ = self._slider_row(85)
        w_nat, self.sld_naturalness, _ = self._slider_row(80)
        w_emo, self.sld_emotion, _ = self._slider_row(70)
        w_pro, self.sld_pronunc, _ = self._slider_row(85)
        self.spn_clone_speed = QDoubleSpinBox()
        self.spn_clone_speed.setRange(0.5, 2.0)
        self.spn_clone_speed.setSingleStep(0.05)
        self.spn_clone_speed.setValue(1.0)

        self.chk_consent = QCheckBox(
            "I confirm this voice is my own or I have explicit permission from the speaker to clone it."
        )

        p_lay.addRow("Voice Name*:", self.edt_name)
        p_lay.addRow("Category:", self.cmb_category)
        p_lay.addRow("Description:", self.edt_desc)
        p_lay.addRow("Cloning Engine:", self.cmb_engine)
        p_lay.addRow("Language:", self.cmb_lang)
        p_lay.addRow("Accent:", self.edt_accent)
        p_lay.addRow("Gender:", self.cmb_gender)
        p_lay.addRow("Tags:", self.edt_tags)
        p_lay.addRow("Voice Similarity:", w_sim)
        p_lay.addRow("Speaker Consistency:", w_con)
        p_lay.addRow("Naturalness:", w_nat)
        p_lay.addRow("Emotion Preservation:", w_emo)
        p_lay.addRow("Pronunciation Accuracy:", w_pro)
        p_lay.addRow("Default Speed:", self.spn_clone_speed)
        p_lay.addRow(self.chk_consent)

        btn_save = QPushButton("Save Voice Profile to Library")
        btn_save.setObjectName("PrimaryButton")
        btn_save.clicked.connect(self._save_voice)
        p_lay.addRow(btn_save)
        splitter.addWidget(prof_card)
        splitter.setSizes([660, 440])
        root.addWidget(splitter, 1)

        # Bottom: Test Cloned Voice
        test_card = QFrame()
        test_card.setObjectName("Card")
        t_lay = QVBoxLayout(test_card)
        t_row = QHBoxLayout()
        self.edt_test = QLineEdit("Hello! This is a local voice cloning preview in ZACK AI VOICE STUDIO.")
        self.btn_test = QPushButton("Generate Clone Preview")
        self.btn_test.setObjectName("PrimaryButton")
        self.btn_test.clicked.connect(self._generate_test)
        t_row.addWidget(self.edt_test, 1)
        t_row.addWidget(self.btn_test)
        t_lay.addLayout(t_row)
        self.progress = QProgressBar()
        self.progress.setValue(0)
        t_lay.addWidget(self.progress)
        self.player_test = AudioPlayerBar()
        t_lay.addWidget(self.player_test)
        root.addWidget(test_card)

    def _on_waveform_selection(self, s: float, e: float) -> None:
        self.spn_trim_start.setValue(s)
        self.spn_trim_end.setValue(e)

    def _load_reference(self, path: str) -> None:
        p = Path(path)
        if not p.exists() or p.stat().st_size <= 44:
            QMessageBox.warning(
                self,
                "Invalid Audio File",
                f"The audio file is empty or could not be read:\n{p.name}\n\n"
                "Please upload a valid WAV, MP3, FLAC, M4A, or OGG recording.",
            )
            return
        try:
            self.player_ref.load(str(p))
            self._ref_audio_path = str(p)
            self._analyze_ref()
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Could Not Open Audio",
                f"Failed to read audio file '{p.name}':\n{exc}",
            )

    def _upload_ref(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Audio", "", "Audio (*.wav *.mp3 *.flac *.m4a *.ogg)"
        )
        if path:
            self._load_reference(path)

    def _toggle_record_mic(self) -> None:
        if self._recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        out_dir = Path(self.ctx.current_project.root_path) / "reference_audio"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"mic_{uuid.uuid4().hex[:6]}.wav"
        self._rec_out_path = out_path

        try:
            from PySide6.QtMultimedia import QAudioFormat, QAudioSource, QMediaDevices

            device = QMediaDevices.defaultAudioInput()
            if device.isNull():
                inputs = QMediaDevices.audioInputs()
                if inputs:
                    device = inputs[0]

            if device.isNull():
                QMessageBox.warning(
                    self,
                    "No Microphone Detected",
                    "Windows did not report an active microphone input device.\n\n"
                    "To record from a microphone:\n"
                    "1. Plug in or enable your microphone in Windows Settings -> System -> Sound -> Input.\n"
                    "2. Enable desktop app access in Windows Settings -> Privacy & security -> Microphone.\n\n"
                    "Or click 'Upload Reference' to import an existing WAV, MP3, or FLAC recording.",
                )
                return

            fmt = QAudioFormat()
            fmt.setSampleRate(48000)
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if not device.isFormatSupported(fmt):
                pref = device.preferredFormat()
                fmt.setSampleRate(pref.sampleRate() if pref.sampleRate() > 0 else 44100)
                fmt.setChannelCount(1 if pref.channelCount() <= 1 else pref.channelCount())
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
                if not device.isFormatSupported(fmt):
                    fmt = pref

            self._rec_sample_rate = max(8000, int(fmt.sampleRate() or 48000))
            self._rec_channels = max(1, int(fmt.channelCount() or 1))
            self._rec_buffer = QBuffer(self)
            self._rec_buffer.open(QIODevice.OpenModeFlag.WriteOnly | QIODevice.OpenModeFlag.Truncate)

            self._audio_source = QAudioSource(device, fmt, self)
            self._audio_source.start(self._rec_buffer)

            self._recording = True
            self._rec_seconds = 0
            self.btn_record.setText("⏹ Stop (0s)")
            self._rec_timer.start()
            self.ctx.statusMessage.emit(f"Recording from '{device.description()}'... Click Stop when finished.")
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Microphone Recording",
                f"Could not start microphone recorder ({exc}). Check Windows microphone permissions or upload an audio file.",
            )

    def _tick_recording(self) -> None:
        self._rec_seconds += 1
        self.btn_record.setText(f"⏹ Stop ({self._rec_seconds}s)")

    def _stop_recording(self) -> None:
        self._rec_timer.stop()
        self._recording = False
        self.btn_record.setText("● Record Mic")
        raw_pcm = b""
        if self._audio_source is not None:
            try:
                self._audio_source.stop()
            except Exception:
                pass
            self._audio_source = None
        if self._rec_buffer is not None:
            try:
                raw_pcm = bytes(self._rec_buffer.data())
                self._rec_buffer.close()
            except Exception:
                pass
            self._rec_buffer = None

        if not raw_pcm or self._rec_out_path is None:
            QMessageBox.warning(
                self,
                "No Audio Captured",
                "No microphone audio was captured.\n"
                "Please check that your microphone is unmuted and allowed in Windows Privacy settings, "
                "or use 'Upload Reference' to import an audio file.",
            )
            return

        try:
            with wave.open(str(self._rec_out_path), "wb") as wf:
                wf.setnchannels(self._rec_channels)
                wf.setsampwidth(2)  # 16-bit PCM
                wf.setframerate(self._rec_sample_rate)
                wf.writeframes(raw_pcm)
            self._finish_recording_load()
        except Exception as exc:
            QMessageBox.warning(self, "Save Recording Failed", f"Could not write WAV file:\n{exc}")

    def _finish_recording_load(self) -> None:
        if self._rec_out_path and self._rec_out_path.exists() and self._rec_out_path.stat().st_size > 44:
            self._load_reference(str(self._rec_out_path))
            self.ctx.statusMessage.emit(f"Recorded {self._rec_seconds}s -> {self._rec_out_path.name}")

    def _clean_reference(self) -> None:
        if not self._ref_audio_path:
            QMessageBox.warning(self, "No Audio", "Upload or record reference audio first.")
            return
        out = Path(self.ctx.current_project.root_path) / "reference_audio" / f"clean_{uuid.uuid4().hex[:6]}.wav"
        self.progress.setValue(30)

        def _job():
            return AudioProcessor.apply_effects(
                self._ref_audio_path,
                out,
                reduce_noise=True,
                remove_silence=True,
                normalize=True,
            )

        worker = TaskWorker(_job)
        worker.signals.finished.connect(
            lambda p: (self.progress.setValue(100), self._load_reference(p), self.ctx.statusMessage.emit("Cleaned noise & silence."))
        )
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Cleanup Error", e))
        self.ctx.thread_pool.start(worker)

    def _analyze_ref(self) -> None:
        if not self._ref_audio_path:
            return
        worker = TaskWorker(AudioProcessor.analyze_reference_audio, self._ref_audio_path)
        worker.signals.finished.connect(self._apply_analysis)
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Analysis Error", e))
        self.ctx.thread_pool.start(worker)

    def _apply_analysis(self, res) -> None:
        if res.recommended_segment:
            s, e = res.recommended_segment
            self.spn_trim_start.setValue(s)
            self.spn_trim_end.setValue(e)
            self.player_ref.waveform.set_selection(s, e)
        report = (
            f"Quality Score: {res.quality_score}/100 | Duration: {res.duration_sec}s | SR: {res.sample_rate} Hz\n"
            f"Speech Ratio: {res.speech_ratio*100:.1f}% | SNR: {res.snr_estimate_db} dB ({res.noise_level} noise) | "
            f"Clipping: {'YES' if res.has_clipping else 'No'}\n"
            f"Recommended Clean Segment: {res.recommended_segment}\n"
            + "\n".join(f"- {n}" for n in res.notes)
        )
        self.txt_analysis.setPlainText(report)

    def _trim_ref(self) -> None:
        if not self._ref_audio_path:
            return
        s, e = self.spn_trim_start.value(), self.spn_trim_end.value()
        if e <= s:
            QMessageBox.warning(self, "Invalid Range", "End time must be greater than start time.")
            return
        out = Path(self.ctx.current_project.root_path) / "reference_audio" / f"trimmed_{uuid.uuid4().hex[:6]}.wav"
        AudioProcessor.trim_audio(self._ref_audio_path, s, e, out)
        self._load_reference(str(out))

    def _build_temp_profile(self) -> Optional[VoiceProfile]:
        if not self._ref_audio_path:
            QMessageBox.warning(self, "Missing Reference", "Upload or record reference audio first.")
            return None
        if not self.chk_consent.isChecked():
            QMessageBox.warning(
                self,
                "Consent Required",
                "You must confirm speaker ownership or explicit permission before cloning or using this voice.",
            )
            return None
        eng_id = self.cmb_engine.currentData()
        eng = self.ctx.model_manager.get_engine(eng_id)
        return VoiceProfile(
            voice_id=f"voice_{uuid.uuid4().hex[:10]}",
            name=self.edt_name.text().strip() or "Cloned Voice",
            description=self.edt_desc.text().strip(),
            engine_id=eng_id,
            model_version=eng.capabilities.version,
            language=self.cmb_lang.currentText(),
            accent=self.edt_accent.text().strip(),
            gender_presentation=self.cmb_gender.currentText(),
            category=self.cmb_category.currentText(),
            reference_audio_path=self._ref_audio_path,
            reference_transcript=self.edt_ref_transcript.text().strip(),
            settings=VoiceSettings(
                speed=self.spn_clone_speed.value(),
                accent=self.edt_accent.text().strip(),
                sample_rate=eng.capabilities.native_sample_rate,
                similarity=self.sld_similarity.value() / 100.0,
                speaker_consistency=self.sld_consistency.value() / 100.0,
                naturalness=self.sld_naturalness.value() / 100.0,
                emotion_preservation=self.sld_emotion.value() / 100.0,
                pronunciation_accuracy=self.sld_pronunc.value() / 100.0,
            ),
            tags=[t.strip() for t in self.edt_tags.text().split(",") if t.strip()],
            consent_confirmed=True,
            consent_note="Confirmed in Voice Cloning Studio",
        )

    def _save_voice(self) -> None:
        if not self.edt_name.text().strip():
            QMessageBox.warning(self, "Name Required", "Please enter a name for the cloned voice.")
            return
        prof = self._build_temp_profile()
        if not prof:
            return
        saved = self.ctx.voice_library.save_voice(prof, source_reference_audio=self._ref_audio_path)
        self.ctx.voiceLibraryChanged.emit()
        QMessageBox.information(self, "Voice Saved", f"Saved '{saved.name}' to Voice Library.")

    def _generate_test(self) -> None:
        prof = self._build_temp_profile()
        if not prof:
            return
        out = Path(self.ctx.current_project.root_path) / "previews" / f"clone_test_{uuid.uuid4().hex[:6]}.wav"
        req = GenerationRequest(
            text=self.edt_test.text().strip() or "Voice cloning test.",
            engine_id=prof.engine_id,
            language=prof.language,
            voice_profile=prof,
            settings=prof.settings,
            output_path=str(out),
        )
        self.btn_test.setEnabled(False)
        self.progress.setValue(20)
        worker = TaskWorker(self.ctx.model_manager.synthesize_with_fallback, req, allow_fallback=False, pass_progress=True)
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_test_done)
        worker.signals.error.connect(lambda e: (self.btn_test.setEnabled(True), QMessageBox.critical(self, "Clone Test Error", e)))
        self.ctx.thread_pool.start(worker)

    def _on_test_done(self, res) -> None:
        self.btn_test.setEnabled(True)
        if not res.success:
            self.progress.setValue(0)
            QMessageBox.warning(self, "Clone Test Failed", res.error_message)
            return
        self.progress.setValue(100)
        self._test_audio_path = res.audio_path
        self.player_test.load(res.audio_path)
        self.ctx.statusMessage.emit("Clone preview ready.")
