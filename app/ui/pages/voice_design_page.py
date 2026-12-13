"""Voice Design Studio page: create new voices from text prompts without reference audio."""

from __future__ import annotations

import uuid
from pathlib import Path

from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.models import (
    EmotionPreset,
    GenerationRequest,
    SUPPORTED_LANGUAGES,
    VoiceProfile,
    VoiceSettings,
)
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


DESIGN_PROMPTS = [
    (
        "Documentary Narrator (EN)",
        "Create a professional male documentary narrator with a deep, warm voice, "
        "clear English pronunciation, calm delivery, and natural pacing.",
        "English",
    ),
    (
        "Friendly Khmer Narrator (KM)",
        "Create a friendly female Khmer narrator with a warm, clear, natural speaking style.",
        "Khmer",
    ),
    (
        "News Presenter (EN)",
        "Create a mature male news presenter with a confident and professional tone.",
        "English",
    ),
]


class VoiceDesignPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._last_preview_path: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        title = QLabel("Voice Design Studio")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        sub = QLabel(
            "Design brand-new voices from natural-language descriptions without uploading reference audio."
        )
        sub.setObjectName("MutedText")
        root.addWidget(sub)

        presets_row = QHBoxLayout()
        presets_row.addWidget(QLabel("Quick Prompts:"))
        for label, prompt, lang in DESIGN_PROMPTS:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, p=prompt, lg=lang: self._apply_preset(p, lg))
            presets_row.addWidget(btn)
        presets_row.addStretch()
        root.addLayout(presets_row)

        form_box = QGroupBox("Voice Design Specification")
        form = QFormLayout(form_box)

        self.edt_prompt = QTextEdit()
        self.edt_prompt.setMaximumHeight(90)
        self.edt_prompt.setPlaceholderText(
            "Describe timbre, pitch, pacing, warmth, age impression, and speaking style..."
        )
        form.addRow("Voice Description:", self.edt_prompt)

        self.cmb_engine = QComboBox()
        for eng in self.ctx.model_manager.list_engines():
            if eng.capabilities.supports_voice_design:
                self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        form.addRow("AI Engine:", self.cmb_engine)

        self.cmb_language = QComboBox()
        for lang in SUPPORTED_LANGUAGES:
            self.cmb_language.addItem(lang)
        form.addRow("Language:", self.cmb_language)

        self.edt_accent = QLineEdit()
        self.edt_accent.setPlaceholderText("e.g., Standard American, British RP, Phnom Penh Khmer")
        form.addRow("Accent:", self.edt_accent)

        self.cmb_age = QComboBox()
        self.cmb_age.addItems(["Young Adult", "Adult", "Mature / Senior", "Youth"])
        form.addRow("Age Impression:", self.cmb_age)

        self.cmb_emotion = QComboBox()
        for e in EmotionPreset:
            self.cmb_emotion.addItem(e.value)
        form.addRow("Emotional Expression:", self.cmb_emotion)

        self.spn_speed = QDoubleSpinBox()
        self.spn_speed.setRange(0.5, 2.0)
        self.spn_speed.setSingleStep(0.05)
        self.spn_speed.setValue(1.0)
        form.addRow("Speaking Speed:", self.spn_speed)

        self.edt_test_text = QTextEdit()
        self.edt_test_text.setMaximumHeight(75)
        self.edt_test_text.setPlainText(
            "Welcome to Zack AI Voice Studio. This custom designed voice is ready for narration and production."
        )
        form.addRow("Preview Script:", self.edt_test_text)

        root.addWidget(form_box)

        act_row = QHBoxLayout()
        self.btn_preview = QPushButton("Generate Voice Preview")
        self.btn_preview.setObjectName("PrimaryButton")
        self.btn_preview.clicked.connect(self._generate_preview)

        self.edt_save_name = QLineEdit()
        self.edt_save_name.setPlaceholderText("Template Name (e.g., Warm Documentary Male)")
        self.btn_save = QPushButton("Save as Reusable Voice Template")
        self.btn_save.clicked.connect(self._save_template)

        act_row.addWidget(self.btn_preview)
        act_row.addWidget(self.edt_save_name, 1)
        act_row.addWidget(self.btn_save)
        root.addLayout(act_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        root.addWidget(self.progress)

        self.player = AudioPlayerBar()
        root.addWidget(self.player)
        root.addStretch()

    def _apply_preset(self, prompt: str, lang: str) -> None:
        self.edt_prompt.setPlainText(prompt)
        idx = self.cmb_language.findText(lang)
        if idx >= 0:
            self.cmb_language.setCurrentIndex(idx)

    def _generate_preview(self) -> None:
        desc = self.edt_prompt.toPlainText().strip()
        text = self.edt_test_text.toPlainText().strip()
        if not desc or not text:
            QMessageBox.warning(self, "Missing Input", "Enter both a voice description and preview script.")
            return

        engine_id = self.cmb_engine.currentData()
        language = self.cmb_language.currentText()
        full_prompt = (
            f"{desc} | Age: {self.cmb_age.currentText()} | "
            f"Accent: {self.edt_accent.text().strip() or 'Natural'}"
        )
        out_path = Path(self.ctx.current_project.root_path) / "previews" / f"design_{uuid.uuid4().hex[:8]}.wav"

        req = GenerationRequest(
            text=text,
            engine_id=engine_id,
            language=language,
            output_path=str(out_path),
            voice_prompt=full_prompt,
            project_id=self.ctx.current_project.project_id,
            settings=VoiceSettings(
                speed=self.spn_speed.value(),
                emotion=self.cmb_emotion.currentText(),
                accent=self.edt_accent.text().strip(),
            ),
        )

        self.btn_preview.setEnabled(False)
        self.progress.setValue(10)

        def _run():
            return self.ctx.model_manager.synthesize_with_fallback(req, allow_fallback=True)

        worker = TaskWorker(_run)
        worker.signals.finished.connect(self._on_preview_done)
        worker.signals.error.connect(self._on_error)
        self.ctx.thread_pool.start(worker)

    def _on_preview_done(self, res) -> None:
        self.btn_preview.setEnabled(True)
        if not res.success:
            self.progress.setValue(0)
            QMessageBox.warning(self, "Voice Design Failed", res.error_message)
            return
        self.progress.setValue(100)
        self._last_preview_path = res.audio_path
        self.player.load(res.audio_path)
        self.ctx.statusMessage.emit(f"Voice design preview generated with {res.engine_id}.")

    def _on_error(self, err: str) -> None:
        self.btn_preview.setEnabled(True)
        self.progress.setValue(0)
        QMessageBox.critical(self, "Voice Design Error", err)

    def _save_template(self) -> None:
        name = self.edt_save_name.text().strip()
        desc = self.edt_prompt.toPlainText().strip()
        if not name or not desc:
            QMessageBox.warning(self, "Missing Details", "Provide a template name and voice description.")
            return
        engine_id = self.cmb_engine.currentData()
        eng = self.ctx.model_manager.get_engine(engine_id)
        profile = VoiceProfile(
            voice_id=f"v_{uuid.uuid4().hex[:10]}",
            name=name,
            engine_id=engine_id,
            model_version=eng.capabilities.version,
            description=desc,
            voice_prompt=desc,
            language=self.cmb_language.currentText(),
            accent=self.edt_accent.text().strip(),
            reference_audio_path=self._last_preview_path,
            settings=VoiceSettings(
                speed=self.spn_speed.value(),
                emotion=self.cmb_emotion.currentText(),
                accent=self.edt_accent.text().strip(),
            ),
            tags=["designed", self.cmb_age.currentText().lower()],
            consent_confirmed=True,
            is_designed=True,
        )
        saved = self.ctx.voice_library.save_voice(profile)
        self.ctx.voiceLibraryChanged.emit()
        QMessageBox.information(self, "Saved", f"Voice template '{saved.name}' saved to My Voice Library.")
