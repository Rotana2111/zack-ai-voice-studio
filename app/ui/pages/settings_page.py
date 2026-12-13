"""Professional Settings page: directories, UI language (Khmer/English), theme, GPU/CPU, audio quality, cleanup."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from app.core.models import RENDER_MODE_PRESETS, SUPPORTED_LANGUAGES
from app.ui.app_context import AppContext


class SettingsPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._build_ui()
        self._load_values()
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("settings_title")))

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setSpacing(12)

        self.lbl_title = QLabel(self.ctx.i18n.t("settings_title"))
        self.lbl_title.setObjectName("PageTitle")
        root.addWidget(self.lbl_title)

        # Storage Directories
        paths_box = QGroupBox("Storage Directories")
        pf = QFormLayout(paths_box)
        self.edt_model_dir = QLineEdit()
        self.edt_voice_dir = QLineEdit()
        self.edt_proj_dir = QLineEdit()
        self.edt_export_dir = QLineEdit()
        self.edt_temp_dir = QLineEdit()
        pf.addRow("AI Models Directory:", self._browse_row(self.edt_model_dir))
        pf.addRow("Voice Profiles Directory:", self._browse_row(self.edt_voice_dir))
        pf.addRow("Projects Directory:", self._browse_row(self.edt_proj_dir))
        pf.addRow("Exports Directory:", self._browse_row(self.edt_export_dir))
        pf.addRow("Temporary Files Directory:", self._browse_row(self.edt_temp_dir))
        root.addWidget(paths_box)

        # Interface & Appearance
        ui_box = QGroupBox("Interface & Language")
        uf = QFormLayout(ui_box)
        self.cmb_ui_lang = QComboBox()
        self.cmb_ui_lang.addItem("English (EN)", "en")
        self.cmb_ui_lang.addItem("ភាសាខ្មែរ (Khmer)", "km")
        self.cmb_theme = QComboBox()
        self.cmb_theme.addItems(["dark", "midnight"])
        uf.addRow("Interface Language:", self.cmb_ui_lang)
        uf.addRow("Studio Theme:", self.cmb_theme)
        root.addWidget(ui_box)

        # AI Engine, STT & Performance
        ai_box = QGroupBox("AI Processing, GPU/CPU & Memory Optimization")
        af = QFormLayout(ai_box)
        self.cmb_device = QComboBox()
        self.cmb_device.addItems(["auto", "cuda", "cpu"])
        self.chk_auto_unload = QCheckBox("Auto-unload inactive AI models (prevents VRAM overflow)")
        self.chk_auto_save = QCheckBox("Auto-save project & recovery snapshot")
        self.chk_open_last = QCheckBox("Reopen last active project on startup")
        self.chk_auto_cleanup = QCheckBox("Automatically clean temporary files on exit")

        self.cmb_def_engine = QComboBox()
        for eng in self.ctx.model_manager.list_engines():
            self.cmb_def_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        self.cmb_def_lang = QComboBox()
        self.cmb_def_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_stt_model = QComboBox()
        self.cmb_stt_model.addItems(["tiny", "base", "small", "medium", "large-v3"])
        self.cmb_render_mode = QComboBox()
        for mid, info in RENDER_MODE_PRESETS.items():
            self.cmb_render_mode.addItem(info["label"], mid)
        self.cmb_low_vram = QComboBox()
        self.cmb_low_vram.addItems(["auto", "on", "off"])
        self.chk_feature_cache = QCheckBox("Enable Voice Feature & Speaker Embedding Cache (faster multi-chunk & cloning)")

        af.addRow("Compute Device Mode:", self.cmb_device)
        af.addRow("Default Rendering Mode:", self.cmb_render_mode)
        af.addRow("Low-VRAM GPU Layout (<=8GB):", self.cmb_low_vram)
        af.addRow("Default TTS Engine:", self.cmb_def_engine)
        af.addRow("Default Speech Language:", self.cmb_def_lang)
        af.addRow("Default Whisper STT Model:", self.cmb_stt_model)
        af.addRow(self.chk_feature_cache)
        af.addRow(self.chk_auto_unload)
        af.addRow(self.chk_auto_save)
        af.addRow(self.chk_open_last)
        af.addRow(self.chk_auto_cleanup)
        root.addWidget(ai_box)

        # Audio Quality & Default Export
        exp_box = QGroupBox("Audio Quality & Default Export Settings")
        ef = QFormLayout(exp_box)
        self.cmb_quality = QComboBox()
        self.cmb_quality.addItems(["studio", "high", "standard"])
        self.cmb_fmt = QComboBox()
        self.cmb_fmt.addItems(["wav", "mp3", "flac", "m4a", "ogg"])
        self.spn_sr = QComboBox()
        for sr in (22050, 24000, 44100, 48000):
            self.spn_sr.addItem(f"{sr} Hz", sr)
        self.cmb_bitrate = QComboBox()
        self.cmb_bitrate.addItems(["128k", "192k", "256k", "320k"])
        self.edt_naming = QLineEdit()
        self.edt_naming.setPlaceholderText("{project}_{name}_{date}")

        ef.addRow("Audio Quality Preset:", self.cmb_quality)
        ef.addRow("Default Export Format:", self.cmb_fmt)
        ef.addRow("Default Sample Rate:", self.spn_sr)
        ef.addRow("Default Bitrate:", self.cmb_bitrate)
        ef.addRow("File Naming Template:", self.edt_naming)
        root.addWidget(exp_box)

        # Buttons
        btn_row = QHBoxLayout()
        btn_save = QPushButton("Save Settings")
        btn_save.setObjectName("PrimaryButton")
        btn_save.clicked.connect(self._save)
        btn_clean = QPushButton("Clean Temporary Files Now")
        btn_clean.clicked.connect(self._clean_temp)
        btn_clear_cache = QPushButton("Clear Feature Cache")
        btn_clear_cache.clicked.connect(self._clear_cache)
        btn_models = QPushButton("Open Model Download Manager")
        btn_models.clicked.connect(lambda: self.ctx.navigateToPage.emit(9))
        btn_row.addWidget(btn_save)
        btn_row.addWidget(btn_clean)
        btn_row.addWidget(btn_clear_cache)
        btn_row.addWidget(btn_models)
        btn_row.addStretch()
        root.addLayout(btn_row)
        root.addStretch()

        scroll.setWidget(content)
        outer.addWidget(scroll)

    def _browse_row(self, edit: QLineEdit) -> QWidget:
        w = QWidget()
        row = QHBoxLayout(w)
        row.setContentsMargins(0, 0, 0, 0)
        btn = QPushButton("Browse...")
        btn.clicked.connect(lambda: self._pick_dir(edit))
        row.addWidget(edit, 1)
        row.addWidget(btn)
        return w

    def _pick_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Directory", edit.text())
        if d:
            edit.setText(d)

    def _load_values(self) -> None:
        s = self.ctx.settings
        self.edt_proj_dir.setText(s.project_dir)
        self.edt_voice_dir.setText(s.voice_library_dir)
        self.edt_model_dir.setText(s.model_dir)
        self.edt_export_dir.setText(s.export_dir)
        self.edt_temp_dir.setText(s.temp_dir)
        ui_idx = self.cmb_ui_lang.findData(s.ui_language)
        if ui_idx >= 0:
            self.cmb_ui_lang.setCurrentIndex(ui_idx)
        self.cmb_theme.setCurrentText(s.theme)
        self.cmb_device.setCurrentText(s.compute_device)
        self.chk_auto_unload.setChecked(s.auto_unload_models)
        self.chk_auto_save.setChecked(s.auto_save_projects)
        self.chk_open_last.setChecked(s.open_last_project_on_startup)
        self.chk_auto_cleanup.setChecked(s.auto_cleanup_temp)
        idx = self.cmb_def_engine.findData(s.default_engine)
        if idx >= 0:
            self.cmb_def_engine.setCurrentIndex(idx)
        self.cmb_def_lang.setCurrentText(s.default_language)
        self.cmb_stt_model.setCurrentText(s.stt_model_size)
        rm_idx = self.cmb_render_mode.findData(s.render_mode)
        if rm_idx >= 0:
            self.cmb_render_mode.setCurrentIndex(rm_idx)
        self.cmb_low_vram.setCurrentText(s.low_vram_mode)
        self.chk_feature_cache.setChecked(s.enable_feature_cache)
        self.cmb_quality.setCurrentText(s.audio_quality)
        self.cmb_fmt.setCurrentText(s.default_audio_format)
        sr_idx = self.spn_sr.findData(s.default_sample_rate)
        if sr_idx >= 0:
            self.spn_sr.setCurrentIndex(sr_idx)
        self.cmb_bitrate.setCurrentText(s.default_bitrate)
        self.edt_naming.setText(s.export_naming_template)

    def _clean_temp(self) -> None:
        removed = self.ctx.settings.clear_temp_files()
        QMessageBox.information(self, "Temp Cleaned", f"Removed {removed} temporary item(s). Projects and Voice Library untouched.")

    def _clear_cache(self) -> None:
        removed = self.ctx.cache_manager.clear_all()
        QMessageBox.information(self, "Cache Cleared", f"Cleared {removed} cached voice feature / audio entries.")

    def _save(self) -> None:
        s = self.ctx.settings
        s.project_dir = self.edt_proj_dir.text().strip() or s.project_dir
        s.voice_library_dir = self.edt_voice_dir.text().strip() or s.voice_library_dir
        s.model_dir = self.edt_model_dir.text().strip() or s.model_dir
        s.export_dir = self.edt_export_dir.text().strip() or s.export_dir
        s.temp_dir = self.edt_temp_dir.text().strip() or s.temp_dir
        s.theme = self.cmb_theme.currentText()
        s.compute_device = self.cmb_device.currentText()
        s.auto_unload_models = self.chk_auto_unload.isChecked()
        s.auto_save_projects = self.chk_auto_save.isChecked()
        s.open_last_project_on_startup = self.chk_open_last.isChecked()
        s.auto_cleanup_temp = self.chk_auto_cleanup.isChecked()
        s.default_engine = self.cmb_def_engine.currentData() or s.default_engine
        s.default_language = self.cmb_def_lang.currentText()
        s.stt_model_size = self.cmb_stt_model.currentText()
        s.render_mode = str(self.cmb_render_mode.currentData() or "balanced")
        s.low_vram_mode = self.cmb_low_vram.currentText()
        s.enable_feature_cache = self.chk_feature_cache.isChecked()
        try:
            vox = self.ctx.model_manager.get_engine("voxcpm2")
            if hasattr(vox, "set_low_vram_mode"):
                vox.set_low_vram_mode(s.low_vram_mode)
        except Exception:
            pass
        s.audio_quality = self.cmb_quality.currentText()
        s.default_audio_format = self.cmb_fmt.currentText()
        s.default_sample_rate = int(self.spn_sr.currentData() or 48000)
        s.default_bitrate = self.cmb_bitrate.currentText()
        s.export_naming_template = self.edt_naming.text().strip() or "{project}_{name}_{date}"
        s.ensure_directories()
        s.save()

        new_ui_lang = str(self.cmb_ui_lang.currentData() or "en")
        if new_ui_lang != self.ctx.i18n.language:
            self.ctx.set_ui_language(new_ui_lang)

        QMessageBox.information(self, "Settings Saved", "Studio configuration saved successfully.")
