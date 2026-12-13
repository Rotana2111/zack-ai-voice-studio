"""Main Studio Window: 12-module left sidebar, Khmer/English UI toggle, top studio bar, drag-drop, auto-recovery."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent, QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.ui.app_context import AppContext
from app.version import APP_NAME, APP_VERSION
from app.ui.pages.audio_editor_page import AudioEditorPage
from app.ui.pages.batch_generation_page import BatchGenerationPage
from app.ui.pages.character_manager_page import CharacterManagerPage
from app.ui.pages.dashboard_page import DashboardPage
from app.ui.pages.model_manager_page import ModelManagerPage
from app.ui.pages.project_manager_page import ProjectManagerPage
from app.ui.pages.settings_page import SettingsPage
from app.ui.pages.speech_to_text_page import SpeechToTextPage
from app.ui.pages.subtitle_studio_page import SubtitleStudioPage
from app.ui.pages.text_to_voice_page import TextToVoicePage
from app.ui.pages.voice_cloning_page import VoiceCloningPage
from app.ui.pages.voice_library_page import VoiceLibraryPage
from app.ui.pages.voice_translator_page import VoiceTranslatorPage


class _AdaptiveStackedWidget(QStackedWidget):
    """Prevents hidden pages from inflating MainWindow minimumSizeHint above 1366x768."""

    def minimumSizeHint(self) -> QSize:
        return QSize(680, 500)


NAV_KEYS = [
    ("nav_dashboard", "1"),
    ("nav_tts", "2"),
    ("nav_library", "3"),
    ("nav_characters", "4"),
    ("nav_cloning", "5"),
    ("nav_projects", "6"),
    ("nav_editor", "7"),
    ("nav_subtitles", "8"),
    ("nav_stt", "9"),
    ("nav_translator", "10"),
    ("nav_batch", "11"),
    ("nav_models", "12"),
    ("nav_settings", "13"),
]


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self.setWindowTitle(f"{APP_NAME} v{APP_VERSION}")
        self.setMinimumSize(1024, 660)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(1440, max(1080, avail.width() - 40)), min(880, max(680, avail.height() - 40)))
        else:
            self.resize(1360, 760)
        self._build_ui()
        self._wire_signals()
        self._restore_current_project_state()

        # Auto-recovery timer (every 60s if enabled)
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(60000)
        self._autosave_timer.timeout.connect(self._auto_save_recovery)
        self._autosave_timer.start()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            fp = Path(url.toLocalFile())
            ext = fp.suffix.lower()
            if ext in (".txt", ".md", ".docx", ".pdf"):
                self.page_tts._load_script_file(fp)
                self.nav_list.setCurrentRow(self.stack.indexOf(self.page_tts))
                break
            if ext in (".mp4", ".mkv", ".mov", ".webm"):
                self.page_stt.load_media(str(fp))
                self.nav_list.setCurrentRow(self.stack.indexOf(self.page_stt))
                break
            if ext in (".wav", ".mp3", ".flac", ".m4a", ".ogg"):
                self.page_editor.load_audio(str(fp), push_undo=True)
                self.nav_list.setCurrentRow(self.stack.indexOf(self.page_editor))
                break

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        outer = QHBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Left Sidebar (collapsible for comfortable 1366x768 & focused writing)
        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        sb_layout = QVBoxLayout(self.sidebar)
        sb_layout.setContentsMargins(10, 14, 10, 12)
        sb_layout.setSpacing(6)

        brand = QLabel("◈ ZACK AI\nVOICE STUDIO")
        brand.setObjectName("BrandTitle")
        brand.setAlignment(Qt.AlignmentFlag.AlignLeft)
        sb_layout.addWidget(brand)

        self.lbl_brand_sub = QLabel(self.ctx.i18n.t("brand_sub"))
        self.lbl_brand_sub.setObjectName("BrandSubtitle")
        self.lbl_brand_sub.setWordWrap(True)
        sb_layout.addWidget(self.lbl_brand_sub)

        self.nav_list = QListWidget()
        self.nav_list.setObjectName("SidebarNav")
        self._populate_nav_labels()
        sb_layout.addWidget(self.nav_list, 1)

        self.lbl_project_badge = QLabel(f"{self.ctx.i18n.t('project_label')}: {self.ctx.current_project.name}")
        self.lbl_project_badge.setObjectName("Badge")
        self.lbl_project_badge.setWordWrap(True)
        sb_layout.addWidget(self.lbl_project_badge)

        outer.addWidget(self.sidebar)

        # Main right column: Top Navigation Bar + Page Stack
        right_col = QWidget()
        rc_layout = QVBoxLayout(right_col)
        rc_layout.setContentsMargins(0, 0, 0, 0)
        rc_layout.setSpacing(0)

        topbar = QFrame()
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(48)
        tb_lay = QHBoxLayout(topbar)
        tb_lay.setContentsMargins(12, 6, 12, 6)
        tb_lay.setSpacing(8)

        self.btn_toggle_sidebar = QPushButton("☰")
        self.btn_toggle_sidebar.setObjectName("CompactBtn")
        self.btn_toggle_sidebar.setCheckable(True)
        self.btn_toggle_sidebar.setChecked(True)
        self.btn_toggle_sidebar.setFixedWidth(34)
        self.btn_toggle_sidebar.setToolTip("Collapse or expand main navigation sidebar")
        self.btn_toggle_sidebar.toggled.connect(self.sidebar.setVisible)

        self.lbl_top_brand = QLabel("◈ ZACK STUDIO")
        self.lbl_top_brand.setObjectName("SectionTitle")

        self.lbl_top_proj = QLabel(f"Project: {self.ctx.current_project.name}")
        self.lbl_top_proj.setObjectName("MutedText")
        self.lbl_top_proj.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_top_proj.setMinimumWidth(80)
        self.lbl_top_proj.setMaximumWidth(240)

        self.lbl_top_engine = QLabel()
        self.lbl_top_engine.setObjectName("Badge")
        self.lbl_top_engine.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_top_engine.setMinimumWidth(90)
        self.lbl_top_engine.setMaximumWidth(230)
        self._refresh_engine_badge()

        self.btn_lang = QPushButton(self.ctx.i18n.t("lang_toggle"))
        self.btn_lang.setObjectName("CompactBtn")
        self.btn_lang.setToolTip("Switch interface language between English and Khmer")
        self.btn_lang.clicked.connect(self._toggle_ui_language)

        self.btn_save_proj = QPushButton(self.ctx.i18n.t("quick_save"))
        self.btn_save_proj.setObjectName("PrimaryButton")
        self.btn_save_proj.clicked.connect(self._save_project_now)

        self.btn_top_settings = QPushButton("⚙ Settings")
        self.btn_top_settings.setObjectName("CompactBtn")
        self.btn_top_settings.setToolTip("Open Studio Settings")
        self.btn_top_settings.clicked.connect(lambda: self.nav_list.setCurrentRow(self.stack.indexOf(self.page_settings)))

        tb_lay.addWidget(self.btn_toggle_sidebar)
        tb_lay.addWidget(self.lbl_top_brand)
        tb_lay.addWidget(self.lbl_top_proj, 1)
        tb_lay.addSpacing(4)
        tb_lay.addWidget(self.lbl_top_engine, 1)
        tb_lay.addStretch()
        tb_lay.addWidget(self.btn_lang)
        tb_lay.addWidget(self.btn_save_proj)
        tb_lay.addWidget(self.btn_top_settings)
        rc_layout.addWidget(topbar)

        # 13 Studio Modules (Core Voice Workflow first + all advanced Studio tools preserved)
        self.stack = _AdaptiveStackedWidget()
        self.page_dashboard = DashboardPage(self.ctx)                          # 0
        self.page_tts = TextToVoicePage(self.ctx)                              # 1
        self.page_library = VoiceLibraryPage(self.ctx)                         # 2
        self.page_characters = CharacterManagerPage(self.ctx, self.page_tts)   # 3
        self.page_cloning = VoiceCloningPage(self.ctx)                         # 4
        self.page_projects = ProjectManagerPage(self.ctx)                      # 5
        self.page_editor = AudioEditorPage(self.ctx)                           # 6
        self.page_subtitles = SubtitleStudioPage(self.ctx)                     # 7
        self.page_stt = SpeechToTextPage(self.ctx)                             # 8
        self.page_translator = VoiceTranslatorPage(self.ctx)                   # 9
        self.page_batch = BatchGenerationPage(self.ctx)                        # 10
        self.page_models = ModelManagerPage(self.ctx)                          # 11
        self.page_settings = SettingsPage(self.ctx)                            # 12

        for page in (
            self.page_dashboard,
            self.page_tts,
            self.page_library,
            self.page_characters,
            self.page_cloning,
            self.page_projects,
            self.page_editor,
            self.page_subtitles,
            self.page_stt,
            self.page_translator,
            self.page_batch,
            self.page_models,
            self.page_settings,
        ):
            self.stack.addWidget(page)

        content_wrap = QWidget()
        cw_layout = QVBoxLayout(content_wrap)
        cw_layout.setContentsMargins(10, 8, 10, 6)
        cw_layout.addWidget(self.stack)
        rc_layout.addWidget(content_wrap, 1)

        outer.addWidget(right_col, 1)

        self.nav_list.currentRowChanged.connect(self._on_nav_changed)
        self.nav_list.setCurrentRow(0)
        self.statusBar().showMessage(self.ctx.i18n.t("ready_status"))

    def _on_nav_changed(self, row: int) -> None:
        self.stack.setCurrentIndex(row)
        if row == self.stack.indexOf(self.page_characters):
            self.page_characters.refresh()

    def _populate_nav_labels(self) -> None:
        cur = max(0, self.nav_list.currentRow())
        self.nav_list.blockSignals(True)
        self.nav_list.clear()
        for key, num in NAV_KEYS:
            self.nav_list.addItem(QListWidgetItem(f"{num}.  {self.ctx.i18n.t(key)}"))
        self.nav_list.setCurrentRow(cur if cur < len(NAV_KEYS) else 0)
        self.nav_list.blockSignals(False)

    def _refresh_engine_badge(self) -> None:
        eng = self.ctx.model_manager.get_engine(self.ctx.model_manager.active_engine_id)
        self.lbl_top_engine.setText(f"AI Engine: {eng.capabilities.display_name} ({eng.status})")

    def _wire_signals(self) -> None:
        self.ctx.statusMessage.connect(self.statusBar().showMessage)
        self.ctx.projectChanged.connect(self._on_project_changed)
        self.ctx.engineStatusChanged.connect(self._refresh_engine_badge)
        self.ctx.uiLanguageChanged.connect(self._retranslate)
        self.ctx.navigateToPage.connect(self.nav_list.setCurrentRow)
        self.ctx.openVoiceInTTS.connect(self._go_tts_with_voice)
        self.ctx.openAudioInEditor.connect(self._go_editor_with_audio)
        self.ctx.openAudioInSubtitles.connect(self._go_subtitles_with_audio)
        self.ctx.openSegmentsInSubtitles.connect(self._go_subtitles_with_segments)
        self.ctx.openMediaInSTT.connect(self._go_stt_with_media)
        self.ctx.openMediaInTranslator.connect(self._go_translator_with_media)

    def _toggle_ui_language(self) -> None:
        nxt = "km" if self.ctx.i18n.language == "en" else "en"
        self.ctx.set_ui_language(nxt)

    def _retranslate(self, _lang: str) -> None:
        t = self.ctx.i18n.t
        self.lbl_brand_sub.setText(t("brand_sub"))
        self.lbl_project_badge.setText(f"{t('project_label')}: {self.ctx.current_project.name}")
        self.btn_save_proj.setText(t("quick_save"))
        self.btn_lang.setText(t("lang_toggle"))
        self._populate_nav_labels()
        self.statusBar().showMessage(t("ready_status"))

    def _on_project_changed(self, proj) -> None:
        self.lbl_project_badge.setText(f"{self.ctx.i18n.t('project_label')}: {proj.name}")
        self.lbl_top_proj.setText(f"Workspace: {proj.name}")
        self._restore_current_project_state()

    def _collect_state(self) -> dict:
        return {
            "tts": self.page_tts.get_project_state(),
            "active_page": self.nav_list.currentRow(),
        }

    def _save_project_now(self) -> None:
        self.ctx.project_service.save_project_state(self.ctx.current_project, self._collect_state(), is_recovery=False)
        self.ctx.statusMessage.emit(f"Project '{self.ctx.current_project.name}' saved.")

    def _auto_save_recovery(self) -> None:
        if self.ctx.settings.auto_save_projects:
            try:
                self.ctx.project_service.save_project_state(
                    self.ctx.current_project, self._collect_state(), is_recovery=True
                )
            except Exception:
                pass

    def _restore_current_project_state(self) -> None:
        try:
            state = self.ctx.project_service.load_project_state(self.ctx.current_project)
            if state and isinstance(state.get("tts"), dict):
                self.page_tts.restore_project_state(state["tts"])
        except Exception:
            pass

    def _go_tts_with_voice(self, voice) -> None:
        from app.core.models import VoiceCharacterCard

        if isinstance(voice, VoiceCharacterCard):
            self.page_tts.select_voice_card(voice)
        else:
            self.page_tts.select_voice(voice.voice_id)
        self.nav_list.setCurrentRow(self.stack.indexOf(self.page_tts))

    def _go_stt_with_media(self, path: str) -> None:
        self.page_stt.load_media(path)
        self.nav_list.setCurrentRow(self.stack.indexOf(self.page_stt))

    def _go_translator_with_media(self, path: str) -> None:
        self.page_translator.load_media(path)
        self.nav_list.setCurrentRow(self.stack.indexOf(self.page_translator))

    def _go_editor_with_audio(self, path: str) -> None:
        self.page_editor.load_audio(path, push_undo=True)
        self.nav_list.setCurrentRow(self.stack.indexOf(self.page_editor))

    def _go_subtitles_with_audio(self, path: str, script: str) -> None:
        self.page_subtitles.load_audio_and_script(path, script)
        self.nav_list.setCurrentRow(self.stack.indexOf(self.page_subtitles))

    def _go_subtitles_with_segments(self, path: str, segments: list) -> None:
        self.page_subtitles.load_segments(path, segments)
        self.nav_list.setCurrentRow(self.stack.indexOf(self.page_subtitles))

    def closeEvent(self, event: QCloseEvent) -> None:
        # Stop background timers, save project state, free VRAM/models, and optionally clean temp files safely
        try:
            self._autosave_timer.stop()
            self.page_dashboard._timer.stop()
            self.page_tts.render_monitor.stop_polling()
            self.ctx.render_queue.shutdown()
            if self.ctx.settings.auto_save_projects:
                self.ctx.project_service.save_project_state(
                    self.ctx.current_project, self._collect_state(), is_recovery=False
                )
            self.ctx.model_manager.unload_all()
            self.ctx.stt_service.unload()
            self.ctx.translator_service.unload_translator()
            if self.ctx.settings.auto_cleanup_temp:
                self.ctx.settings.clear_temp_files()
        except Exception:
            pass
        super().closeEvent(event)
