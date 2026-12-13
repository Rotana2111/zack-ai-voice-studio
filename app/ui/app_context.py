"""Shared application context, cache manager, serialized GPU render queue, and cross-page event signals."""

from __future__ import annotations

from PySide6.QtCore import QObject, QThreadPool, Signal

from app.core.config import AppSettings
from app.core.database import DatabaseManager
from app.core.i18n import I18n
from app.core.models import Project
from app.engines.model_manager import ModelManager
from app.services.cache_manager import CacheManager
from app.services.character_narration_service import CharacterNarrationService
from app.services.project_service import ProjectService
from app.services.render_queue import RenderQueueService
from app.services.stt_service import STTService
from app.services.translator_service import TranslatorService
from app.services.voice_library_service import VoiceLibraryService
from app.services.voice_preview_service import VoicePreviewService


class AppContext(QObject):
    """Holds shared backend services, cache manager, GPU render queue, and cross-page navigation."""

    projectChanged = Signal(object)              # Project
    voiceLibraryChanged = Signal()
    engineStatusChanged = Signal()
    historyUpdated = Signal()
    uiLanguageChanged = Signal(str)              # "en" or "km"
    navigateToPage = Signal(int)                 # sidebar index
    openVoiceInTTS = Signal(object)              # VoiceProfile or VoiceCharacterCard
    openAudioInEditor = Signal(str)              # audio_path
    openAudioInSubtitles = Signal(str, str)      # audio_path, script_text
    openSegmentsInSubtitles = Signal(str, list)  # media_path, List[SubtitleSegment]
    openMediaInSTT = Signal(str)                 # media_path
    openMediaInTranslator = Signal(str)          # media_path
    statusMessage = Signal(str)

    def __init__(self, settings: AppSettings) -> None:
        super().__init__()
        self.settings = settings
        self.i18n = I18n(settings.ui_language)
        self.db = DatabaseManager(settings.db_path)
        self.cache_manager = CacheManager()
        self.model_manager = ModelManager(settings, cache_manager=self.cache_manager)
        self.render_queue = RenderQueueService()
        self.voice_library = VoiceLibraryService(settings, self.db)
        self.voice_preview = VoicePreviewService(settings, self.model_manager, self.voice_library)
        self.character_narration = CharacterNarrationService(self.model_manager, self.voice_library)
        self.project_service = ProjectService(settings, self.db)
        self.stt_service = STTService(settings)
        self.translator_service = TranslatorService(settings, self.model_manager, self.stt_service)
        self.thread_pool = QThreadPool.globalInstance()
        self.current_project: Project = self.project_service.get_or_create_default_project()

    def set_current_project(self, project: Project) -> None:
        self.current_project = project
        self.settings.last_project_id = project.project_id
        self.settings.save()
        self.projectChanged.emit(project)

    def set_ui_language(self, lang_code: str) -> None:
        self.i18n.set_language(lang_code)
        self.settings.ui_language = self.i18n.language
        self.settings.save()
        self.uiLanguageChanged.emit(self.i18n.language)
