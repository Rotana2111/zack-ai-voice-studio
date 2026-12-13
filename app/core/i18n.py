"""Bilingual localization (English & Khmer Unicode) for ZACK AI VOICE STUDIO."""

from __future__ import annotations

from typing import Dict

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "en": {
        "app_title": "ZACK AI VOICE STUDIO",
        "brand_sub": "LOCAL AI AUDIO PRODUCTION SUITE",
        "nav_dashboard": "Dashboard",
        "nav_tts": "Text to Speech",
        "nav_library": "Voice Library",
        "nav_characters": "Character Manager",
        "nav_cloning": "Voice Cloning",
        "nav_projects": "Projects & Export",
        "nav_stt": "Speech to Text",
        "nav_translator": "AI Voice Translator",
        "nav_editor": "Audio Editor",
        "nav_subtitles": "Subtitle Studio",
        "nav_batch": "Batch Processing",
        "nav_models": "AI Models Manager",
        "nav_settings": "Settings",
        "project_label": "Project",
        "ready_status": "Ready — Local-First AI Voice Studio",
        "quick_save": "Save Project",
        "lang_toggle": "EN / ខ្មែរ",
        "dashboard_title": "Studio Dashboard",
        "kpi_generated": "Total Generated Audio",
        "kpi_voices": "Saved Voice Profiles",
        "kpi_projects": "Studio Projects",
        "kpi_engine": "Active AI Engine",
        "hw_section": "System & Hardware Telemetry",
        "quick_actions": "Quick Production Actions",
        "recent_projects": "Recent Projects",
        "recent_history": "Recent Generation History",
        "tts_title": "Text to Speech Studio",
        "cloning_title": "AI Voice Cloning Studio",
        "library_title": "Khmer & Multilingual Voice Library",
        "characters_title": "Character Manager (Multi-Voice Cast)",
        "stt_title": "Speech to Text Studio",
        "translator_title": "AI Voice Translator & Dubbing",
        "editor_title": "Multi-Track Audio Editor",
        "subtitles_title": "Subtitle Studio",
        "batch_title": "Batch Processing Queue",
        "models_title": "AI Models Manager",
        "projects_title": "History, Projects & Export Center",
        "settings_title": "Studio Settings",
    },
    "km": {
        "app_title": "ZACK AI VOICE STUDIO",
        "brand_sub": "ស្ទូឌីយោផលិតសំឡេង AI ក្នុងម៉ាស៊ីន",
        "nav_dashboard": "ផ្ទាំងគ្រប់គ្រង",
        "nav_tts": "អត្ថបទទៅជាសំឡេង (TTS)",
        "nav_library": "បណ្ណាល័យសំឡេងខ្មែរ",
        "nav_characters": "គ្រប់គ្រងតួអង្គសំឡេង",
        "nav_cloning": "ចម្លងសំឡេង AI",
        "nav_projects": "គម្រោង និង នាំចេញ",
        "nav_stt": "សំឡេងទៅជាអត្ថបទ (STT)",
        "nav_translator": "បកប្រែសំឡេង AI",
        "nav_editor": "កាត់តសំឡេង",
        "nav_subtitles": "ស្ទូឌីយោចំណងជើងរង",
        "nav_batch": "ដំណើរការជាក្រុម",
        "nav_models": "គ្រប់គ្រងម៉ូដែល AI",
        "nav_settings": "ការកំណត់",
        "project_label": "គម្រោង",
        "ready_status": "រួចរាល់ — ស្ទូឌីយោសំឡេង AI ក្នុងម៉ាស៊ីន",
        "quick_save": "រក្សាទុកគម្រោង",
        "lang_toggle": "ខ្មែរ / EN",
        "dashboard_title": "ផ្ទាំងគ្រប់គ្រងស្ទូឌីយោ",
        "kpi_generated": "សំឡេងបានបង្កើតសរុប",
        "kpi_voices": "ទម្រង់សំឡេងបានរក្សាទុក",
        "kpi_projects": "គម្រោងស្ទូឌីយោ",
        "kpi_engine": "ម៉ាស៊ីន AI សកម្ម",
        "hw_section": "ស្ថានភាពប្រព័ន្ធ និង Hardware",
        "quick_actions": "សកម្មភាពផលិតរហ័ស",
        "recent_projects": "គម្រោងថ្មីៗ",
        "recent_history": "ប្រវត្តិការបង្កើតថ្មីៗ",
        "tts_title": "ស្ទូឌីយោអត្ថបទទៅជាសំឡេង",
        "cloning_title": "ស្ទូឌីយោចម្លងសំឡេង AI",
        "library_title": "បណ្ណាល័យសំឡេងខ្មែរ និង ពហុភាសា",
        "characters_title": "គ្រប់គ្រងតួអង្គសំឡេង (ពហុសំឡេង)",
        "stt_title": "ស្ទូឌីយោសំឡេងទៅជាអត្ថបទ",
        "translator_title": "បកប្រែ និង បញ្ចូលសំឡេង AI",
        "editor_title": "កម្មវិធីកាត់តសំឡេងពហុផ្លូវ",
        "subtitles_title": "ស្ទូឌីយោចំណងជើងរង",
        "batch_title": "ដំណើរការបង្កើតជាក្រុម",
        "models_title": "គ្រប់គ្រងម៉ូដែល AI",
        "projects_title": "ប្រវត្តិ គម្រោង និង នាំចេញ",
        "settings_title": "ការកំណត់ស្ទូឌីយោ",
    },
}


class I18n:
    """Lightweight translator supporting English ('en') and Khmer ('km')."""

    def __init__(self, language: str = "en") -> None:
        self._lang = language if language in TRANSLATIONS else "en"

    @property
    def language(self) -> str:
        return self._lang

    def set_language(self, language: str) -> None:
        self._lang = language if language in TRANSLATIONS else "en"

    def t(self, key: str, default: str = "") -> str:
        table = TRANSLATIONS.get(self._lang, TRANSLATIONS["en"])
        if key in table:
            return table[key]
        return TRANSLATIONS["en"].get(key, default or key)
