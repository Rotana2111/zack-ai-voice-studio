"""Domain models and shared data structures for ZACK AI VOICE STUDIO."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class EngineId(str, Enum):
    VOXCPM2 = "voxcpm2"
    COSYVOICE3 = "cosyvoice3"
    F5_TTS = "f5_tts"
    XTTS_V2 = "xtts_v2"
    PIPER_TTS = "piper_tts"
    KOKORO = "kokoro"
    QWEN3_TTS = "qwen3_tts"
    ZONOS3_MINI = "zonos3_mini"


class RenderMode(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    HIGH_QUALITY = "high_quality"


class NarrationMode(str, Enum):
    SINGLE_VOICE = "single_voice"
    MULTI_VOICE = "multi_voice"


RENDER_MODE_PRESETS: Dict[str, Dict[str, Any]] = {
    RenderMode.FAST.value: {
        "label": "Fast Mode",
        "inference_timesteps": 6,
        "max_chunk_chars": 520,
        "retry_badcase": False,
        "crossfade_ms": 15,
        "description": "Fastest GPU rendering with 6 diffusion steps, larger chunks, and minimal overhead.",
    },
    RenderMode.BALANCED.value: {
        "label": "Balanced Mode (Recommended)",
        "inference_timesteps": 10,
        "max_chunk_chars": 420,
        "retry_badcase": True,
        "crossfade_ms": 25,
        "description": "Official 10-step diffusion quality with optimal speed and natural prosody.",
    },
    RenderMode.HIGH_QUALITY.value: {
        "label": "High Quality Mode",
        "inference_timesteps": 14,
        "max_chunk_chars": 340,
        "retry_badcase": True,
        "crossfade_ms": 30,
        "description": "Maximum acoustic detail with 14 diffusion steps and finer phrasing chunks.",
    },
}


class RenderStage(str, Enum):
    LOADING_MODEL = "1. Loading Model"
    PROCESSING_TEXT = "2. Processing Text"
    EXTRACTING_FEATURES = "3. Extracting Voice Features"
    AI_GENERATION = "4. AI Voice Generation"
    AUDIO_PROCESSING = "5. Audio Processing"
    MERGING_AUDIO = "6. Merging Audio"
    EXPORTING_AUDIO = "7. Exporting Audio"
    COMPLETED = "8. Completed"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class ModelCategory(str, Enum):
    TTS = "TTS / Cloning"
    STT = "Speech-to-Text"
    VAD = "Voice Activity Detection"
    TRANSLATION = "Translation"


class EmotionPreset(str, Enum):
    NEUTRAL = "Neutral"
    HAPPY = "Happy"
    SAD = "Sad"
    ANGRY = "Angry"
    EXCITED = "Excited"
    CALM = "Calm"
    PROFESSIONAL = "Professional"
    DOCUMENTARY = "Documentary"
    STORYTELLING = "Storytelling"
    NEWS_PRESENTER = "News presenter"
    FRIENDLY = "Friendly"
    DRAMATIC = "Dramatic"
    WHISPERING = "Whispering"
    CHEERFUL = "Cheerful"


SUPPORTED_LANGUAGES: List[str] = [
    "English",
    "Khmer",
    "Chinese Mandarin",
    "Japanese",
    "Korean",
    "Thai",
    "Vietnamese",
    "Indonesian",
    "Malay",
    "Filipino",
    "Burmese",
    "Lao",
    "Hindi",
    "Arabic",
    "French",
    "German",
    "Spanish",
    "Portuguese",
    "Italian",
    "Russian",
    "Turkish",
    "Dutch",
    "Swedish",
    "Danish",
    "Norwegian",
    "Finnish",
    "Greek",
    "Polish",
    "Hebrew",
    "Swahili",
]


LANGUAGE_ISO_CODES: Dict[str, str] = {
    "English": "en",
    "Khmer": "km",
    "Chinese Mandarin": "zh",
    "Japanese": "ja",
    "Korean": "ko",
    "Thai": "th",
    "Vietnamese": "vi",
    "Indonesian": "id",
    "Malay": "ms",
    "Filipino": "tl",
    "Burmese": "my",
    "Lao": "lo",
    "Hindi": "hi",
    "Arabic": "ar",
    "French": "fr",
    "German": "de",
    "Spanish": "es",
    "Portuguese": "pt",
    "Italian": "it",
    "Russian": "ru",
    "Turkish": "tr",
    "Dutch": "nl",
    "Swedish": "sv",
    "Danish": "da",
    "Norwegian": "no",
    "Finnish": "fi",
    "Greek": "el",
    "Polish": "pl",
    "Hebrew": "he",
    "Swahili": "sw",
}

ISO_TO_LANGUAGE: Dict[str, str] = {v: k for k, v in LANGUAGE_ISO_CODES.items()}


@dataclass
class VoiceSettings:
    speed: float = 1.0
    pitch: float = 0.0
    volume: float = 1.0
    emotion: str = EmotionPreset.NEUTRAL.value
    speaking_style: str = "Natural"
    accent: str = ""
    pause_ms: int = 250
    crossfade_ms: int = 25
    sample_rate: int = 48000
    # Voice cloning & rendering profile controls
    render_mode: str = RenderMode.BALANCED.value
    max_chunk_chars: int = 420
    similarity: float = 0.80        # 0.0 - 1.0 (maps to CFG / guidance)
    speaker_consistency: float = 0.85
    naturalness: float = 0.80
    emotion_preservation: float = 0.70
    pronunciation_accuracy: float = 0.85

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceSettings":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class VoiceProfile:
    voice_id: str
    name: str
    description: str
    engine_id: str
    model_version: str
    language: str = "English"
    accent: str = ""
    gender_presentation: str = ""
    category: str = "General"
    reference_audio_path: str = ""
    reference_transcript: str = ""
    thumbnail_path: str = ""
    voice_prompt: str = ""
    settings: VoiceSettings = field(default_factory=VoiceSettings)
    tags: List[str] = field(default_factory=list)
    consent_confirmed: bool = False
    consent_note: str = ""
    consent_timestamp: str = ""
    is_favorite: bool = False
    is_designed: bool = False
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["settings"] = self.settings.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VoiceProfile":
        d = dict(data)
        if isinstance(d.get("settings"), dict):
            d["settings"] = VoiceSettings.from_dict(d["settings"])
        elif d.get("settings") is None:
            d["settings"] = VoiceSettings()
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class Project:
    project_id: str
    name: str
    root_path: str
    description: str = ""
    default_engine: str = EngineId.VOXCPM2.value
    default_language: str = "English"
    default_voice_id: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Project":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class SentenceItem:
    """Represents one editable sentence or dialogue segment for selective regeneration."""

    index: int
    text: str
    audio_path: str = ""
    duration_sec: float = 0.0
    status: str = "Pending"  # Pending, Generated, Modified, Error
    engine_id: str = ""
    voice_name: str = ""
    voice_id: str = ""
    character_name: str = "Narrator"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SentenceItem":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class VoiceCharacterCard:
    """Unified voice character catalog entry (built-in provider preset or saved VoiceProfile)."""

    voice_id: str
    name: str
    engine_id: str
    engine_name: str
    language: str = "English"
    gender: str = "Unspecified"
    style: str = "Natural"
    description: str = ""
    source_type: str = "preset"  # "preset" or "saved"
    is_favorite: bool = False
    reference_audio_path: str = ""
    voice_prompt: str = ""
    tags: List[str] = field(default_factory=list)
    age_style: str = "Adult"  # Child, Young, Adult, Mature, Elderly, Character
    voice_type: str = "Voice Design"  # Voice Design, Cloned Profile, Built-in Speaker
    narration_style: str = "Story Narrator"
    availability_status: str = "Available"
    is_available: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CharacterAssignment:
    """Persistent character-to-voice mapping for Multi-Voice narration projects."""

    character_name: str
    voice_id: str = ""
    voice_name: str = ""
    engine_id: str = EngineId.VOXCPM2.value
    source_type: str = "preset"  # "preset" or "saved"
    reference_audio_path: str = ""
    notes: str = ""

    @property
    def is_assigned(self) -> bool:
        return bool(self.voice_id.strip())

    @property
    def status_label(self) -> str:
        return "Assigned" if self.is_assigned else "Unassigned"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CharacterAssignment":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class DialogueBlock:
    """One ordered dialogue or narration segment bound to a specific character & voice."""

    index: int
    character_name: str
    text: str
    voice_id: str = ""
    voice_name: str = ""
    engine_id: str = ""
    source_type: str = "preset"
    audio_path: str = ""
    duration_sec: float = 0.0
    status: str = "Pending"  # Pending, Generated, Modified, Error, Unassigned

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DialogueBlock":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class GenerationRequest:
    text: str
    engine_id: str
    language: str = "English"
    voice_id: Optional[str] = None
    voice_profile: Optional[VoiceProfile] = None
    voice_prompt: str = ""
    settings: VoiceSettings = field(default_factory=VoiceSettings)
    output_path: Optional[str] = None
    project_id: Optional[str] = None


@dataclass
class GenerationResult:
    success: bool
    audio_path: str = ""
    sample_rate: int = 48000
    duration_sec: float = 0.0
    engine_id: str = ""
    model_version: str = ""
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WordTimestamp:
    word: str
    start_sec: float
    end_sec: float
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WordTimestamp":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class SubtitleSegment:
    index: int
    start_sec: float
    end_sec: float
    text: str
    speaker: str = ""
    confidence: float = 1.0
    translated_text: str = ""
    words: List[WordTimestamp] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["words"] = [w.to_dict() if isinstance(w, WordTimestamp) else w for w in self.words]
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubtitleSegment":
        d = dict(data)
        raw_words = d.get("words") or []
        d["words"] = [
            w if isinstance(w, WordTimestamp) else WordTimestamp.from_dict(w)
            for w in raw_words
            if isinstance(w, (dict, WordTimestamp))
        ]
        valid = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class SubtitleStyle:
    font_name: str = "Khmer OS Siemreap"
    font_size: int = 24
    primary_color: str = "#FFFFFF"
    outline_color: str = "#000000"
    back_color: str = "#80000000"
    outline_width: float = 2.0
    shadow_depth: float = 1.0
    position: str = "Bottom"  # Top, Middle, Bottom
    margin_v: int = 28
    bold: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SubtitleStyle":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class AudioAnalysisResult:
    duration_sec: float
    sample_rate: int
    channels: int
    peak_db: float
    rms_db: float
    snr_estimate_db: float
    clipping_ratio: float
    has_clipping: bool
    speech_ratio: float
    noise_level: str  # "Low", "Moderate", "High"
    quality_score: int  # 0-100
    speech_segments: List[tuple[float, float]] = field(default_factory=list)
    recommended_segment: Optional[tuple[float, float]] = None
    notes: List[str] = field(default_factory=list)


@dataclass
class BatchTask:
    task_id: str
    source_file: str
    voice_id: str
    voice_name: str
    engine_id: str
    language: str
    export_format: str = "wav"
    output_dir: str = ""
    output_file: str = ""
    progress: int = 0
    status: str = "Pending"  # Pending, Running, Completed, Failed, Paused, Cancelled
    error_message: str = ""


@dataclass
class EngineCapabilities:
    engine_id: str
    display_name: str
    version: str
    repo_id: str
    license_name: str
    license_verified: bool
    native_sample_rate: int
    supports_zero_shot_cloning: bool
    supports_cross_lingual_cloning: bool
    supports_voice_design: bool
    supports_emotion_control: bool
    supports_speed_control: bool
    verified_languages: List[str]
    min_vram_gb: float
    min_ram_gb: float
    description: str
    requires_explicit_license_check: bool = False
    commercial_use_allowed: bool = True
    estimated_size_gb: float = 1.0
    runtime_package: str = ""
    category: str = ModelCategory.TTS.value
    khmer_support_note: str = "Not verified for Khmer"
