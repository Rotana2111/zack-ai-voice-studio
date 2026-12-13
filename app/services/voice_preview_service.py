"""Voice Character Library catalog, Real Engine Discovery, and provider-backed Voice Preview & Comparison Service."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import AppSettings
from app.core.models import (
    GenerationRequest,
    GenerationResult,
    RenderMode,
    VoiceCharacterCard,
    VoiceProfile,
    VoiceSettings,
)
from app.engines.base import BaseTTSEngine, EngineStatus
from app.engines.model_manager import ModelManager
from app.services.cache_manager import file_fingerprint
from app.services.voice_library_service import VoiceLibraryService

logger = logging.getLogger("zack_studio.voice_preview")


PREVIEW_SAMPLES: Dict[str, str] = {
    "Standard": "Welcome to Zack AI Voice Studio. Listen closely to this voice tone, clarity, and pacing before narrating your story.",
    "Khmer": "សួស្តី! នេះគឺជាសំឡេងសាកល្បងសម្រាប់ស្ទូឌីយោនិទានរឿង Zack AI Voice Studio។",
    "English": "Hello! Welcome to Zack AI Voice Studio, your professional local AI voice and audiobook narration suite.",
    "Chinese Mandarin": "你好！欢迎使用 Zack AI 语音工作室，这是一段真实的声音试听示例。",
    "Japanese": "こんにちは！Zack AI ボイススタジオの音声プレビューサンプルです。",
    "Korean": "안녕하세요! Zack AI 보이스 스튜디오의 실제 음성 미리듣기 샘플입니다.",
    "Thai": "สวัสดีครับ นี่คือตัวอย่างเสียงจริงจาก Zack AI Voice Studio",
    "Vietnamese": "Xin chào! Đây là mẫu giọng nói thử nghiệm từ Zack AI Voice Studio.",
}


class VoicePreviewService:
    """Unified Voice Character Catalog, Real Engine Discovery (zero model loading), & cached real-provider previews."""

    def __init__(
        self,
        settings: AppSettings,
        model_manager: ModelManager,
        voice_library: VoiceLibraryService,
    ) -> None:
        self.settings = settings
        self.model_manager = model_manager
        self.voice_library = voice_library
        self.preview_cache_dir = Path(settings.temp_dir) / "preview_cache"
        self.preview_cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _preset_fav_key(engine_id: str, voice_id: str) -> str:
        return f"{engine_id}:{voice_id}"

    def is_preset_favorite(self, engine_id: str, voice_id: str) -> bool:
        favs = set(getattr(self.settings, "favorite_preset_voices", []) or [])
        return self._preset_fav_key(engine_id, voice_id) in favs

    def toggle_favorite(self, card: VoiceCharacterCard) -> bool:
        """Toggle favorite status for either a saved VoiceProfile or a built-in provider preset."""
        if card.source_type == "saved":
            updated = self.voice_library.toggle_favorite(card.voice_id)
            return bool(updated.is_favorite) if updated else False

        key = self._preset_fav_key(card.engine_id, card.voice_id)
        favs = list(getattr(self.settings, "favorite_preset_voices", []) or [])
        if key in favs:
            favs.remove(key)
            now_fav = False
        else:
            favs.append(key)
            now_fav = True
        self.settings.favorite_preset_voices = favs
        self.settings.save()
        return now_fav

    def _engine_availability(self, eng: BaseTTSEngine, *, anchor_locked: bool = False, is_saved: bool = False) -> tuple[bool, str]:
        """Determine honest real-time availability without loading weights into GPU/RAM."""
        installed = eng.is_installed()
        runtime_ok = eng.runtime_package_available()
        if not installed:
            return False, "Weights Not Installed"
        if not runtime_ok:
            return False, f"Runtime Missing ({eng.capabilities.runtime_package})"
        if is_saved:
            return True, "Available (Cloned Profile)"
        if anchor_locked:
            return True, "Available (Anchor Locked)"
        if eng.capabilities.supports_voice_design:
            return True, "Available (Voice Design)"
        return True, "Available (Built-in)"

    def discover_engines(self) -> List[Dict[str, Any]]:
        """Scan ALL registered TTS engines on disk WITHOUT loading any model into VRAM/RAM.

        Reports honest supported languages, real Khmer availability, actual speaker IDs on disk,
        voice cloning requirements, and engine limitations.
        """
        report: List[Dict[str, Any]] = []
        saved_profiles = self.voice_library.list_voices()

        for eng in self.model_manager.list_engines():
            caps = eng.capabilities
            installed = eng.is_installed()
            runtime_ok = eng.runtime_package_available()
            supports_khmer = "Khmer" in caps.verified_languages
            presets = eng.get_preset_voices()
            khmer_presets = [p for p in presets if p.get("language") == "Khmer"]

            # Scan actual disk speaker files where applicable (e.g. Kokoro .pt, Piper .onnx)
            disk_speakers: List[str] = []
            if eng.engine_id == "kokoro":
                vdir = eng.local_model_path / "voices"
                if vdir.exists():
                    disk_speakers = sorted(pt.stem for pt in vdir.glob("*.pt"))
            elif eng.engine_id == "piper_tts" and eng.local_model_path.exists():
                disk_speakers = sorted(fp.stem for fp in eng.local_model_path.rglob("*.onnx"))
            elif eng.engine_id == "voxcpm2" and hasattr(eng, "_anchor_dir"):
                adir = getattr(eng, "_anchor_dir", None)
                if adir and Path(adir).exists():
                    disk_speakers = sorted(fp.stem for fp in Path(adir).glob("*.wav"))

            # Count user-saved profiles belonging to this engine (and Khmer ones specifically)
            eng_profiles = [vp for vp in saved_profiles if vp.engine_id == eng.engine_id]
            khmer_profiles = [vp for vp in eng_profiles if vp.language == "Khmer"]

            # Be 100% honest about fixed pretrained speakers vs Voice-Design presets!
            if eng.engine_id == "voxcpm2":
                fixed_khmer_count = 0
                voice_mode_note = (
                    "0 fixed speaker IDs — uses 30-language Voice Design + Zero-Shot Voice Cloning "
                    f"({len(khmer_presets)} curated Khmer Voice-Design presets with Anchor Lock + "
                    f"{len(khmer_profiles)} saved Khmer cloned profile(s))."
                )
            elif supports_khmer:
                fixed_khmer_count = len([s for s in disk_speakers if "km" in s.lower()])
                voice_mode_note = f"{fixed_khmer_count} local Khmer speaker file(s) discovered on disk."
            else:
                fixed_khmer_count = 0
                voice_mode_note = f"No native Khmer support ({caps.khmer_support_note})."

            ref_req = (
                "3–15s clean mono WAV/MP3 reference audio (consent required)"
                if caps.supports_zero_shot_cloning
                else "Not supported (preset voices only)"
            )
            limitations: List[str] = []
            if not installed:
                limitations.append("Model weights not downloaded locally.")
            if not runtime_ok:
                limitations.append(f"Python package '{caps.runtime_package}' is not installed in .venv.")
            if not supports_khmer:
                limitations.append("Does NOT verify Khmer (km) synthesis.")
            if not caps.commercial_use_allowed:
                limitations.append(f"Non-commercial license ({caps.license_name}).")
            if eng.engine_id == "voxcpm2":
                limitations.append("Requires >=6 GB VRAM for GPU acceleration; Voice-Design presets auto-lock an anchor clip on first run.")

            ready = installed and runtime_ok
            report.append(
                {
                    "engine_id": eng.engine_id,
                    "display_name": caps.display_name,
                    "version": caps.version,
                    "installed": installed,
                    "runtime_available": runtime_ok,
                    "ready": ready,
                    "loaded": eng.status == EngineStatus.READY,
                    "supported_languages": list(caps.verified_languages),
                    "supports_khmer": supports_khmer,
                    "khmer_fixed_speakers_count": fixed_khmer_count,
                    "khmer_voice_design_presets_count": len(khmer_presets) if caps.supports_voice_design else 0,
                    "khmer_saved_profiles_count": len(khmer_profiles),
                    "all_preset_ids": [p["id"] for p in presets if p.get("id")],
                    "discovered_disk_speaker_ids": disk_speakers,
                    "supports_cloning": caps.supports_zero_shot_cloning,
                    "supports_voice_design": caps.supports_voice_design,
                    "reference_audio_requirement": ref_req,
                    "voice_mode_note": voice_mode_note,
                    "limitations": limitations,
                    "availability_summary": (
                        "Ready" if ready else ("Weights Missing" if not installed else f"Install '{caps.runtime_package}'")
                    ),
                }
            )
        return report

    def record_recent_voice(self, voice_id: str, max_items: int = 12) -> None:
        """Persist recently selected voice IDs (most recent first) for quick access."""
        vid = (voice_id or "").strip()
        if not vid:
            return
        rec = [v for v in (getattr(self.settings, "recent_voice_ids", []) or []) if v != vid]
        rec.insert(0, vid)
        self.settings.recent_voice_ids = rec[:max_items]
        self.settings.save()

    def list_recent_voices(self) -> List[VoiceCharacterCard]:
        rec_ids = list(getattr(self.settings, "recent_voice_ids", []) or [])
        if not rec_ids:
            return []
        all_cards = {c.voice_id: c for c in self.list_catalog_voices()}
        return [all_cards[vid] for vid in rec_ids if vid in all_cards]

    def list_catalog_voices(
        self,
        *,
        search: str = "",
        language: str = "All",
        gender: str = "All",
        age_style: str = "All",
        voice_type: str = "All",
        narration_style: str = "All",
        category: str = "All",
        style: str = "All",
        engine_id: str = "",
        favorites_only: bool = False,
        source_filter: str = "all",  # "all", "preset", "saved"
        available_only: bool = False,
    ) -> List[VoiceCharacterCard]:
        """Build unified catalog of all provider voice characters and saved VoiceProfiles without loading models."""
        cards: List[VoiceCharacterCard] = []

        # 1. Saved user voice profiles (cloned & designed)
        if source_filter in ("all", "saved"):
            for vp in self.voice_library.list_voices(engine_id=engine_id):
                try:
                    eng = self.model_manager.get_engine(vp.engine_id)
                    eng_name = eng.capabilities.display_name
                    ref_ok = bool(vp.is_designed or (vp.reference_audio_path and Path(vp.reference_audio_path).exists()))
                    is_avail, avail_txt = self._engine_availability(eng, is_saved=True)
                    if not ref_ok:
                        is_avail = False
                        avail_txt = "Missing Reference Audio"
                except KeyError:
                    eng_name = vp.engine_id
                    is_avail, avail_txt = False, "Unknown Engine"
                cards.append(
                    VoiceCharacterCard(
                        voice_id=vp.voice_id,
                        name=vp.name,
                        engine_id=vp.engine_id,
                        engine_name=eng_name,
                        language=vp.language or "English",
                        gender=vp.gender_presentation or "Unspecified",
                        style=vp.settings.speaking_style or vp.category or "Custom Profile",
                        description=vp.description or ("Voice design profile" if vp.is_designed else "Cloned voice profile"),
                        source_type="saved",
                        is_favorite=bool(vp.is_favorite),
                        reference_audio_path=vp.reference_audio_path or "",
                        voice_prompt=vp.voice_prompt or "",
                        tags=list(vp.tags),
                        age_style="Custom",
                        voice_type="Voice Design Profile" if vp.is_designed else "Cloned Profile",
                        narration_style=vp.category or "Story Narrator",
                        availability_status=avail_txt,
                        is_available=is_avail,
                    )
                )

        # 2. Built-in provider voice characters (from all engines)
        if source_filter in ("all", "preset"):
            for eng in self.model_manager.list_engines():
                if engine_id and eng.engine_id != engine_id:
                    continue
                for pv in eng.get_preset_voices():
                    vid = pv.get("id", "")
                    if not vid:
                        continue
                    anchor_locked = bool(
                        hasattr(eng, "get_preset_anchor_path") and eng.get_preset_anchor_path(vid).exists()
                    )
                    is_avail, avail_txt = self._engine_availability(eng, anchor_locked=anchor_locked, is_saved=False)
                    cards.append(
                        VoiceCharacterCard(
                            voice_id=vid,
                            name=pv.get("name", vid),
                            engine_id=eng.engine_id,
                            engine_name=eng.capabilities.display_name,
                            language=pv.get(
                                "language",
                                eng.capabilities.verified_languages[0] if eng.capabilities.verified_languages else "English",
                            ),
                            gender=pv.get("gender", "Unspecified"),
                            style=pv.get("style", "Natural"),
                            description=pv.get("description") or pv.get("prompt") or f"{eng.capabilities.display_name} preset character",
                            source_type="preset",
                            is_favorite=self.is_preset_favorite(eng.engine_id, vid),
                            voice_prompt=pv.get("prompt", ""),
                            tags=[pv.get("gender", ""), pv.get("style", ""), pv.get("age_style", ""), pv.get("narration_style", "")],
                            age_style=pv.get("age_style", "Adult"),
                            voice_type=pv.get("voice_type", "Voice Design" if eng.capabilities.supports_voice_design else "Built-in Speaker"),
                            narration_style=pv.get("narration_style", "Story Narrator"),
                            availability_status=avail_txt,
                            is_available=is_avail,
                        )
                    )

        # Apply filters
        q = search.strip().lower()
        lang_f = (language or "All").strip().lower()
        gen_f = (gender or "All").strip().lower()
        age_f = (age_style or "All").strip().lower()
        vtype_f = (voice_type or "All").strip().lower()
        narr_f = (narration_style or "All").strip().lower()
        cat_f = (category or "All").strip().lower()
        style_f = (style or "All").strip().lower()

        def _matches_category(card: VoiceCharacterCard, cat: str) -> bool:
            if not cat or cat == "all":
                return True
            hay = f"{card.name} {card.gender} {card.age_style} {card.style} {card.narration_style} {card.description}".lower()
            if cat == "male narrator":
                return card.gender.lower() == "male" and ("narrator" in hay or "story" in hay)
            if cat == "female narrator":
                return card.gender.lower() == "female" and ("narrator" in hay or "story" in hay)
            if cat == "young male":
                return card.gender.lower() == "male" and card.age_style.lower() in ("young", "child")
            if cat == "young female":
                return card.gender.lower() == "female" and card.age_style.lower() in ("young", "child")
            if cat == "mature male":
                return card.gender.lower() == "male" and card.age_style.lower() in ("mature", "elderly")
            if cat == "mature female":
                return card.gender.lower() == "female" and card.age_style.lower() in ("mature", "elderly")
            if cat == "cartoon / character":
                return "cartoon" in hay or "child" in hay or "character" in card.age_style.lower()
            if cat == "storytelling":
                return "story" in hay or "dramatic" in hay or "warm" in hay
            return cat in hay

        filtered: List[VoiceCharacterCard] = []
        for c in cards:
            if available_only and not c.is_available:
                continue
            if favorites_only and not c.is_favorite:
                continue
            if lang_f and lang_f != "all" and c.language.lower() != lang_f:
                continue
            if gen_f and gen_f != "all" and c.gender.lower() != gen_f:
                continue
            if age_f and age_f != "all" and age_f not in c.age_style.lower():
                continue
            if vtype_f and vtype_f != "all" and vtype_f not in c.voice_type.lower():
                continue
            if not _matches_category(c, cat_f):
                continue
            if narr_f and narr_f != "all":
                hay_n = f"{c.narration_style} {c.style} {c.description}".lower()
                if narr_f not in hay_n:
                    continue
            if style_f and style_f != "all":
                hay_style = f"{c.style} {c.narration_style} {c.description} {' '.join(c.tags)}".lower()
                if style_f not in hay_style:
                    continue
            if q:
                hay = (
                    f"{c.name} {c.voice_id} {c.language} {c.gender} {c.age_style} "
                    f"{c.voice_type} {c.narration_style} {c.style} {c.description} {c.engine_name}"
                ).lower()
                if q not in hay:
                    continue
            filtered.append(c)

        # Favorites first, then available engines, then saved profiles, then presets in curated order
        filtered.sort(key=lambda c: (0 if c.is_favorite else 1, 0 if c.is_available else 1, 0 if c.source_type == "saved" else 1))
        return filtered

    def is_valid_voice_id(self, voice_id: str, engine_id: str = "") -> bool:
        """Strictly verify whether a voice_id actually exists in saved profiles or provider presets."""
        vid = (voice_id or "").strip()
        if not vid:
            return False
        if self.voice_library.get_voice(vid) is not None:
            return True
        engines = [self.model_manager.get_engine(engine_id)] if (engine_id and engine_id in self.model_manager._engines) else self.model_manager.list_engines()
        for eng in engines:
            if hasattr(eng, "is_valid_voice_id") and eng.is_valid_voice_id(vid):
                return True
            if any(p.get("id") == vid for p in eng.get_preset_voices()):
                return True
        return False

    def get_card(
        self, voice_id: str, *, engine_id: str = "", source_type: str = ""
    ) -> Optional[VoiceCharacterCard]:
        if not voice_id:
            return None
        # Resolve legacy VoxCPM2 aliases cleanly
        lookup_id = voice_id
        try:
            vox = self.model_manager.get_engine("voxcpm2")
            if hasattr(vox, "resolve_preset_id"):
                resolved = vox.resolve_preset_id(voice_id)
                if resolved:
                    lookup_id = resolved
        except Exception:
            pass
        for c in self.list_catalog_voices(engine_id=engine_id, source_filter=source_type or "all"):
            if c.voice_id == lookup_id or c.voice_id == voice_id:
                return c
        if engine_id:
            for c in self.list_catalog_voices():
                if c.voice_id == lookup_id or c.voice_id == voice_id:
                    return c
        return None

    def get_sample_text(self, preset_key: str = "Standard", fallback_language: str = "English") -> str:
        if preset_key in PREVIEW_SAMPLES:
            return PREVIEW_SAMPLES[preset_key]
        return PREVIEW_SAMPLES.get(fallback_language, PREVIEW_SAMPLES["Standard"])

    def _cache_path(
        self, card: VoiceCharacterCard, text: str, speed: float, language: str
    ) -> Path:
        ref_fp = file_fingerprint(card.reference_audio_path) if card.reference_audio_path else "no_ref"
        raw = f"{card.engine_id}|{card.source_type}|{card.voice_id}|{ref_fp}|{language}|{speed:.2f}|{text.strip()}"
        digest = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:24]
        return self.preview_cache_dir / f"prev_{digest}.wav"

    def generate_preview(
        self,
        card: VoiceCharacterCard,
        *,
        text: str = "",
        speed: float = 1.0,
        language: str = "",
        use_cache: bool = True,
    ) -> GenerationResult:
        """Synthesize a real provider voice preview (never a placeholder tone), with disk caching."""
        if card is None or not self.is_valid_voice_id(card.voice_id, card.engine_id):
            return GenerationResult(
                success=False,
                engine_id=card.engine_id if card else "",
                error_message=f"Invalid or missing voice ID '{getattr(card, 'voice_id', '')}'.",
            )
        eng = self.model_manager.get_engine(card.engine_id)
        target_lang = (language or card.language or "English").strip()
        sample_txt = (text or "").strip() or self.get_sample_text(target_lang, fallback_language=card.language)

        if not eng.supports_language(target_lang):
            return GenerationResult(
                success=False,
                engine_id=eng.engine_id,
                error_message=(
                    f"{eng.capabilities.display_name} does not verify support for '{target_lang}'. "
                    f"Supported languages: {', '.join(eng.capabilities.verified_languages[:8])}."
                ),
            )

        out_wav = self._cache_path(card, sample_txt, speed, target_lang)
        if use_cache and out_wav.exists() and out_wav.stat().st_size > 1000:
            from app.services.audio_processor import AudioProcessor

            y, sr = AudioProcessor.load_audio(out_wav)
            dur = len(y) / float(sr) if sr > 0 else 0.0
            return GenerationResult(
                success=True,
                audio_path=str(out_wav),
                sample_rate=sr,
                duration_sec=round(dur, 3),
                engine_id=eng.engine_id,
                model_version=eng.capabilities.version,
                metadata={"cache_hit": True, "voice_id": card.voice_id},
            )

        if eng.status != EngineStatus.READY:
            if not eng.is_installed():
                return GenerationResult(
                    success=False,
                    engine_id=eng.engine_id,
                    error_message=(
                        f"{eng.capabilities.display_name} weights were not found at:\n"
                        f"{eng.local_model_path}\n\n"
                        "Either download it in AI Models Manager, or open Settings -> AI Models Directory "
                        "to select your existing 'models' folder."
                    ),
                )
            self.model_manager.load_engine(eng.engine_id)

        vp: Optional[VoiceProfile] = None
        vid: Optional[str] = card.voice_id
        if card.source_type == "saved":
            vp = self.voice_library.get_voice(card.voice_id)
            if vp is None:
                return GenerationResult(
                    success=False,
                    engine_id=eng.engine_id,
                    error_message=f"Saved voice profile '{card.voice_id}' was not found.",
                )

        vs = VoiceSettings(
            speed=max(0.5, min(1.8, float(speed))),
            render_mode=RenderMode.FAST.value,
            sample_rate=self.settings.default_sample_rate,
        )
        req = GenerationRequest(
            text=sample_txt,
            engine_id=eng.engine_id,
            language=target_lang,
            voice_id=vid,
            voice_profile=vp,
            voice_prompt=card.voice_prompt,
            settings=vs,
            output_path=str(out_wav),
        )
        res = eng.synthesize(req)
        if res.success:
            res.metadata["cache_hit"] = False
            res.metadata["voice_id"] = card.voice_id
        return res

    def compare_voices(
        self,
        cards: List[VoiceCharacterCard],
        *,
        text: str,
        speed: float = 1.0,
        language: str = "Khmer",
    ) -> List[Dict[str, Any]]:
        """Generate side-by-side comparison previews for up to 4 selected voices using the exact same text."""
        results: List[Dict[str, Any]] = []
        for card in cards[:4]:
            res = self.generate_preview(card, text=text, speed=speed, language=language, use_cache=True)
            results.append(
                {
                    "card": card,
                    "voice_id": card.voice_id,
                    "engine_id": card.engine_id,
                    "engine_name": card.engine_name,
                    "success": res.success,
                    "audio_path": res.audio_path,
                    "duration_sec": res.duration_sec,
                    "cache_hit": bool(res.metadata.get("cache_hit", False)),
                    "error_message": res.error_message,
                }
            )
        return results

    def clear_preview_cache(self) -> int:
        removed = 0
        if self.preview_cache_dir.exists():
            for fp in self.preview_cache_dir.glob("prev_*.wav"):
                try:
                    fp.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed
