"""Permanent Voice Library service with consent enforcement and .zackvoice bundle export/import."""

from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from pathlib import Path
from typing import List, Optional

from app.core.config import AppSettings
from app.core.database import DatabaseManager
from app.core.models import VoiceProfile, VoiceSettings, utc_now_iso


class VoiceLibraryService:
    """Manages permanent, reusable voice templates separately from temporary project files."""

    def __init__(self, settings: AppSettings, db: DatabaseManager) -> None:
        self.settings = settings
        self.db = db
        self.library_dir = Path(settings.voice_library_dir)
        self.library_dir.mkdir(parents=True, exist_ok=True)

    def _voice_asset_dir(self, voice_id: str) -> Path:
        p = self.library_dir / "assets" / voice_id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def save_voice(
        self,
        profile: VoiceProfile,
        *,
        source_reference_audio: Optional[str | Path] = None,
    ) -> VoiceProfile:
        """Save or update a voice template; enforces explicit consent for cloned voices."""
        if not profile.is_designed and not profile.consent_confirmed:
            raise PermissionError(
                "Consent confirmation is required before saving or using a cloned voice."
            )

        if not profile.voice_id:
            profile.voice_id = f"voice_{uuid.uuid4().hex[:10]}"

        if source_reference_audio:
            src = Path(source_reference_audio)
            if src.exists():
                dest = self._voice_asset_dir(profile.voice_id) / f"reference{src.suffix.lower()}"
                if src.resolve() != dest.resolve():
                    shutil.copy2(src, dest)
                profile.reference_audio_path = str(dest)

        if profile.consent_confirmed and not profile.consent_timestamp:
            profile.consent_timestamp = utc_now_iso()
        profile.updated_at = utc_now_iso()

        # Also persist a JSON sidecar in VoiceLibrary for portability/recovery
        meta_path = self._voice_asset_dir(profile.voice_id) / "profile.json"
        meta_path.write_text(
            json.dumps(profile.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.db.upsert_voice_profile(profile)
        return profile

    def list_voices(self, search: str = "", engine_id: str = "", category: str = "") -> List[VoiceProfile]:
        return self.db.list_voice_profiles(search=search, engine_id=engine_id, category=category)

    def get_voice(self, voice_id: str) -> Optional[VoiceProfile]:
        return self.db.get_voice_profile(voice_id)

    def rename_voice(self, voice_id: str, new_name: str) -> Optional[VoiceProfile]:
        v = self.db.get_voice_profile(voice_id)
        if not v:
            return None
        v.name = new_name.strip() or v.name
        return self.save_voice(v)

    def toggle_favorite(self, voice_id: str) -> Optional[VoiceProfile]:
        v = self.db.get_voice_profile(voice_id)
        if not v:
            return None
        v.is_favorite = not v.is_favorite
        return self.save_voice(v)

    def duplicate_voice(self, voice_id: str, new_name: Optional[str] = None) -> Optional[VoiceProfile]:
        orig = self.db.get_voice_profile(voice_id)
        if not orig:
            return None
        new_id = f"voice_{uuid.uuid4().hex[:10]}"
        dup = VoiceProfile.from_dict(orig.to_dict())
        dup.voice_id = new_id
        dup.name = new_name or f"{orig.name} (Copy)"
        dup.created_at = utc_now_iso()
        dup.updated_at = utc_now_iso()
        src_ref = orig.reference_audio_path if orig.reference_audio_path else None
        return self.save_voice(dup, source_reference_audio=src_ref)

    def delete_voice(self, voice_id: str) -> None:
        self.db.delete_voice_profile(voice_id)
        asset_dir = self.library_dir / "assets" / voice_id
        if asset_dir.exists():
            shutil.rmtree(asset_dir, ignore_errors=True)

    def export_voice_bundle(self, voice_id: str, output_zip: str | Path) -> str:
        v = self.db.get_voice_profile(voice_id)
        if not v:
            raise ValueError(f"Voice profile not found: {voice_id}")
        out = Path(output_zip)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("profile.json", json.dumps(v.to_dict(), indent=2, ensure_ascii=False))
            if v.reference_audio_path and Path(v.reference_audio_path).exists():
                ref_path = Path(v.reference_audio_path)
                zf.write(ref_path, arcname=f"reference{ref_path.suffix.lower()}")
        return str(out)

    def import_voice_bundle(self, bundle_zip: str | Path) -> VoiceProfile:
        zf_path = Path(bundle_zip)
        with zipfile.ZipFile(zf_path, "r") as zf:
            data = json.loads(zf.read("profile.json").decode("utf-8"))
            profile = VoiceProfile.from_dict(data)
            profile.voice_id = f"voice_{uuid.uuid4().hex[:10]}"
            asset_dir = self._voice_asset_dir(profile.voice_id)
            for name in zf.namelist():
                if name.startswith("reference"):
                    dest = asset_dir / Path(name).name
                    dest.write_bytes(zf.read(name))
                    profile.reference_audio_path = str(dest)
            return self.save_voice(profile)
