"""Central Export Center: multi-file export for Audio, Text, Subtitles, and MP4 Video with naming templates."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional

from app.core.models import SubtitleSegment, SubtitleStyle
from app.services.audio_processor import AudioProcessor
from app.services.subtitle_service import SubtitleService
from app.services.text_processor import TextProcessor


def render_export_filename(
    template: str,
    *,
    project: str = "Studio",
    name: str = "output",
    index: int = 1,
    ext: str = "wav",
) -> str:
    """Resolve naming template like '{project}_{name}_{date}_{index}' safely for Windows paths."""
    date_str = datetime.now().strftime("%Y%m%d")
    time_str = datetime.now().strftime("%H%M%S")
    safe_proj = re.sub(r'[<>:"/\\|?*\s]+', "_", project.strip() or "Studio")
    safe_name = re.sub(r'[<>:"/\\|?*\s]+', "_", name.strip() or "output")
    rendered = (
        template.replace("{project}", safe_proj)
        .replace("{name}", safe_name)
        .replace("{date}", date_str)
        .replace("{time}", time_str)
        .replace("{index}", f"{index:03d}")
    )
    rendered = re.sub(r'[<>:"/\\|?*]+', "_", rendered).strip("_.") or f"export_{index:03d}"
    clean_ext = ext.lower().lstrip(".")
    return f"{rendered}.{clean_ext}"


class ExportService:
    """Handles batch and single export for Audio (MP3/WAV/FLAC/OGG/M4A), Text (TXT/DOCX/PDF/JSON), Subtitles, Video."""

    @staticmethod
    def batch_export_audio(
        input_files: List[str | Path],
        output_dir: str | Path,
        *,
        fmt: str = "wav",
        sample_rate: int = 48000,
        channels: int = 1,
        bitrate: str = "192k",
        naming_template: str = "{project}_{name}_{index}",
        project_name: str = "Studio",
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> List[str]:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        outputs: List[str] = []
        total = max(1, len(input_files))
        for idx, src in enumerate(input_files, start=1):
            sp = Path(src)
            if not sp.exists():
                continue
            fname = render_export_filename(
                naming_template,
                project=project_name,
                name=sp.stem,
                index=idx,
                ext=fmt,
            )
            dst = out_root / fname
            exported = AudioProcessor.export_audio(
                sp,
                dst,
                fmt=fmt,
                sample_rate=sample_rate,
                channels=channels,
                bitrate=bitrate,
            )
            outputs.append(exported)
            if progress_cb:
                progress_cb(int((idx / total) * 100), f"Exported {fname}")
        return outputs

    @staticmethod
    def export_text_document(
        text: str,
        output_dir: str | Path,
        *,
        fmt: str = "txt",
        naming_template: str = "{project}_{name}_{date}",
        project_name: str = "Studio",
        name: str = "transcript",
    ) -> str:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        fname = render_export_filename(naming_template, project=project_name, name=name, ext=fmt)
        return TextProcessor.export_text(text, out_root / fname, fmt=fmt, title=f"{project_name} - {name}")

    @staticmethod
    def export_subtitles_bundle(
        segments: List[SubtitleSegment],
        output_dir: str | Path,
        *,
        formats: List[str],
        style: Optional[SubtitleStyle] = None,
        naming_template: str = "{project}_{name}_{date}",
        project_name: str = "Studio",
        name: str = "subtitles",
    ) -> List[str]:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        paths: List[str] = []
        for fmt in formats:
            fname = render_export_filename(naming_template, project=project_name, name=name, ext=fmt)
            paths.append(SubtitleService.export_subtitles(segments, out_root / fname, fmt=fmt, style=style))
        return paths

    @staticmethod
    def export_video_with_audio(
        video_path: str | Path,
        audio_path: str | Path,
        output_path: str | Path,
    ) -> str:
        return AudioProcessor.mux_audio_into_video(video_path, audio_path, output_path)
