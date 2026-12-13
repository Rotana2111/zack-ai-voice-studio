"""Subtitle Studio service: STT/forced alignment, timing shift/scale, Khmer Unicode ASS styling, video burn-in."""

from __future__ import annotations

import json
import logging
import platform
import re
import subprocess
from pathlib import Path
from typing import List, Optional

from app.core.models import SubtitleSegment, SubtitleStyle
from app.core.paths import find_ffmpeg
from app.services.audio_processor import AudioProcessor
from app.services.text_processor import TextProcessor

logger = logging.getLogger("zack_studio.subtitles")


def _fmt_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms, 3600000)
    mins, rem = divmod(rem, 60000)
    secs, ms_part = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms_part:03d}"


def _fmt_vtt_time(seconds: float) -> str:
    return _fmt_srt_time(seconds).replace(",", ".")


def _fmt_ass_time(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    hrs, rem = divmod(cs, 360000)
    mins, rem = divmod(rem, 6000)
    secs, cs_part = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs_part:02d}"


def _hex_to_ass_color(hex_color: str) -> str:
    """Convert #RRGGBB or #AARRGGBB to ASS &HAABBGGRR format."""
    c = hex_color.strip().lstrip("#")
    if len(c) == 6:
        r, g, b = c[0:2], c[2:4], c[4:6]
        return f"&H00{b}{g}{r}".upper()
    if len(c) == 8:
        a, r, g, b = c[0:2], c[2:4], c[4:6], c[6:8]
        return f"&H{a}{b}{g}{r}".upper()
    return "&H00FFFFFF"


def _parse_timestamp(ts: str) -> float:
    ts = ts.strip().replace(",", ".")
    parts = ts.split(":")
    if len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + float(s)
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + float(s)
    return float(ts)


class SubtitleService:
    """Generates, edits, translates, styles, and burns synchronized subtitles (Khmer Unicode ready)."""

    @staticmethod
    def align_audio_with_text(
        audio_path: str | Path,
        text: str,
        *,
        language: str = "English",
        max_segment_sec: float = 6.0,
    ) -> List[SubtitleSegment]:
        """Generate subtitle timestamps from actual audio (WhisperX forced alignment or VAD acoustic alignment)."""
        lines = TextProcessor.split_sentences(text)
        if not lines:
            return []

        try:
            import whisperx  # type: ignore

            device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            audio = whisperx.load_audio(str(audio_path))
            model_a, metadata = whisperx.load_align_model(language_code="en", device=device)
            dur = len(audio) / 16000.0
            approx = [{"text": ln, "start": 0.0, "end": dur} for ln in lines]
            aligned = whisperx.align(approx, model_a, metadata, audio, device, return_char_alignments=False)
            segs = []
            for idx, seg in enumerate(aligned.get("segments", []), start=1):
                segs.append(
                    SubtitleSegment(
                        index=idx,
                        start_sec=round(float(seg["start"]), 3),
                        end_sec=round(float(seg["end"]), 3),
                        text=seg["text"].strip(),
                        confidence=0.95,
                    )
                )
            if segs:
                return segs
        except Exception:
            pass

        wav, sr = AudioProcessor.load_audio(audio_path)
        total_dur = len(wav) / float(sr) if sr > 0 else 0.0
        speech_intervals = AudioProcessor.detect_speech_segments(wav, sr)
        if not speech_intervals:
            speech_intervals = [(0.0, total_dur)]

        total_speech_time = sum(e - s for s, e in speech_intervals)
        if total_speech_time <= 0:
            total_speech_time = max(total_dur, 0.1)

        weights = [max(1, len(re.sub(r"\s+", "", ln))) for ln in lines]
        total_weight = sum(weights)

        def speech_offset_to_wall_time(offset: float) -> float:
            rem = offset
            for s, e in speech_intervals:
                span = e - s
                if rem <= span:
                    return s + rem
                rem -= span
            return speech_intervals[-1][1]

        segments: List[SubtitleSegment] = []
        cum_w = 0.0
        for ln, w in zip(lines, weights):
            t_start = speech_offset_to_wall_time((cum_w / total_weight) * total_speech_time)
            cum_w += w
            t_end = speech_offset_to_wall_time((cum_w / total_weight) * total_speech_time)
            if t_end <= t_start:
                t_end = min(total_dur, t_start + 0.25)

            if max_segment_sec > 0 and (t_end - t_start) > max_segment_sec and len(ln.split()) > 4:
                words = ln.split()
                n_parts = max(2, int((t_end - t_start) // max_segment_sec) + 1)
                per = max(1, len(words) // n_parts)
                span = (t_end - t_start) / n_parts
                for p in range(n_parts):
                    sub_words = words[p * per : (p + 1) * per if p < n_parts - 1 else len(words)]
                    if not sub_words:
                        continue
                    segments.append(
                        SubtitleSegment(
                            index=len(segments) + 1,
                            start_sec=round(t_start + p * span, 3),
                            end_sec=round(t_start + (p + 1) * span, 3),
                            text=" ".join(sub_words),
                            confidence=0.85,
                        )
                    )
            else:
                segments.append(
                    SubtitleSegment(
                        index=len(segments) + 1,
                        start_sec=round(t_start, 3),
                        end_sec=round(t_end, 3),
                        text=ln,
                        confidence=0.85,
                    )
                )
        return segments

    @staticmethod
    def shift_timestamps(segments: List[SubtitleSegment], offset_sec: float) -> List[SubtitleSegment]:
        """Shift all subtitle start/end times by offset_sec (clamped >= 0)."""
        for s in segments:
            s.start_sec = round(max(0.0, s.start_sec + offset_sec), 3)
            s.end_sec = round(max(s.start_sec + 0.1, s.end_sec + offset_sec), 3)
        return segments

    @staticmethod
    def export_subtitles(
        segments: List[SubtitleSegment],
        output_path: str | Path,
        fmt: str = "srt",
        style: Optional[SubtitleStyle] = None,
        use_translated: bool = False,
    ) -> str:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        f = fmt.lower().lstrip(".")

        def _txt(seg: SubtitleSegment) -> str:
            return seg.translated_text.strip() if (use_translated and seg.translated_text.strip()) else seg.text

        if f == "srt":
            blocks = [
                f"{i}\n{_fmt_srt_time(s.start_sec)} --> {_fmt_srt_time(s.end_sec)}\n{_txt(s)}"
                for i, s in enumerate(segments, start=1)
            ]
            out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8-sig")
        elif f == "vtt":
            blocks = ["WEBVTT"] + [
                f"{_fmt_vtt_time(s.start_sec)} --> {_fmt_vtt_time(s.end_sec)}\n{_txt(s)}"
                for s in segments
            ]
            out.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
        elif f == "txt":
            out.write_text("\n".join(_txt(s) for s in segments) + "\n", encoding="utf-8")
        elif f == "json":
            out.write_text(
                json.dumps([s.to_dict() for s in segments], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        elif f == "ass":
            st = style or SubtitleStyle()
            align_map = {"Bottom": 2, "Middle": 5, "Top": 8}
            align = align_map.get(st.position, 2)
            bold_flag = -1 if st.bold else 0
            header = (
                "[Script Info]\n"
                "Title: ZACK AI VOICE STUDIO Subtitles\n"
                "ScriptType: v4.00+\n"
                "WrapStyle: 0\n"
                "PlayResX: 1920\n"
                "PlayResY: 1080\n"
                "ScaledBorderAndShadow: yes\n\n"
                "[V4+ Styles]\n"
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
                "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding\n"
                f"Style: Default,{st.font_name},{st.font_size},{_hex_to_ass_color(st.primary_color)},&H000000FF,"
                f"{_hex_to_ass_color(st.outline_color)},{_hex_to_ass_color(st.back_color)},"
                f"{bold_flag},0,0,0,100,100,0,0,1,{st.outline_width:.1f},{st.shadow_depth:.1f},"
                f"{align},40,40,{st.margin_v},1\n\n"
                "[Events]\n"
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            )
            events = []
            for s in segments:
                clean = _txt(s).replace("\n", "\\N")
                speaker = s.speaker or ""
                events.append(
                    f"Dialogue: 0,{_fmt_ass_time(s.start_sec)},{_fmt_ass_time(s.end_sec)},Default,{speaker},0,0,0,,{clean}"
                )
            out.write_text(header + "\n".join(events) + "\n", encoding="utf-8-sig")
        else:
            raise ValueError(f"Unsupported subtitle format: {fmt}")
        return str(out)

    @staticmethod
    def burn_subtitles_into_video(
        video_path: str | Path,
        ass_or_srt_path: str | Path,
        output_mp4: str | Path,
    ) -> str:
        """Render styled subtitles (including Khmer Unicode via libass) onto MP4 video."""
        out = Path(output_mp4)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Escape Windows drive colon and backslashes for FFmpeg filtergraph
        sub_str = str(Path(ass_or_srt_path).resolve()).replace("\\", "/").replace(":", "\\:")
        flt = f"ass='{sub_str}'" if Path(ass_or_srt_path).suffix.lower() == ".ass" else f"subtitles='{sub_str}'"
        flags = 0x08000000 if platform.system() == "Windows" else 0
        ffmpeg_bin = find_ffmpeg()
        if not ffmpeg_bin:
            raise RuntimeError(
                "FFmpeg is required to burn subtitles into video.\n"
                "Ensure 'ffmpeg\\ffmpeg.exe' exists in the application folder or install FFmpeg (winget install Gyan.FFmpeg)."
            )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(video_path),
                "-vf",
                flt,
                "-c:a",
                "copy",
                str(out),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=flags,
            check=True,
        )
        return str(out)

    @staticmethod
    def import_subtitles(file_path: str | Path) -> List[SubtitleSegment]:
        path = Path(file_path)
        ext = path.suffix.lower()
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        if ext == ".json":
            return [SubtitleSegment.from_dict(x) for x in json.loads(raw)]

        if ext == ".ass":
            segments: List[SubtitleSegment] = []
            for line in raw.splitlines():
                if line.startswith("Dialogue:"):
                    parts = line.split(",", 9)
                    if len(parts) == 10:
                        segments.append(
                            SubtitleSegment(
                                index=len(segments) + 1,
                                start_sec=_parse_timestamp(parts[1]),
                                end_sec=_parse_timestamp(parts[2]),
                                speaker=parts[4].strip(),
                                text=parts[9].replace("\\N", " ").strip(),
                            )
                        )
            return segments

        segments = []
        blocks = re.split(r"\r?\n\r?\n+", raw.strip())
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines or lines[0].startswith("WEBVTT"):
                continue
            ts_idx = 0 if "-->" in lines[0] else (1 if len(lines) > 1 and "-->" in lines[1] else -1)
            if ts_idx < 0:
                continue
            start_s, end_s = [p.strip().split(" ")[0] for p in lines[ts_idx].split("-->")]
            text = " ".join(lines[ts_idx + 1 :])
            segments.append(
                SubtitleSegment(
                    index=len(segments) + 1,
                    start_sec=_parse_timestamp(start_s),
                    end_sec=_parse_timestamp(end_s),
                    text=text,
                )
            )
        return segments

    @staticmethod
    def split_segment(segments: List[SubtitleSegment], index_zero_based: int) -> List[SubtitleSegment]:
        seg = segments[index_zero_based]
        words = seg.text.split()
        if len(words) < 2:
            # Support splitting Khmer/CJK without spaces by character midpoint
            if len(seg.text) < 4:
                return segments
            mid_c = len(seg.text) // 2
            left_txt, right_txt = seg.text[:mid_c], seg.text[mid_c:]
        else:
            mid_w = len(words) // 2
            left_txt, right_txt = " ".join(words[:mid_w]), " ".join(words[mid_w:])
        mid_t = round((seg.start_sec + seg.end_sec) / 2.0, 3)
        first = SubtitleSegment(0, seg.start_sec, mid_t, left_txt, seg.speaker, seg.confidence)
        second = SubtitleSegment(0, mid_t, seg.end_sec, right_txt, seg.speaker, seg.confidence)
        updated = segments[:index_zero_based] + [first, second] + segments[index_zero_based + 1 :]
        for i, item in enumerate(updated, start=1):
            item.index = i
        return updated

    @staticmethod
    def merge_with_next(segments: List[SubtitleSegment], index_zero_based: int) -> List[SubtitleSegment]:
        if index_zero_based >= len(segments) - 1:
            return segments
        a, b = segments[index_zero_based], segments[index_zero_based + 1]
        merged = SubtitleSegment(
            0, a.start_sec, b.end_sec, f"{a.text} {b.text}".strip(), a.speaker, min(a.confidence, b.confidence)
        )
        updated = segments[:index_zero_based] + [merged] + segments[index_zero_based + 2 :]
        for i, item in enumerate(updated, start=1):
            item.index = i
        return updated

    @staticmethod
    def search_and_replace(segments: List[SubtitleSegment], find_text: str, replace_text: str) -> int:
        count = 0
        for seg in segments:
            if find_text in seg.text:
                count += seg.text.count(find_text)
                seg.text = seg.text.replace(find_text, replace_text)
        return count
