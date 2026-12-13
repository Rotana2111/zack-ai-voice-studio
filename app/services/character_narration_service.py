"""Single-Voice & Multi-Voice Character Narration Engine (Zero Random Voice Assignment)."""

from __future__ import annotations

import logging
import re
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from app.core.models import (
    CharacterAssignment,
    DialogueBlock,
    GenerationRequest,
    GenerationResult,
    NarrationMode,
    RenderStage,
    SubtitleSegment,
    VoiceProfile,
    VoiceSettings,
)
from app.engines.base import EngineStatus
from app.engines.model_manager import ModelManager
from app.services.audio_processor import AudioProcessor
from app.services.subtitle_service import SubtitleService
from app.services.text_processor import TextProcessor
from app.services.voice_library_service import VoiceLibraryService

logger = logging.getLogger("zack_studio.character_narration")

# Matches `[NARRATOR]`, `[FATHER]`, `[DARA]`, `[ដារ៉ា]`, or `NARRATOR: text`
_BRACKET_HEADER_RE = re.compile(r"^\s*\[([^\[\]\r\n]{1,48})\]\s*(.*)$")
_COLON_PREFIX_RE = re.compile(r"^\s*([A-Z][A-Z0-9 _-]{1,28})\s*:\s*(.+)$")

# Quoted dialogue spans (Khmer «...», curly “...”, straight "...")
_QUOTE_RE = re.compile(r"(«[^»]+»|“[^”]+”|\"[^\"]+\")")


def normalize_character_name(raw: str) -> str:
    """Normalize bracketed tags like `NARRATOR` -> `Narrator`, `DARA` -> `Dara`, preserving Khmer/custom names."""
    clean = " ".join((raw or "").strip().split())
    if not clean:
        return "Narrator"
    if clean.isascii() and clean.isupper():
        return clean.title()
    return clean


class CharacterNarrationService:
    """Deterministic Single-Voice & Multi-Voice narration orchestrator.

    Guarantees:
    - Single Voice mode (default): every paragraph, sentence, and chunk inherits the exact same selected voice ID.
    - Multi-Voice mode: every character consistently uses their explicitly assigned voice ID.
    - Never randomly assigns or switches voices.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        voice_library: VoiceLibraryService,
    ) -> None:
        self.model_manager = model_manager
        self.voice_library = voice_library

    @staticmethod
    def parse_script(text: str, mode: str = NarrationMode.SINGLE_VOICE.value) -> List[DialogueBlock]:
        """Parse raw script into ordered DialogueBlocks while preserving exact paragraph & sentence order."""
        raw = (text or "").strip()
        if not raw:
            return []

        if mode != NarrationMode.MULTI_VOICE.value:
            # Mode A: Single Voice — strip any stray [TAG] headers? No, preserve user text as-is per paragraph!
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", raw) if p.strip()]
            if not paragraphs:
                paragraphs = [raw]
            return [
                DialogueBlock(index=i, character_name="Narrator", text=p, status="Pending")
                for i, p in enumerate(paragraphs, start=1)
            ]

        # Mode B: Multi-Voice — parse [CHARACTER] and CHARACTER: blocks cleanly
        blocks: List[DialogueBlock] = []
        current_char = "Narrator"
        buf_lines: List[str] = []

        def _flush() -> None:
            joined = "\n".join(line for line in buf_lines if line.strip()).strip()
            if joined:
                blocks.append(
                    DialogueBlock(
                        index=len(blocks) + 1,
                        character_name=current_char,
                        text=joined,
                        status="Pending",
                    )
                )
            buf_lines.clear()

        for raw_line in raw.splitlines():
            line = raw_line.strip()
            if not line:
                # Preserve paragraph boundary inside same speaker by flushing if buffer non-empty
                if buf_lines:
                    _flush()
                continue

            m_br = _BRACKET_HEADER_RE.match(line)
            if m_br:
                _flush()
                current_char = normalize_character_name(m_br.group(1))
                inline_rest = m_br.group(2).strip()
                if inline_rest:
                    buf_lines.append(inline_rest)
                continue

            m_col = _COLON_PREFIX_RE.match(line)
            if m_col:
                _flush()
                current_char = normalize_character_name(m_col.group(1))
                buf_lines.append(m_col.group(2).strip())
                continue

            buf_lines.append(line)

        _flush()
        return blocks

    @staticmethod
    def format_blocks_to_script(blocks: List[DialogueBlock]) -> str:
        """Render DialogueBlocks back into canonical `[CHARACTER]\\ntext` script format."""
        parts: List[str] = []
        for b in blocks:
            tag = b.character_name.upper() if b.character_name.isascii() else b.character_name
            parts.append(f"[{tag}]\n{b.text.strip()}")
        return "\n\n".join(parts)

    @staticmethod
    def extract_characters(blocks: List[DialogueBlock]) -> List[str]:
        """Return unique character names in exact first-appearance order."""
        seen: set[str] = set()
        ordered: List[str] = []
        for b in blocks:
            cname = normalize_character_name(b.character_name)
            if cname not in seen:
                seen.add(cname)
                ordered.append(cname)
        return ordered

    @staticmethod
    def detect_speakers_for_review(text: str) -> Tuple[str, List[str]]:
        """Analyze a plain story (Khmer or English) and propose `[CHARACTER]` blocks for user confirmation.

        NOTE: This NEVER assigns voices automatically — the user must review the proposed script
        and manually assign voices to each detected character before generating audio.
        """
        raw = (text or "").strip()
        if not raw:
            return "", []

        # If script already has [CHARACTER] tags, just extract characters without rewriting
        existing_blocks = CharacterNarrationService.parse_script(raw, NarrationMode.MULTI_VOICE.value)
        existing_chars = CharacterNarrationService.extract_characters(existing_blocks)
        if len(existing_chars) > 1 or _BRACKET_HEADER_RE.search(raw):
            return raw, existing_chars

        # Heuristic attribution cues (Khmer + English)
        khmer_roles = [
            ("ឪពុក", "Father"),
            ("ប៉ា", "Father"),
            ("ម្តាយ", "Mother"),
            ("ម៉ាក់", "Mother"),
            ("ដារ៉ា", "Dara"),
            ("គ្រូ", "Teacher"),
            ("កូន", "Child"),
        ]
        english_roles = [
            (r"\b(father|dad)\b", "Father"),
            (r"\b(mother|mom)\b", "Mother"),
            (r"\b(dara)\b", "Dara"),
            (r"\b(teacher)\b", "Teacher"),
        ]

        def _guess_speaker_from_context(context: str, prev_speaker: str) -> str:
            low = context.lower()
            # Check explicit Khmer character cues closest to the end of the context
            best_pos = -1
            best_name = ""
            for kw, role in khmer_roles:
                pos = context.rfind(kw)
                if pos > best_pos:
                    best_pos = pos
                    best_name = role
            if best_name:
                return best_name
            for pat, role in english_roles:
                matches = list(re.finditer(pat, low))
                if matches and matches[-1].start() > best_pos:
                    best_pos = matches[-1].start()
                    best_name = role
            if best_name:
                return best_name
            # Generic English `"..." said Name` or `Name said, "..."`
            m_en = re.search(r"\b([A-Z][a-z]{2,18})\s+(?:said|asked|replied|whispered|shouted|answered)\b", context)
            if m_en:
                return m_en.group(1)
            return prev_speaker if prev_speaker != "Narrator" else "Character 1"

        proposed: List[DialogueBlock] = []
        last_speaker = "Narrator"
        for para in [p.strip() for p in re.split(r"\n+", raw) if p.strip()]:
            quotes = list(_QUOTE_RE.finditer(para))
            if not quotes:
                # Track mentioned character for upcoming dialogue paragraph
                ctx_guess = _guess_speaker_from_context(para, "Narrator")
                if ctx_guess not in ("Narrator", "Character 1"):
                    last_speaker = ctx_guess
                proposed.append(DialogueBlock(len(proposed) + 1, "Narrator", para))
                continue

            cursor = 0
            for qm in quotes:
                before = para[cursor : qm.start()].strip()
                if before:
                    proposed.append(DialogueBlock(len(proposed) + 1, "Narrator", before))
                    ctx_guess = _guess_speaker_from_context(before, last_speaker)
                    if ctx_guess != "Narrator":
                        last_speaker = ctx_guess
                q_text = qm.group(0).strip()
                # Strip outer quote marks so TTS reads cleanly
                inner = q_text.strip("«»“”\" ").strip()
                if inner:
                    proposed.append(DialogueBlock(len(proposed) + 1, last_speaker, inner))
                cursor = qm.end()
            after = para[cursor:].strip()
            if after:
                proposed.append(DialogueBlock(len(proposed) + 1, "Narrator", after))

        tagged = CharacterNarrationService.format_blocks_to_script(proposed)
        chars = CharacterNarrationService.extract_characters(proposed)
        return tagged, chars

    @staticmethod
    def validate_assignments(
        blocks: List[DialogueBlock],
        characters: Dict[str, CharacterAssignment],
        *,
        mode: str,
        single_voice_id: str = "",
        single_voice_name: str = "",
        single_engine_id: str = "",
        single_source_type: str = "preset",
        voice_validator: Optional[Callable[[str, str], bool]] = None,
    ) -> Tuple[bool, List[str], List[DialogueBlock]]:
        """Validate voice assignments strictly — NEVER assigns a random fallback voice or accepts invalid IDs."""
        if not blocks:
            return False, ["(Empty Script)"], []

        bound: List[DialogueBlock] = []
        if mode != NarrationMode.MULTI_VOICE.value:
            if not single_voice_id.strip():
                return False, ["Narrator (No voice selected)"], []
            if voice_validator is not None and not voice_validator(single_voice_id.strip(), single_engine_id):
                return False, [f"Narrator (Invalid or missing voice ID: '{single_voice_id}')"], []
            for idx, b in enumerate(blocks, start=1):
                bound.append(
                    DialogueBlock(
                        index=idx,
                        character_name="Narrator",
                        text=b.text,
                        voice_id=single_voice_id,
                        voice_name=single_voice_name or single_voice_id,
                        engine_id=single_engine_id,
                        source_type=single_source_type,
                        status="Pending",
                    )
                )
            return True, [], bound

        # Multi-Voice validation: EVERY character used in script must have a valid assigned voice
        missing: List[str] = []
        char_lookup = {normalize_character_name(k): v for k, v in characters.items()}
        for idx, b in enumerate(blocks, start=1):
            cname = normalize_character_name(b.character_name)
            assign = char_lookup.get(cname)
            vid = (b.voice_id or (assign.voice_id if assign else "")).strip()
            vname = (b.voice_name or (assign.voice_name if assign else "")).strip()
            eid = (b.engine_id or (assign.engine_id if assign else "")).strip()
            stype = b.source_type if b.voice_id else (assign.source_type if assign else "preset")
            if not vid:
                if cname not in missing:
                    missing.append(cname)
                bound.append(
                    DialogueBlock(
                        index=idx,
                        character_name=cname,
                        text=b.text,
                        voice_id="",
                        voice_name="",
                        engine_id=eid,
                        source_type=stype,
                        status="Unassigned",
                    )
                )
            elif voice_validator is not None and not voice_validator(vid, eid):
                err_tag = f"{cname} (Invalid voice ID: '{vid}')"
                if err_tag not in missing:
                    missing.append(err_tag)
                bound.append(
                    DialogueBlock(
                        index=idx,
                        character_name=cname,
                        text=b.text,
                        voice_id=vid,
                        voice_name=vname or vid,
                        engine_id=eid,
                        source_type=stype,
                        status="Invalid Voice",
                    )
                )
            else:
                bound.append(
                    DialogueBlock(
                        index=idx,
                        character_name=cname,
                        text=b.text,
                        voice_id=vid,
                        voice_name=vname or vid,
                        engine_id=eid,
                        source_type=stype,
                        status="Pending",
                    )
                )
        return len(missing) == 0, missing, bound

    def _resolve_profile(self, voice_id: str, source_type: str) -> Optional[VoiceProfile]:
        if source_type == "saved" and voice_id:
            return self.voice_library.get_voice(voice_id)
        return None

    def render_narration(
        self,
        blocks: List[DialogueBlock],
        *,
        mode: str,
        default_engine_id: str,
        language: str,
        settings: VoiceSettings,
        output_path: str | Path,
        project_id: str = "",
        pronunciations: Optional[List[dict]] = None,
        export_per_character_dir: Optional[Path] = None,
        report_cb: Optional[Callable[..., None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> GenerationResult:
        """Render Single-Voice or Multi-Voice narration cleanly with strict voice identity locking."""
        if not blocks:
            return GenerationResult(success=False, engine_id=default_engine_id, error_message="No narration segments to generate.")

        entries = pronunciations or []
        total_chars = sum(len(b.text) for b in blocks)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        temp_block_dir = out_path.parent / f"_blocks_{uuid.uuid4().hex[:6]}"

        def _emit(
            pct: int,
            msg: str,
            stage: str,
            audio_dur: float = 0.0,
            done: int = 0,
            total: int = len(blocks),
            completed_chars: int = 0,
            speaker: str = "",
        ) -> None:
            if report_cb:
                try:
                    report_cb(
                        pct,
                        msg,
                        stage=stage,
                        audio_dur=audio_dur,
                        chunks_done=done,
                        chunks_total=total,
                        total_chars=total_chars,
                        completed_chars=completed_chars,
                        current_speaker=speaker,
                    )
                except TypeError:
                    report_cb(pct, msg, stage=stage, audio_dur=audio_dur, chunks_done=done, chunks_total=total)

        t0 = time.perf_counter()

        try:
            # --- FAST PATH: Single Voice Mode on multi-chunk engine (e.g., VoxCPM2) ---
            if mode != NarrationMode.MULTI_VOICE.value:
                first = blocks[0]
                eid = first.engine_id or default_engine_id
                eng = self.model_manager.get_engine(eid)
                if not eng.supports_language(language):
                    return GenerationResult(
                        success=False,
                        engine_id=eid,
                        error_message=f"{eng.capabilities.display_name} does not verify support for '{language}'.",
                    )
                _emit(2, f"Loading {eng.capabilities.display_name}...", RenderStage.LOADING_MODEL.value, speaker=first.character_name)
                if eng.status != EngineStatus.READY and eng.is_installed():
                    self.model_manager.load_engine(eid)

                _emit(5, "Preparing single-voice chunks (locked speaker identity)...", RenderStage.PROCESSING_TEXT.value, speaker=first.character_name)
                max_chars = max(150, int(settings.max_chunk_chars))
                ordered_chunks: List[str] = []
                for b in blocks:
                    sub = TextProcessor.chunk_text(b.text, max_chars=max_chars)
                    for ch in sub:
                        clean = TextProcessor.normalize_punctuation_and_numbers(
                            TextProcessor.apply_pronunciation_dictionary(ch, entries), language
                        )
                        if clean.strip():
                            ordered_chunks.append(clean)

                vp = self._resolve_profile(first.voice_id, first.source_type)
                req = GenerationRequest(
                    text="\n\n".join(b.text for b in blocks),
                    engine_id=eid,
                    language=language,
                    voice_id=first.voice_id,
                    voice_profile=vp,
                    settings=settings,
                    output_path=str(out_path),
                    project_id=project_id,
                )

                if hasattr(eng, "synthesize_chunks") and eng.status == EngineStatus.READY:
                    def _fwd_stage(pct, msg, stage=RenderStage.AI_GENERATION.value, audio_dur=0.0, chunks_done=0, chunks_total=len(ordered_chunks)):
                        approx_chars = int(total_chars * (chunks_done / max(1, chunks_total)))
                        _emit(
                            pct,
                            msg,
                            stage=stage,
                            audio_dur=audio_dur,
                            done=chunks_done,
                            total=chunks_total,
                            completed_chars=approx_chars,
                            speaker=f"{first.character_name} ({first.voice_name})",
                        )

                    res = eng.synthesize_chunks(
                        ordered_chunks,
                        req,
                        stage_cb=_fwd_stage,
                        cancel_check=cancel_check,
                    )
                    if res.success:
                        eff_chunks = res.metadata.get("chunks") or ordered_chunks
                        eff_durs = res.metadata.get("chunk_durations") or [res.duration_sec / max(1, len(eff_chunks))] * len(eff_chunks)
                        out_blocks: List[DialogueBlock] = []
                        sub_segs: List[SubtitleSegment] = []
                        cursor = 0.0
                        pause_s = (settings.pause_ms / 1000.0) if len(eff_chunks) > 1 else 0.0
                        for idx, (ch_txt, ch_dur) in enumerate(zip(eff_chunks, eff_durs), start=1):
                            d = float(ch_dur)
                            out_blocks.append(
                                DialogueBlock(
                                    index=idx,
                                    character_name="Narrator",
                                    text=ch_txt,
                                    voice_id=first.voice_id,
                                    voice_name=first.voice_name,
                                    engine_id=eid,
                                    source_type=first.source_type,
                                    audio_path=res.audio_path if len(eff_chunks) == 1 else "",
                                    duration_sec=d,
                                    status="Generated",
                                )
                            )
                            sub_segs.append(
                                SubtitleSegment(
                                    index=idx,
                                    start_sec=round(cursor, 3),
                                    end_sec=round(cursor + d, 3),
                                    text=ch_txt,
                                    speaker="Narrator",
                                )
                            )
                            cursor += d + pause_s
                        res.metadata["narration_mode"] = NarrationMode.SINGLE_VOICE.value
                        res.metadata["voice_id"] = first.voice_id
                        res.metadata["dialogue_blocks"] = [b.to_dict() for b in out_blocks]
                        res.metadata["subtitle_segments"] = [s.to_dict() for s in sub_segs]
                        res.metadata["character_audio_files"] = {}
                    return res

            # --- MULTI-VOICE MODE (or fallback single-voice for engines without synthesize_chunks) ---
            temp_block_dir.mkdir(parents=True, exist_ok=True)
            all_arrays: List[np.ndarray] = []
            per_char_arrays: Dict[str, List[np.ndarray]] = {}
            out_blocks = []
            sub_segs = []
            target_sr: Optional[int] = None
            completed_chars = 0
            total_audio_sec = 0.0
            cursor_sec = 0.0
            pause_sec = settings.pause_ms / 1000.0

            for idx, b in enumerate(blocks):
                if cancel_check and cancel_check():
                    return GenerationResult(success=False, engine_id=default_engine_id, error_message="Generation cancelled by user.")

                eid = b.engine_id or default_engine_id
                eng = self.model_manager.get_engine(eid)
                if not eng.supports_language(language):
                    return GenerationResult(
                        success=False,
                        engine_id=eid,
                        error_message=f"{eng.capabilities.display_name} does not verify support for '{language}' (character '{b.character_name}').",
                    )
                if eng.status != EngineStatus.READY and eng.is_installed():
                    _emit(
                        5,
                        f"Loading {eng.capabilities.display_name}...",
                        RenderStage.LOADING_MODEL.value,
                        audio_dur=total_audio_sec,
                        done=idx,
                        completed_chars=completed_chars,
                        speaker=b.character_name,
                    )
                    self.model_manager.load_engine(eid)

                vp = self._resolve_profile(b.voice_id, b.source_type)
                max_chars = max(150, int(settings.max_chunk_chars))
                raw_sub = TextProcessor.chunk_text(b.text, max_chars=max_chars)
                clean_sub = [
                    TextProcessor.normalize_punctuation_and_numbers(
                        TextProcessor.apply_pronunciation_dictionary(ch, entries), language
                    )
                    for ch in raw_sub
                    if ch.strip()
                ]
                block_wav = temp_block_dir / f"seg_{idx + 1:04d}_{re.sub(r'[^a-zA-Z0-9_-]+', '_', b.character_name)}.wav"

                pct = 8 + int((idx / max(1, len(blocks))) * 80)
                _emit(
                    pct,
                    f"[{b.character_name}] Generating segment {idx + 1}/{len(blocks)} ({b.voice_name})...",
                    RenderStage.AI_GENERATION.value,
                    audio_dur=total_audio_sec,
                    done=idx,
                    completed_chars=completed_chars,
                    speaker=f"{b.character_name} ({b.voice_name})",
                )

                req = GenerationRequest(
                    text=b.text,
                    engine_id=eid,
                    language=language,
                    voice_id=b.voice_id,
                    voice_profile=vp,
                    settings=settings,
                    output_path=str(block_wav),
                    project_id=project_id,
                )
                if hasattr(eng, "synthesize_chunks") and eng.status == EngineStatus.READY:
                    res_b = eng.synthesize_chunks(clean_sub, req, cancel_check=cancel_check)
                else:
                    # Synthesize sub-chunks with exact same voice_id
                    if len(clean_sub) == 1:
                        req.text = clean_sub[0]
                        res_b = self.model_manager.synthesize_with_fallback(req, allow_fallback=False)
                    else:
                        sub_files: List[str] = []
                        for si, sc in enumerate(clean_sub):
                            s_wav = temp_block_dir / f"seg_{idx + 1:04d}_{si + 1:02d}.wav"
                            s_req = GenerationRequest(
                                text=sc,
                                engine_id=eid,
                                language=language,
                                voice_id=b.voice_id,
                                voice_profile=vp,
                                settings=settings,
                                output_path=str(s_wav),
                                project_id=project_id,
                            )
                            sr_res = self.model_manager.synthesize_with_fallback(s_req, allow_fallback=False)
                            if not sr_res.success:
                                return sr_res
                            sub_files.append(sr_res.audio_path)
                        AudioProcessor.merge_audio(sub_files, block_wav, pause_ms=settings.pause_ms, crossfade_ms=settings.crossfade_ms)
                        y_m, sr_m = AudioProcessor.load_audio(block_wav)
                        res_b = GenerationResult(
                            success=True,
                            audio_path=str(block_wav),
                            sample_rate=sr_m,
                            duration_sec=len(y_m) / float(sr_m) if sr_m else 0.0,
                            engine_id=eid,
                            model_version=eng.capabilities.version,
                            metadata={"voice_id": b.voice_id},
                        )

                if not res_b.success:
                    return res_b

                y_seg, sr_seg = AudioProcessor.load_audio(res_b.audio_path, target_sr=target_sr)
                if target_sr is None:
                    target_sr = sr_seg
                seg_dur = len(y_seg) / float(target_sr) if target_sr else res_b.duration_sec
                all_arrays.append(y_seg)
                per_char_arrays.setdefault(b.character_name, []).append(y_seg)

                total_audio_sec += seg_dur
                completed_chars += len(b.text)
                out_blocks.append(
                    DialogueBlock(
                        index=idx + 1,
                        character_name=b.character_name,
                        text=b.text,
                        voice_id=b.voice_id,
                        voice_name=b.voice_name,
                        engine_id=eid,
                        source_type=b.source_type,
                        audio_path=res_b.audio_path,
                        duration_sec=round(seg_dur, 3),
                        status="Generated",
                    )
                )
                sub_segs.append(
                    SubtitleSegment(
                        index=idx + 1,
                        start_sec=round(cursor_sec, 3),
                        end_sec=round(cursor_sec + seg_dur, 3),
                        text=b.text,
                        speaker=b.character_name,
                    )
                )
                cursor_sec += seg_dur + (pause_sec if idx + 1 < len(blocks) else 0.0)

                pct_done = 8 + int(((idx + 1) / max(1, len(blocks))) * 80)
                _emit(
                    pct_done,
                    f"Completed [{b.character_name}] ({idx + 1}/{len(blocks)})",
                    RenderStage.AI_GENERATION.value,
                    audio_dur=total_audio_sec,
                    done=idx + 1,
                    completed_chars=completed_chars,
                    speaker=f"{b.character_name} ({b.voice_name})",
                )

            sr_final = target_sr or settings.sample_rate or 48000
            _emit(
                91,
                "Combining all character segments seamlessly in order...",
                RenderStage.MERGING_AUDIO.value,
                audio_dur=total_audio_sec,
                done=len(blocks),
                completed_chars=completed_chars,
                speaker="All Characters",
            )
            merged = AudioProcessor.merge_arrays(
                all_arrays,
                sr_final,
                pause_ms=settings.pause_ms if len(all_arrays) > 1 else 0,
                crossfade_ms=settings.crossfade_ms,
                trim_edge_silence=len(all_arrays) > 1,
            )
            AudioProcessor.save_wav(merged, sr_final, out_path)
            final_dur = len(merged) / float(sr_final) if sr_final else total_audio_sec

            # Optional per-character audio export
            char_files: Dict[str, str] = {}
            if export_per_character_dir is not None and mode == NarrationMode.MULTI_VOICE.value:
                export_per_character_dir.mkdir(parents=True, exist_ok=True)
                for cname, c_arrs in per_char_arrays.items():
                    safe_c = re.sub(r"[^\w\-]+", "_", cname, flags=re.UNICODE).strip("_") or "character"
                    c_out = export_per_character_dir / f"{safe_c}.wav"
                    c_merged = AudioProcessor.merge_arrays(
                        c_arrs,
                        sr_final,
                        pause_ms=settings.pause_ms if len(c_arrs) > 1 else 0,
                        crossfade_ms=settings.crossfade_ms,
                        trim_edge_silence=len(c_arrs) > 1,
                    )
                    AudioProcessor.save_wav(c_merged, sr_final, c_out)
                    char_files[cname] = str(c_out)

            elapsed = time.perf_counter() - t0
            rtf = round(elapsed / final_dur, 3) if final_dur > 0 else None
            _emit(
                100,
                f"Complete ({final_dur:.2f}s audio, RTF {rtf}x)",
                RenderStage.COMPLETED.value,
                audio_dur=final_dur,
                done=len(blocks),
                completed_chars=total_chars,
                speaker="Completed",
            )

            return GenerationResult(
                success=True,
                audio_path=str(out_path),
                sample_rate=sr_final,
                duration_sec=round(final_dur, 3),
                engine_id=default_engine_id,
                metadata={
                    "narration_mode": mode,
                    "voice_id": blocks[0].voice_id if mode != NarrationMode.MULTI_VOICE.value else "",
                    "dialogue_blocks": [b.to_dict() for b in out_blocks],
                    "subtitle_segments": [s.to_dict() for s in sub_segs],
                    "character_audio_files": char_files,
                    "rtf": rtf,
                    "total_chars": total_chars,
                },
            )
        except Exception as exc:
            logger.exception("Character narration rendering failed")
            return GenerationResult(success=False, engine_id=default_engine_id, error_message=str(exc))

    @staticmethod
    def export_narration_bundle(
        *,
        combined_audio_path: str | Path,
        output_dir: str | Path,
        base_name: str,
        audio_format: str = "wav",
        sample_rate: int = 48000,
        bitrate: str = "192k",
        script_text: str = "",
        subtitle_segments: Optional[List[SubtitleSegment]] = None,
        character_audio_files: Optional[Dict[str, str]] = None,
        include_srt: bool = True,
        include_vtt: bool = True,
        include_txt: bool = True,
        include_character_tracks: bool = False,
    ) -> Dict[str, str]:
        """Export combined audio (WAV/MP3/etc.), SRT, VTT, TXT script, and optional per-character audio."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_base = re.sub(r"[^\w\-]+", "_", (base_name or "narration").strip()).strip("_") or "narration"
        ext = (audio_format or "wav").lower().lstrip(".")
        exported: Dict[str, str] = {}

        # 1. Combined audio
        main_out = out_dir / f"{safe_base}.{ext}"
        AudioProcessor.export_audio(
            combined_audio_path,
            main_out,
            fmt=ext,
            sample_rate=sample_rate,
            bitrate=bitrate,
        )
        exported["combined_audio"] = str(main_out)

        # 2. Subtitles (SRT / VTT)
        segs = subtitle_segments or []
        if segs:
            if include_srt:
                srt_out = out_dir / f"{safe_base}.srt"
                SubtitleService.export_subtitles(segs, srt_out, fmt="srt")
                exported["srt"] = str(srt_out)
            if include_vtt:
                vtt_out = out_dir / f"{safe_base}.vtt"
                SubtitleService.export_subtitles(segs, vtt_out, fmt="vtt")
                exported["vtt"] = str(vtt_out)

        # 3. TXT script
        if include_txt and script_text.strip():
            txt_out = out_dir / f"{safe_base}.txt"
            txt_out.write_text(script_text, encoding="utf-8")
            exported["txt"] = str(txt_out)

        # 4. Individual character audio files
        if include_character_tracks and character_audio_files:
            char_dir = out_dir / f"{safe_base}_characters"
            char_dir.mkdir(parents=True, exist_ok=True)
            for cname, src_wav in character_audio_files.items():
                if not src_wav or not Path(src_wav).exists():
                    continue
                safe_c = re.sub(r"[^\w\-]+", "_", cname, flags=re.UNICODE).strip("_") or "character"
                c_dest = char_dir / f"{safe_base}_{safe_c}.{ext}"
                AudioProcessor.export_audio(
                    src_wav,
                    c_dest,
                    fmt=ext,
                    sample_rate=sample_rate,
                    bitrate=bitrate,
                )
                exported[f"character:{cname}"] = str(c_dest)

        return exported
