"""Text processing: import/export (TXT/DOCX/PDF/SRT/JSON), Unicode/Khmer normalization, language detection, chunking, pronunciation."""

from __future__ import annotations

import json
import re
import unicodedata
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple
from xml.etree import ElementTree as ET


_SCRIPT_RANGES: List[Tuple[str, int, int]] = [
    ("Khmer", 0x1780, 0x17FF),
    ("Khmer", 0x19E0, 0x19FF),  # Khmer Symbols
    ("Thai", 0x0E00, 0x0E7F),
    ("Lao", 0x0E80, 0x0EFF),
    ("Burmese", 0x1000, 0x109F),
    ("Korean", 0xAC00, 0xD7AF),
    ("Japanese", 0x3040, 0x30FF),
    ("Chinese Mandarin", 0x4E00, 0x9FFF),
    ("Arabic", 0x0600, 0x06FF),
    ("Hebrew", 0x0590, 0x05FF),
    ("Hindi", 0x0900, 0x097F),
    ("Greek", 0x0370, 0x03FF),
    ("Russian", 0x0400, 0x04FF),
]

_LATIN_STOPWORDS: Dict[str, set[str]] = {
    "English": {
        "the", "and", "is", "in", "to", "of", "that", "for", "with", "this",
        "hello", "welcome", "you", "are", "from", "have", "your", "voice", "studio",
    },
    "French": {"le", "la", "les", "et", "est", "dans", "pour", "avec", "une", "des", "bonjour", "merci"},
    "German": {"der", "die", "das", "und", "ist", "ein", "eine", "mit", "für", "nicht", "hallo"},
    "Spanish": {"el", "la", "los", "las", "y", "es", "en", "para", "con", "una", "hola", "gracias"},
    "Portuguese": {"o", "a", "os", "as", "e", "em", "para", "com", "uma", "não", "olá"},
    "Italian": {"il", "la", "le", "e", "che", "di", "per", "con", "una", "non", "ciao", "grazie"},
    "Dutch": {"de", "het", "een", "en", "van", "in", "met", "voor", "dat", "op"},
    "Indonesian": {"yang", "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "itu"},
    "Malay": {"yang", "dan", "di", "ke", "dari", "untuk", "dengan", "ini", "tidak"},
    "Vietnamese": {"và", "của", "là", "trong", "cho", "với", "một", "những", "được", "xin"},
    "Turkish": {"ve", "bir", "bu", "için", "ile", "olan", "olarak", "daha", "çok"},
    "Polish": {"i", "w", "na", "z", "do", "nie", "się", "jest", "to", "że"},
    "Swedish": {"och", "att", "det", "som", "en", "ett", "för", "med", "är", "till"},
    "Danish": {"og", "at", "det", "som", "en", "et", "for", "med", "er", "til"},
    "Norwegian": {"og", "at", "det", "som", "en", "et", "for", "med", "er", "til"},
    "Finnish": {"ja", "on", "ei", "että", "se", "oli", "kun", "mutta", "niin", "ovat"},
    "Swahili": {"na", "ya", "wa", "kwa", "ni", "katika", "la", "za", "au", "hii"},
    "Filipino": {"ang", "ng", "sa", "na", "at", "ay", "mga", "ko", "mo", "ito"},
}


class TextProcessor:
    """Handles document import/export, normalization, deterministic language detection, chunking, and pronunciation."""

    @staticmethod
    def normalize_unicode(text: str) -> str:
        return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")

    @staticmethod
    def detect_language(text: str) -> str:
        sample = text.strip()
        if not sample:
            return "English"

        # 1. Exact Unicode script detection (100% deterministic for Khmer, CJK, Thai, etc.)
        counts: Dict[str, int] = {}
        for ch in sample:
            cp = ord(ch)
            for lang, lo, hi in _SCRIPT_RANGES:
                if lo <= cp <= hi:
                    counts[lang] = counts.get(lang, 0) + 1
                    break
        if counts:
            if counts.get("Japanese", 0) > 0:
                return "Japanese"
            return max(counts.items(), key=lambda x: x[1])[0]

        # 2. Check Vietnamese diacritics explicitly
        if re.search(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", sample.lower()):
            return "Vietnamese"

        # 3. Stopword scoring for short Latin inputs (prevents langdetect false positives on short phrases)
        words = set(re.findall(r"[a-zA-ZÀ-ÿ]+", sample.lower()))
        stop_scores: Dict[str, int] = {}
        for lang, stops in _LATIN_STOPWORDS.items():
            sc = len(words & stops)
            if sc > 0:
                stop_scores[lang] = sc

        if len(sample) < 80 and stop_scores:
            best_stop_lang = max(stop_scores.items(), key=lambda x: (x[1], x[0] == "English"))[0]
            if stop_scores[best_stop_lang] >= 2:
                return best_stop_lang

        # 4. Deterministic langdetect for longer Latin text
        try:
            from langdetect import DetectorFactory, detect_langs  # type: ignore

            DetectorFactory.seed = 0
            preds = detect_langs(sample)
            code_map = {
                "en": "English",
                "fr": "French",
                "de": "German",
                "es": "Spanish",
                "pt": "Portuguese",
                "it": "Italian",
                "nl": "Dutch",
                "id": "Indonesian",
                "ms": "Malay",
                "vi": "Vietnamese",
                "tr": "Turkish",
                "pl": "Polish",
                "sv": "Swedish",
                "da": "Danish",
                "no": "Norwegian",
                "fi": "Finnish",
                "sw": "Swahili",
                "tl": "Filipino",
            }
            if preds and preds[0].prob >= 0.75 and preds[0].lang in code_map:
                detected = code_map[preds[0].lang]
                # If stopword evidence strongly contradicts on short text, trust stopwords
                if stop_scores:
                    top_stop = max(stop_scores.items(), key=lambda x: x[1])
                    if top_stop[1] >= 2 and stop_scores.get(detected, 0) == 0:
                        return top_stop[0]
                return detected
        except Exception:
            pass

        if stop_scores:
            return max(stop_scores.items(), key=lambda x: (x[1], x[0] == "English"))[0]
        return "English"

    @staticmethod
    def import_file(file_path: str | Path) -> str:
        path = Path(file_path)
        ext = path.suffix.lower()
        if ext in (".txt", ".md"):
            return TextProcessor.normalize_unicode(path.read_text(encoding="utf-8", errors="replace"))
        if ext in (".srt", ".vtt"):
            raw = path.read_text(encoding="utf-8", errors="replace")
            lines = []
            for line in raw.splitlines():
                s = line.strip()
                if not s or s.isdigit() or "-->" in s or s.startswith("WEBVTT"):
                    continue
                lines.append(s)
            return TextProcessor.normalize_unicode("\n".join(lines))
        if ext == ".json":
            raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            if isinstance(raw, list):
                return TextProcessor.normalize_unicode(
                    "\n".join(str(item.get("text", item)) if isinstance(item, dict) else str(item) for item in raw)
                )
            if isinstance(raw, dict):
                return TextProcessor.normalize_unicode(str(raw.get("text", json.dumps(raw, ensure_ascii=False))))
        if ext == ".docx":
            try:
                import docx  # type: ignore

                doc = docx.Document(str(path))
                return TextProcessor.normalize_unicode("\n".join(p.text for p in doc.paragraphs if p.text.strip()))
            except ImportError:
                with zipfile.ZipFile(path, "r") as zf:
                    xml_bytes = zf.read("word/document.xml")
                root = ET.fromstring(xml_bytes)
                paras = []
                for p in root.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
                    texts = [
                        t.text
                        for t in p.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t")
                        if t.text
                    ]
                    if texts:
                        paras.append("".join(texts))
                return TextProcessor.normalize_unicode("\n".join(paras))
        if ext == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(str(path))
                return TextProcessor.normalize_unicode(
                    "\n".join((page.extract_text() or "") for page in reader.pages)
                )
            except ImportError as exc:
                raise RuntimeError("PDF import requires 'pypdf'. Install it via pip install pypdf.") from exc
        raise ValueError(f"Unsupported text file format: {ext}")

    @staticmethod
    def export_text(text: str, output_path: str | Path, fmt: str = "txt", title: str = "ZACK AI VOICE STUDIO") -> str:
        """Export text or transcripts to TXT, DOCX, PDF, or JSON."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        f = fmt.lower().lstrip(".")
        norm = TextProcessor.normalize_unicode(text)

        if f == "txt":
            out.write_text(norm, encoding="utf-8")
            return str(out)
        if f == "json":
            payload = {
                "title": title,
                "text": norm,
                "paragraphs": TextProcessor.split_paragraphs(norm),
                "sentences": TextProcessor.split_sentences(norm),
            }
            out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            return str(out)
        if f == "docx":
            import docx  # type: ignore

            doc = docx.Document()
            doc.add_heading(title, level=1)
            for para in norm.splitlines():
                if para.strip():
                    doc.add_paragraph(para.strip())
            doc.save(str(out))
            return str(out)
        if f == "pdf":
            # Render clean PDF via PySide6 QtGui.QPdfWriter + QTextDocument (supports Khmer Unicode natively!)
            try:
                from PySide6.QtGui import QFont, QPageSize, QPdfWriter, QTextDocument  # type: ignore
                from PySide6.QtWidgets import QApplication  # type: ignore

                app = QApplication.instance()
                if app is not None:
                    writer = QPdfWriter(str(out))
                    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
                    writer.setTitle(title)
                    doc = QTextDocument()
                    doc.setDefaultFont(QFont("Segoe UI", 11))
                    doc.setPlainText(f"{title}\n\n{norm}")
                    doc.print_(writer)
                    return str(out)
            except Exception:
                pass
            # Lightweight pure-Python PDF fallback (UTF-8 / ASCII safe)
            lines = [title, ""] + norm.splitlines()
            esc = lambda s: s.encode("latin-1", "replace").decode("latin-1").replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_lines = ["BT", "/F1 11 Tf", "50 780 Td", "15 TL"]
            for ln in lines[:48]:
                stream_lines.append(f"({esc(ln[:95])}) Tj T*")
            stream_lines.append("ET")
            stream = "\n".join(stream_lines).encode("latin-1")
            objs = [
                b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
                b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
                b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
                f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
                b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
            ]
            pdf = bytearray(b"%PDF-1.4\n")
            offsets = [0]
            for obj in objs:
                offsets.append(len(pdf))
                pdf.extend(obj)
            xref_pos = len(pdf)
            pdf.extend(f"xref\n0 {len(objs)+1}\n0000000000 65535 f \n".encode("ascii"))
            for off in offsets[1:]:
                pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
            pdf.extend(f"trailer << /Size {len(objs)+1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
            out.write_bytes(bytes(pdf))
            return str(out)
        raise ValueError(f"Unsupported text export format: {fmt}")

    @staticmethod
    def split_paragraphs(text: str) -> List[str]:
        norm = TextProcessor.normalize_unicode(text)
        return [p.strip() for p in re.split(r"\n\s*\n+", norm) if p.strip()]

    @staticmethod
    def split_sentences(text: str) -> List[str]:
        norm = TextProcessor.normalize_unicode(text).strip()
        if not norm:
            return []
        # Split on Latin, CJK, and Khmer sentence-ending punctuation (។ and ៕ even without trailing space)
        parts = re.split(r"(?<=[.!?。！？])\s+|(?<=[។៕])\s*", norm)
        out: List[str] = []
        for part in parts:
            for sub in part.splitlines():
                s = sub.strip()
                if s:
                    out.append(s)
        return out

    @staticmethod
    def chunk_text(text: str, max_chars: int = 450) -> List[str]:
        """Split unlimited-length text into TTS-friendly chunks without breaking sentences."""
        sentences = TextProcessor.split_sentences(text)
        chunks: List[str] = []
        current: List[str] = []
        cur_len = 0
        for sent in sentences:
            if len(sent) > max_chars:
                if current:
                    chunks.append(" ".join(current))
                    current, cur_len = [], 0
                # Split overly long sentence on spaces or Khmer/CJK punctuation/boundaries
                tokens = sent.split(" ") if " " in sent else [sent[i : i + max_chars] for i in range(0, len(sent), max_chars)]
                buf: List[str] = []
                blen = 0
                for tok in tokens:
                    if blen + len(tok) + 1 > max_chars and buf:
                        chunks.append(" ".join(buf))
                        buf, blen = [tok], len(tok)
                    else:
                        buf.append(tok)
                        blen += len(tok) + 1
                if buf:
                    chunks.append(" ".join(buf))
                continue

            if cur_len + len(sent) + 1 > max_chars and current:
                chunks.append(" ".join(current))
                current, cur_len = [sent], len(sent)
            else:
                current.append(sent)
                cur_len += len(sent) + 1
        if current:
            chunks.append(" ".join(current))
        return chunks

    @staticmethod
    def apply_pronunciation_dictionary(text: str, entries: List[Dict]) -> str:
        result = text
        for entry in entries:
            term = entry.get("term", "")
            repl = entry.get("replacement", "")
            if not term:
                continue
            flags = 0 if entry.get("case_sensitive") else re.IGNORECASE
            pattern = r"\b" + re.escape(term) + r"\b" if term.isascii() else re.escape(term)
            result = re.sub(pattern, repl, result, flags=flags)
        return result

    @staticmethod
    def normalize_punctuation_and_numbers(text: str, language: str = "English") -> str:
        out = TextProcessor.normalize_unicode(text)
        out = out.replace("“", '"').replace("”", '"').replace("’", "'").replace("—", ", ")
        out = re.sub(r"[ \t]+", " ", out)
        # Preserve explicit [pause:XXXms] markers cleanly as short breaks
        out = re.sub(r"\[pause:\s*\d+ms\]", " ... ", out, flags=re.IGNORECASE)
        if language == "English":
            out = re.sub(r"(\d+(?:\.\d+)?)%", r"\1 percent", out)
            out = re.sub(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)", r"\1 dollars", out)
        return out.strip()

    @staticmethod
    def count_stats(text: str) -> Tuple[int, int, int]:
        norm = TextProcessor.normalize_unicode(text)
        chars = len(norm)
        words = len(re.findall(r"\S+", norm))
        paragraphs = len(TextProcessor.split_paragraphs(norm))
        return chars, words, paragraphs
