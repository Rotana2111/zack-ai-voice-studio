"""Thread-safe intelligent cache manager for speaker embeddings, prompt features, and preprocessed audio."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger("zack_studio.cache")


@dataclass
class _CacheEntry:
    value: Any
    fingerprint: str
    created_at: float
    last_used: float
    size_bytes: int = 0


def file_fingerprint(path: str | Path) -> str:
    """Compute a fast, reliable validation fingerprint from file path, size, and mtime."""
    p = Path(path)
    if not p.exists():
        return "missing"
    try:
        st = p.stat()
        return f"{p.resolve()}|{st.st_size}|{int(st.st_mtime_ns)}"
    except OSError:
        return str(p)


class CacheManager:
    """Thread-safe LRU cache with fingerprint validation for prompt caches, speaker features, and preprocessed audio."""

    def __init__(self, max_prompt_entries: int = 32, max_audio_entries: int = 64) -> None:
        self._lock = threading.RLock()
        self._max_prompt = max(1, max_prompt_entries)
        self._max_audio = max(1, max_audio_entries)
        self._prompt_cache: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self._audio_cache: "OrderedDict[str, _CacheEntry]" = OrderedDict()
        self._hits = 0
        self._misses = 0

    @staticmethod
    def make_key(*parts: Any) -> str:
        raw = "||".join(str(p or "") for p in parts).encode("utf-8", errors="replace")
        return hashlib.sha256(raw).hexdigest()[:24]

    def get_prompt_feature(self, key: str, expected_fingerprint: str) -> Optional[Any]:
        with self._lock:
            entry = self._prompt_cache.get(key)
            if entry is None:
                self._misses += 1
                return None
            if entry.fingerprint != expected_fingerprint:
                # Source reference file or transcript changed -> invalidate stale entry
                self._prompt_cache.pop(key, None)
                self._misses += 1
                return None
            entry.last_used = time.monotonic()
            self._prompt_cache.move_to_end(key)
            self._hits += 1
            return entry.value

    def set_prompt_feature(
        self, key: str, value: Any, fingerprint: str, size_bytes: int = 0
    ) -> None:
        with self._lock:
            now = time.monotonic()
            self._prompt_cache[key] = _CacheEntry(
                value=value,
                fingerprint=fingerprint,
                created_at=now,
                last_used=now,
                size_bytes=size_bytes,
            )
            self._prompt_cache.move_to_end(key)
            while len(self._prompt_cache) > self._max_prompt:
                self._prompt_cache.popitem(last=False)

    def get_or_build_prompt_feature(
        self,
        *,
        engine_id: str,
        reference_path: Optional[str],
        prompt_path: Optional[str],
        prompt_text: str,
        builder: Callable[[], Any],
    ) -> tuple[Any, bool]:
        """Return (cached_feature, was_hit), building and validating automatically."""
        fp_parts = [
            engine_id,
            file_fingerprint(reference_path) if reference_path else "",
            file_fingerprint(prompt_path) if prompt_path else "",
            prompt_text.strip(),
        ]
        fingerprint = "|".join(fp_parts)
        key = self.make_key(engine_id, reference_path, prompt_path, prompt_text.strip())
        cached = self.get_prompt_feature(key, fingerprint)
        if cached is not None:
            return cached, True
        val = builder()
        # Estimate tensor memory cleanly
        est_bytes = 0
        if isinstance(val, dict):
            for v in val.values():
                if hasattr(v, "numel") and hasattr(v, "element_size"):
                    est_bytes += int(v.numel() * v.element_size())
        self.set_prompt_feature(key, val, fingerprint, size_bytes=est_bytes)
        return val, False

    def get_audio_array(self, file_path: str | Path, target_sr: Optional[int] = None) -> Optional[tuple[Any, int]]:
        fp = file_fingerprint(file_path)
        key = self.make_key(str(Path(file_path).resolve()), str(target_sr or "native"))
        with self._lock:
            entry = self._audio_cache.get(key)
            if entry is None or entry.fingerprint != fp:
                if entry is not None:
                    self._audio_cache.pop(key, None)
                self._misses += 1
                return None
            entry.last_used = time.monotonic()
            self._audio_cache.move_to_end(key)
            self._hits += 1
            return entry.value

    def set_audio_array(
        self, file_path: str | Path, target_sr: Optional[int], data: Any, sr: int
    ) -> None:
        fp = file_fingerprint(file_path)
        key = self.make_key(str(Path(file_path).resolve()), str(target_sr or "native"))
        size_b = int(getattr(data, "nbytes", 0))
        # Avoid caching huge (>64 MB) raw waveforms in RAM
        if size_b > 64 * 1024 * 1024:
            return
        with self._lock:
            now = time.monotonic()
            self._audio_cache[key] = _CacheEntry(
                value=(data, sr),
                fingerprint=fp,
                created_at=now,
                last_used=now,
                size_bytes=size_b,
            )
            self._audio_cache.move_to_end(key)
            while len(self._audio_cache) > self._max_audio:
                self._audio_cache.popitem(last=False)

    def clear_all(self) -> int:
        with self._lock:
            removed = len(self._prompt_cache) + len(self._audio_cache)
            self._prompt_cache.clear()
            self._audio_cache.clear()
            logger.info("Cleared %d cached voice/audio entries.", removed)
            return removed

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            total_bytes = sum(e.size_bytes for e in self._prompt_cache.values()) + sum(
                e.size_bytes for e in self._audio_cache.values()
            )
            total_reqs = self._hits + self._misses
            hit_rate = round((self._hits / total_reqs) * 100.0, 1) if total_reqs > 0 else 0.0
            return {
                "prompt_entries": len(self._prompt_cache),
                "audio_entries": len(self._audio_cache),
                "total_entries": len(self._prompt_cache) + len(self._audio_cache),
                "memory_mb": round(total_bytes / (1024 * 1024), 2),
                "hits": self._hits,
                "misses": self._misses,
                "hit_rate_percent": hit_rate,
            }
