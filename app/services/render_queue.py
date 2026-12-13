"""Serialized Single-GPU Render Queue Service with real-time stage metrics, ETA, RTF, and OOM recovery."""

from __future__ import annotations

import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QObject, Signal

from app.core.hardware import release_gpu_memory
from app.core.models import RenderStage

logger = logging.getLogger("zack_studio.render_queue")


@dataclass
class RenderProgressSnapshot:
    job_id: str
    job_name: str
    stage: str
    percent: int
    message: str
    elapsed_sec: float
    eta_sec: Optional[float]
    audio_duration_sec: float
    rtf: Optional[float]
    chunks_done: int = 0
    chunks_total: int = 0
    queue_size: int = 0
    total_chars: int = 0
    completed_chars: int = 0
    current_speaker: str = ""


@dataclass
class _QueuedRenderJob:
    job_id: str
    name: str
    fn: Callable[..., Any]
    on_complete: Optional[Callable[[Any], None]] = None
    on_error: Optional[Callable[[str], None]] = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


class RenderQueueService(QObject):
    """Runs AI GPU inference tasks sequentially in a dedicated worker thread to avoid GPU contention & OOM."""

    progressUpdated = Signal(object)  # RenderProgressSnapshot
    queueChanged = Signal(int)        # pending + active count
    jobCompleted = Signal(str, object)
    jobFailed = Signal(str, str)

    def __init__(self) -> None:
        super().__init__()
        self._queue: "queue.Queue[_QueuedRenderJob]" = queue.Queue()
        self._lock = threading.RLock()
        self._active_job: Optional[_QueuedRenderJob] = None
        self._pending_jobs: List[_QueuedRenderJob] = []
        self._stop_flag = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="ZackGPURenderWorker", daemon=True)
        self._worker.start()

    def enqueue(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        on_complete: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Add an AI rendering job to the serialized GPU queue and return its job_id."""
        job = _QueuedRenderJob(
            job_id=f"job_{uuid.uuid4().hex[:8]}",
            name=name,
            fn=fn,
            on_complete=on_complete,
            on_error=on_error,
        )
        with self._lock:
            self._pending_jobs.append(job)
            total = len(self._pending_jobs) + (1 if self._active_job else 0)
        self._queue.put(job)
        self._safe_emit(self.queueChanged, total)
        return job.job_id

    def cancel_active(self) -> None:
        with self._lock:
            if self._active_job is not None:
                self._active_job.cancel_event.set()

    def cancel_all(self) -> None:
        with self._lock:
            if self._active_job is not None:
                self._active_job.cancel_event.set()
            for j in self._pending_jobs:
                j.cancel_event.set()

    def queue_depth(self) -> int:
        with self._lock:
            return len(self._pending_jobs) + (1 if self._active_job else 0)

    def shutdown(self) -> None:
        self._stop_flag.set()
        self.cancel_all()

    @staticmethod
    def _safe_emit(sig, *args: Any) -> None:
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def _run_loop(self) -> None:
        while not self._stop_flag.is_set():
            try:
                job = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue

            with self._lock:
                if job in self._pending_jobs:
                    self._pending_jobs.remove(job)
                self._active_job = job
                q_size = len(self._pending_jobs) + 1
            self._safe_emit(self.queueChanged, q_size)

            if job.cancel_event.is_set():
                self._finish_job(job)
                continue

            t0 = time.perf_counter()

            def _report(
                pct: int,
                msg: str,
                stage: str = RenderStage.AI_GENERATION.value,
                audio_dur: float = 0.0,
                chunks_done: int = 0,
                chunks_total: int = 0,
                total_chars: int = 0,
                completed_chars: int = 0,
                current_speaker: str = "",
            ) -> None:
                elapsed = time.perf_counter() - t0
                eta: Optional[float] = None
                if 5 <= pct < 100 and elapsed > 0.5:
                    eta = round(elapsed * ((100.0 - pct) / float(pct)), 1)
                rtf = round(elapsed / audio_dur, 3) if audio_dur > 0.05 else None
                snap = RenderProgressSnapshot(
                    job_id=job.job_id,
                    job_name=job.name,
                    stage=stage,
                    percent=max(0, min(100, int(pct))),
                    message=msg,
                    elapsed_sec=round(elapsed, 2),
                    eta_sec=eta,
                    audio_duration_sec=round(audio_dur, 2),
                    rtf=rtf,
                    chunks_done=chunks_done,
                    chunks_total=chunks_total,
                    queue_size=self.queue_depth(),
                    total_chars=total_chars,
                    completed_chars=completed_chars,
                    current_speaker=current_speaker,
                )
                self._safe_emit(self.progressUpdated, snap)

            try:
                result = job.fn(report_cb=_report, cancel_check=job.cancel_event.is_set)
                elapsed = time.perf_counter() - t0
                res_obj = result[0] if isinstance(result, tuple) and result else result
                dur = float(getattr(res_obj, "duration_sec", 0.0) or 0.0)
                ok = bool(getattr(res_obj, "success", True))
                _report(
                    100 if ok else 0,
                    "Completed" if ok else str(getattr(res_obj, "error_message", "Failed")),
                    stage=RenderStage.COMPLETED.value if ok else (
                        RenderStage.CANCELLED.value if job.cancel_event.is_set() else RenderStage.FAILED.value
                    ),
                    audio_dur=dur,
                )
                self._safe_emit(self.jobCompleted, job.job_id, result)
                if job.on_complete:
                    job.on_complete(result)
            except Exception as exc:
                err_txt = str(exc)
                if "out of memory" in err_txt.lower() or "cuda" in err_txt.lower():
                    logger.warning("GPU memory pressure detected during render; releasing CUDA cache.")
                    release_gpu_memory()
                _report(0, err_txt, stage=RenderStage.FAILED.value)
                self._safe_emit(self.jobFailed, job.job_id, err_txt)
                if job.on_error:
                    job.on_error(err_txt)
            finally:
                self._finish_job(job)

    def _finish_job(self, job: _QueuedRenderJob) -> None:
        with self._lock:
            if self._active_job is job:
                self._active_job = None
            rem = len(self._pending_jobs)
        self._safe_emit(self.queueChanged, rem)
        self._queue.task_done()
