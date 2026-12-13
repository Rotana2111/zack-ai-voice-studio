"""Background worker utilities with progress reporting, cooperative cancellation, and safe lifetime tracking."""

from __future__ import annotations

import threading
from typing import Any, Callable, Set

from PySide6.QtCore import QObject, QRunnable, Signal


class WorkerSignals(QObject):
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)


class TaskWorker(QRunnable):
    """Executes a callable in QThreadPool while keeping Python object references alive until completion."""

    _ACTIVE_LOCK = threading.Lock()
    _ACTIVE: Set["TaskWorker"] = set()

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        pass_progress: bool = False,
        pass_cancel: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.pass_progress = pass_progress
        self.pass_cancel = pass_cancel
        self._cancel_event = threading.Event()
        self.signals = WorkerSignals()
        with TaskWorker._ACTIVE_LOCK:
            TaskWorker._ACTIVE.add(self)

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _safe_emit(self, signal, *args: Any) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            # Qt application is shutting down and QObject signal source was already destroyed
            pass

    def run(self) -> None:
        try:
            if self.pass_progress:
                self.kwargs["progress_cb"] = lambda pct, msg: self._safe_emit(
                    self.signals.progress, int(pct), str(msg)
                )
            if self.pass_cancel:
                self.kwargs["cancel_check"] = self.is_cancelled
            result = self.fn(*self.args, **self.kwargs)
            self._safe_emit(self.signals.finished, result)
        except Exception as exc:
            self._safe_emit(self.signals.error, str(exc))
        finally:
            with TaskWorker._ACTIVE_LOCK:
                TaskWorker._ACTIVE.discard(self)
