"""Live Rendering Dashboard widget: real 8-stage pipeline progress, elapsed/ETA, RTF, queue depth, hardware telemetry."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.hardware import HardwareSnapshot, get_hardware_snapshot
from app.services.render_queue import RenderProgressSnapshot
from app.ui.app_context import AppContext
from app.ui.widgets.workers import TaskWorker


class LiveRenderMonitor(QFrame):
    """Real-time rendering telemetry panel reflecting actual AI stages, ETA, RTF, queue, and GPU/CPU metrics."""

    def __init__(self, ctx: AppContext, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setObjectName("Card")
        self._hw_busy = False
        self._build_ui()

        self.ctx.render_queue.progressUpdated.connect(self._on_progress)
        self.ctx.render_queue.queueChanged.connect(self._on_queue_changed)

        self._hw_timer = QTimer(self)
        self._hw_timer.setInterval(3000)
        self._hw_timer.timeout.connect(self._poll_hw)
        self._hw_timer.start()
        self._poll_hw()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.lbl_stage = QLabel("Ready — Idle")
        self.lbl_stage.setObjectName("SectionTitle")
        self.lbl_queue = QLabel("Queue: 0")
        self.lbl_queue.setObjectName("Badge")
        self.lbl_cache = QLabel("Cache: 0")
        self.lbl_cache.setObjectName("Badge")
        self.btn_details = QPushButton("Details ▸")
        self.btn_details.setObjectName("CompactBtn")
        self.btn_details.setCheckable(True)
        self.btn_details.setChecked(False)
        self.btn_details.setToolTip("Show or hide live GPU, VRAM, CPU, RAM, and speed telemetry")
        self.btn_clear_cache = QPushButton("Clear Cache")
        self.btn_clear_cache.setObjectName("CompactBtn")
        self.btn_clear_cache.clicked.connect(self._clear_cache)

        top.addWidget(self.lbl_stage, 1)
        top.addWidget(self.lbl_queue)
        top.addWidget(self.lbl_cache)
        top.addWidget(self.btn_details)
        top.addWidget(self.btn_clear_cache)
        root.addLayout(top)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("%p% — Ready")
        root.addWidget(self.progress)

        self.details_widget = QWidget()
        self.details_widget.setVisible(False)
        metrics = QGridLayout(self.details_widget)
        metrics.setContentsMargins(0, 2, 0, 0)
        metrics.setHorizontalSpacing(12)
        metrics.setVerticalSpacing(2)

        self.lbl_elapsed = QLabel("Elapsed: 0.0s")
        self.lbl_eta = QLabel("ETA: --")
        self.lbl_audio_dur = QLabel("Audio: 0.0s")
        self.lbl_speed = QLabel("Speed (RTF): --")
        self.lbl_speaker = QLabel("Speaker: --")
        self.lbl_segments = QLabel("Segments: 0/0")
        self.lbl_chars = QLabel("Chars: 0/0")
        self.lbl_gpu = QLabel("GPU: --")
        self.lbl_vram = QLabel("VRAM: --")
        self.lbl_cpu_ram = QLabel("CPU / RAM: --")

        for lbl in (
            self.lbl_elapsed,
            self.lbl_eta,
            self.lbl_audio_dur,
            self.lbl_speed,
            self.lbl_speaker,
            self.lbl_segments,
            self.lbl_chars,
            self.lbl_gpu,
            self.lbl_vram,
            self.lbl_cpu_ram,
        ):
            lbl.setObjectName("MutedText")

        metrics.addWidget(self.lbl_elapsed, 0, 0)
        metrics.addWidget(self.lbl_eta, 0, 1)
        metrics.addWidget(self.lbl_audio_dur, 0, 2)
        metrics.addWidget(self.lbl_speed, 0, 3)
        metrics.addWidget(self.lbl_speaker, 1, 0, 1, 2)
        metrics.addWidget(self.lbl_segments, 1, 2)
        metrics.addWidget(self.lbl_chars, 1, 3)
        metrics.addWidget(self.lbl_gpu, 2, 0, 1, 2)
        metrics.addWidget(self.lbl_vram, 2, 2)
        metrics.addWidget(self.lbl_cpu_ram, 2, 3)
        root.addWidget(self.details_widget)
        self.btn_details.toggled.connect(self._toggle_details)

    def _toggle_details(self, visible: bool) -> None:
        self.details_widget.setVisible(visible)
        self.btn_details.setText("Details ▾" if visible else "Details ▸")

    def stop_polling(self) -> None:
        self._hw_timer.stop()

    def _clear_cache(self) -> None:
        removed = self.ctx.cache_manager.clear_all()
        self._refresh_cache_badge()
        self.ctx.statusMessage.emit(f"Cleared {removed} cached voice feature / audio entries.")

    def _refresh_cache_badge(self) -> None:
        st = self.ctx.cache_manager.stats()
        self.lbl_cache.setText(f"Cache: {st['total_entries']} ({st['hit_rate_percent']:.0f}% hit)")

    def _on_queue_changed(self, depth: int) -> None:
        self.lbl_queue.setText(f"Queue: {depth}")

    def _on_progress(self, snap: RenderProgressSnapshot) -> None:
        if 0 < snap.percent < 100 and not self.btn_details.isChecked():
            self.btn_details.setChecked(True)
        self.lbl_stage.setText(f"Stage: {snap.stage}")
        self.progress.setValue(snap.percent)
        chunk_txt = f" [{snap.chunks_done}/{snap.chunks_total}]" if snap.chunks_total > 0 else ""
        self.progress.setFormat(f"%p% — {snap.message}{chunk_txt}")
        self.lbl_elapsed.setText(f"Elapsed: {snap.elapsed_sec:.1f}s")
        self.lbl_eta.setText(f"ETA: {snap.eta_sec:.1f}s" if snap.eta_sec is not None else "ETA: --")
        self.lbl_audio_dur.setText(f"Audio: {snap.audio_duration_sec:.2f}s")
        self.lbl_speed.setText(f"Speed (RTF): {snap.rtf:.2f}x" if snap.rtf is not None else "Speed (RTF): --")
        self.lbl_speaker.setText(f"Speaker: {snap.current_speaker}" if snap.current_speaker else "Speaker: --")
        self.lbl_segments.setText(f"Segments: {snap.chunks_done}/{snap.chunks_total}")
        self.lbl_chars.setText(f"Chars: {snap.completed_chars:,}/{snap.total_chars:,}")
        self.lbl_queue.setText(f"Queue: {snap.queue_size}")
        self._refresh_cache_badge()

    def _poll_hw(self) -> None:
        self._refresh_cache_badge()
        if self._hw_busy or not self.isVisible():
            return
        self._hw_busy = True
        worker = TaskWorker(get_hardware_snapshot, self.ctx.settings.compute_device, True)
        worker.signals.finished.connect(self._apply_hw)
        worker.signals.error.connect(lambda _e: setattr(self, "_hw_busy", False))
        self.ctx.thread_pool.start(worker)

    def _apply_hw(self, hw: HardwareSnapshot) -> None:
        self._hw_busy = False
        if hw.gpu_available:
            self.lbl_gpu.setText(f"GPU: {hw.gpu_name} ({hw.gpu_util_percent:.0f}%)")
            self.lbl_vram.setText(f"VRAM: {hw.vram_used_gb:.2f} / {hw.vram_total_gb:.2f} GB")
        else:
            self.lbl_gpu.setText("GPU: CPU Mode")
            self.lbl_vram.setText("VRAM: N/A")
        self.lbl_cpu_ram.setText(f"CPU: {hw.cpu_percent:.0f}% | RAM: {hw.ram_used_gb:.1f}/{hw.ram_total_gb:.1f} GB")
