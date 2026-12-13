"""Interactive Waveform visualization widget (click-to-seek, drag-to-select, time ruler) and Studio AudioPlayerBar."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.services.audio_processor import AudioProcessor


class WaveformWidget(QWidget):
    """Renders real audio waveform peaks, time ruler, optional BGM track, click-to-seek, and drag-to-select."""

    positionClicked = Signal(float)          # seconds
    selectionChanged = Signal(float, float)  # start_sec, end_sec

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(76)
        self.setMaximumHeight(112)
        self._peaks: np.ndarray = np.zeros(0, dtype=np.float32)
        self._bgm_peaks: np.ndarray = np.zeros(0, dtype=np.float32)
        self._duration: float = 0.0
        self._playhead_sec: float = 0.0
        self._sel_start_sec: Optional[float] = None
        self._sel_end_sec: Optional[float] = None
        self._dragging = False
        self._drag_origin_sec = 0.0

    def load_file(self, audio_path: str | Path) -> float:
        try:
            audio, sr = AudioProcessor.load_audio(audio_path)
            self._duration = len(audio) / float(sr) if sr > 0 else 0.0
            self._peaks = self._compute_peaks(audio)
        except Exception:
            self._duration = 0.0
            self._peaks = np.zeros(0, dtype=np.float32)
        self._playhead_sec = 0.0
        self.update()
        return self._duration

    def load_bgm_overlay(self, bgm_path: Optional[str | Path]) -> None:
        if not bgm_path or not Path(bgm_path).exists():
            self._bgm_peaks = np.zeros(0, dtype=np.float32)
            self.update()
            return
        audio, _ = AudioProcessor.load_audio(bgm_path)
        self._bgm_peaks = self._compute_peaks(audio)
        self.update()

    def _compute_peaks(self, audio: np.ndarray) -> np.ndarray:
        if audio.size == 0:
            return np.zeros(0, dtype=np.float32)
        bins = min(700, max(80, self.width() or 500))
        chunks = np.array_split(np.abs(audio), bins)
        return np.array([float(np.max(c)) if len(c) else 0.0 for c in chunks], dtype=np.float32)

    @property
    def duration(self) -> float:
        return self._duration

    def set_playhead(self, sec: float) -> None:
        self._playhead_sec = max(0.0, min(self._duration, sec))
        self.update()

    def set_selection(self, start_sec: Optional[float], end_sec: Optional[float]) -> None:
        self._sel_start_sec = start_sec
        self._sel_end_sec = end_sec
        self.update()

    def _x_to_sec(self, x: float) -> float:
        if self._duration <= 0 or self.width() <= 0:
            return 0.0
        return max(0.0, min(self._duration, (x / float(self.width())) * self._duration))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._duration > 0 and event.button() == Qt.MouseButton.LeftButton:
            sec = self._x_to_sec(event.position().x())
            self._dragging = True
            self._drag_origin_sec = sec
            self.positionClicked.emit(sec)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._duration > 0:
            cur = self._x_to_sec(event.position().x())
            s, e = min(self._drag_origin_sec, cur), max(self._drag_origin_sec, cur)
            if e - s >= 0.05:
                self._sel_start_sec = round(s, 3)
                self._sel_end_sec = round(e, 3)
                self.selectionChanged.emit(self._sel_start_sec, self._sel_end_sec)
                self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._dragging = False

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        ruler_h = 18
        painter.fillRect(0, 0, w, h, QColor("#0B0D14"))
        painter.fillRect(0, 0, w, ruler_h, QColor("#121622"))

        # Time ruler ticks
        if self._duration > 0:
            painter.setFont(QFont("Segoe UI", 8))
            painter.setPen(QColor("#6B7280"))
            ticks = max(4, min(12, w // 90))
            for i in range(ticks + 1):
                tx = int((i / float(ticks)) * (w - 1))
                sec = (i / float(ticks)) * self._duration
                painter.drawLine(tx, ruler_h - 4, tx, ruler_h)
                lbl = f"{int(sec // 60):02d}:{sec % 60:04.1f}"
                if tx + 40 < w:
                    painter.drawText(tx + 3, 12, lbl)

        wave_top = ruler_h
        wave_h = max(20, h - ruler_h)
        mid = wave_top + wave_h / 2.0

        # Center baseline
        painter.setPen(QPen(QColor("#1F2435"), 1))
        painter.drawLine(0, int(mid), w, int(mid))

        if self._peaks.size == 0:
            painter.setPen(QColor("#6B7280"))
            painter.drawText(0, wave_top, w, wave_h, Qt.AlignmentFlag.AlignCenter, "Drop or load audio to preview waveform")
            return

        # Highlight selected region
        if self._sel_start_sec is not None and self._sel_end_sec is not None and self._duration > 0:
            x1 = int((self._sel_start_sec / self._duration) * w)
            x2 = int((self._sel_end_sec / self._duration) * w)
            painter.fillRect(min(x1, x2), wave_top, abs(x2 - x1), wave_h, QColor(99, 102, 241, 55))

        # Optional BGM track overlay (soft amber)
        if self._bgm_peaks.size > 0:
            n_b = len(self._bgm_peaks)
            step_b = w / float(n_b)
            max_b = (wave_h / 2.0) - 10.0
            painter.setPen(QPen(QColor(245, 158, 11, 115), max(1, int(step_b * 0.7))))
            for i, pk in enumerate(self._bgm_peaks):
                x = int(i * step_b + step_b / 2.0)
                amp = max(1.0, float(pk) * max_b * 0.75)
                painter.drawLine(x, int(mid - amp), x, int(mid + amp))

        # Primary voice waveform bars (cyan)
        n = len(self._peaks)
        step = w / float(n)
        max_amp = (wave_h / 2.0) - 6.0
        painter.setPen(QPen(QColor("#22D3EE"), max(1, int(step * 0.7))))
        for i, pk in enumerate(self._peaks):
            x = int(i * step + step / 2.0)
            amp = max(1.0, float(pk) * max_amp)
            painter.drawLine(x, int(mid - amp), x, int(mid + amp))

        # Playhead
        if self._duration > 0:
            px = int((self._playhead_sec / self._duration) * w)
            painter.setPen(QPen(QColor("#F43F5E"), 2))
            painter.drawLine(px, 0, px, h)


class AudioPlayerBar(QWidget):
    """Studio audio preview player with waveform, play/pause/stop, seek, speed, and volume control."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._current_path: str = ""
        self._duration_ms: int = 0
        self._player = None
        self._audio_out = None
        self._media_initialized = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.waveform = WaveformWidget()
        self.waveform.positionClicked.connect(self.seek_seconds)
        layout.addWidget(self.waveform)

        # Row 1: Scrub bar + elapsed/total time + current file
        scrub = QHBoxLayout()
        scrub.setSpacing(6)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.sliderMoved.connect(self._on_slider_moved)

        self.lbl_time = QLabel("00:00 / 00:00")
        self.lbl_time.setObjectName("MutedText")
        self.lbl_file = QLabel("No audio loaded")
        self.lbl_file.setObjectName("MutedText")
        self.lbl_file.setMaximumWidth(140)

        scrub.addWidget(self.slider, 1)
        scrub.addWidget(self.lbl_time)
        scrub.addWidget(self.lbl_file)
        layout.addLayout(scrub)

        # Row 2: Compact Transport + Speed + Volume + Collapsible Waveform toggle
        ctrl = QHBoxLayout()
        ctrl.setSpacing(4)
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setObjectName("PrimaryButton")
        self.btn_pause = QPushButton("⏸")
        self.btn_resume = QPushButton("⏯")
        self.btn_stop = QPushButton("⏹")
        self.btn_replay = QPushButton("↻")
        self.btn_toggle_wave = QPushButton("Wave ▾")
        self.btn_toggle_wave.setCheckable(True)
        self.btn_toggle_wave.setChecked(True)
        self.btn_toggle_wave.setToolTip("Collapse or expand waveform visualization")
        for b in (self.btn_pause, self.btn_resume, self.btn_stop, self.btn_replay, self.btn_toggle_wave):
            b.setObjectName("CompactBtn")
        self.btn_play.setToolTip("Play audio")
        self.btn_pause.setToolTip("Pause playback")
        self.btn_resume.setToolTip("Resume paused playback")
        self.btn_stop.setToolTip("Stop and reset to start")
        self.btn_replay.setToolTip("Replay from beginning")

        self.cmb_rate = QComboBox()
        self.cmb_rate.addItems(["0.75x", "1.0x", "1.25x", "1.5x"])
        self.cmb_rate.setCurrentText("1.0x")
        self.cmb_rate.setFixedWidth(64)
        self.cmb_rate.setToolTip("Playback speed")
        self.cmb_rate.currentTextChanged.connect(self._on_rate_changed)

        self.sld_vol = QSlider(Qt.Orientation.Horizontal)
        self.sld_vol.setRange(0, 100)
        self.sld_vol.setValue(90)
        self.sld_vol.setFixedWidth(68)
        self.sld_vol.setToolTip("Playback Volume")
        self.sld_vol.valueChanged.connect(self._on_vol_changed)

        ctrl.addWidget(self.btn_play)
        ctrl.addWidget(self.btn_pause)
        ctrl.addWidget(self.btn_resume)
        ctrl.addWidget(self.btn_stop)
        ctrl.addWidget(self.btn_replay)
        ctrl.addStretch(1)
        ctrl.addWidget(self.cmb_rate)
        ctrl.addWidget(QLabel("Vol"))
        ctrl.addWidget(self.sld_vol)
        ctrl.addWidget(self.btn_toggle_wave)
        layout.addLayout(ctrl)

        self.btn_play.clicked.connect(self.play)
        self.btn_pause.clicked.connect(self.pause)
        self.btn_resume.clicked.connect(self.resume)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_replay.clicked.connect(self.replay)
        self.btn_toggle_wave.toggled.connect(self._toggle_waveform)

    def _toggle_waveform(self, visible: bool) -> None:
        self.waveform.setVisible(visible)
        self.btn_toggle_wave.setText("Wave ▾" if visible else "Wave ▸")

    def _ensure_media(self) -> None:
        if self._media_initialized:
            return
        self._media_initialized = True
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer  # type: ignore

            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._audio_out.setVolume(self.sld_vol.value() / 100.0)
            self._player.setAudioOutput(self._audio_out)
            self._player.positionChanged.connect(self._on_pos_changed)
            self._player.durationChanged.connect(self._on_dur_changed)
        except Exception:
            self._player = None

    def load(self, file_path: str | Path) -> None:
        p = Path(file_path)
        if not p.exists():
            return
        self._ensure_media()
        self._current_path = str(p)
        self.lbl_file.setText(p.name)
        dur = self.waveform.load_file(p)
        self._duration_ms = int(dur * 1000)
        self.slider.setRange(0, max(1, self._duration_ms))
        self._update_time_label(0, self._duration_ms)
        if self._player is not None:
            self._player.setSource(QUrl.fromLocalFile(str(p.resolve())))

    def play(self) -> None:
        if self._player is not None and self._current_path:
            self._player.play()

    def pause(self) -> None:
        if self._player is not None:
            self._player.pause()

    def resume(self) -> None:
        if self._player is not None and self._current_path:
            self._player.play()

    def stop(self) -> None:
        if self._player is not None:
            self._player.stop()
            self.waveform.set_playhead(0.0)

    def replay(self) -> None:
        if self._player is not None and self._current_path:
            self._player.setPosition(0)
            self.waveform.set_playhead(0.0)
            self._player.play()

    def seek_seconds(self, sec: float) -> None:
        ms = int(sec * 1000)
        if self._player is not None:
            self._player.setPosition(ms)
        self.waveform.set_playhead(sec)

    def play_segment(self, start_sec: float) -> None:
        self.seek_seconds(start_sec)
        self.play()

    def _on_rate_changed(self, txt: str) -> None:
        if self._player is not None:
            try:
                self._player.setPlaybackRate(float(txt.rstrip("x")))
            except ValueError:
                pass

    def _on_vol_changed(self, val: int) -> None:
        if self._audio_out is not None:
            self._audio_out.setVolume(val / 100.0)

    def _on_slider_moved(self, ms: int) -> None:
        self.seek_seconds(ms / 1000.0)

    def _on_pos_changed(self, ms: int) -> None:
        if not self.slider.isSliderDown():
            self.slider.setValue(ms)
        self.waveform.set_playhead(ms / 1000.0)
        self._update_time_label(ms, self._duration_ms)

    def _on_dur_changed(self, ms: int) -> None:
        if ms > 0:
            self._duration_ms = ms
            self.slider.setRange(0, ms)
            self._update_time_label(0, ms)

    def _update_time_label(self, pos_ms: int, dur_ms: int) -> None:
        def fmt(m: int) -> str:
            s = max(0, m // 1000)
            return f"{s // 60:02d}:{s % 60:02d}"

        self.lbl_time.setText(f"{fmt(pos_ms)} / {fmt(dur_ms)}")
