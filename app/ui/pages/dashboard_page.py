"""Dashboard overview page: KPIs, quick production actions, async hardware gauges, recent projects & history."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.hardware import HardwareSnapshot, get_hardware_snapshot
from app.ui.app_context import AppContext
from app.ui.widgets.workers import TaskWorker


class DashboardPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._hw_busy = False
        self._build_ui()

        self._timer = QTimer(self)
        self._timer.setInterval(4000)
        self._timer.timeout.connect(self.refresh)
        self._timer.start()

        self.ctx.historyUpdated.connect(self.refresh_tables)
        self.ctx.projectChanged.connect(lambda _p: self.refresh_tables())
        self.ctx.engineStatusChanged.connect(self.refresh_tables)
        self.ctx.uiLanguageChanged.connect(self._retranslate)
        self.refresh()

    def _stat_card(self, title: str, initial: str = "0") -> tuple[QFrame, QLabel, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lbl_t = QLabel(title)
        lbl_t.setObjectName("MutedText")
        lbl_v = QLabel(initial)
        lbl_v.setObjectName("StatValue")
        lay.addWidget(lbl_t)
        lay.addWidget(lbl_v)
        return card, lbl_t, lbl_v

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("dashboard_title"))
        self.lbl_title.setObjectName("PageTitle")
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh)
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(btn_refresh)
        root.addLayout(hdr)

        # KPI Cards
        grid = QGridLayout()
        c1, self.lbl_k1, self.val_gen = self._stat_card(self.ctx.i18n.t("kpi_generated"))
        c2, self.lbl_k2, self.val_voices = self._stat_card(self.ctx.i18n.t("kpi_voices"))
        c3, self.lbl_k3, self.val_projects = self._stat_card(self.ctx.i18n.t("kpi_projects"))
        c4, self.lbl_k4, self.val_engine = self._stat_card(self.ctx.i18n.t("kpi_engine"), "VoxCPM 2")
        grid.addWidget(c1, 0, 0)
        grid.addWidget(c2, 0, 1)
        grid.addWidget(c3, 0, 2)
        grid.addWidget(c4, 0, 3)
        root.addLayout(grid)

        # Quick Production Actions
        quick_card = QFrame()
        quick_card.setObjectName("Card")
        q_outer = QVBoxLayout(quick_card)
        self.lbl_quick = QLabel(self.ctx.i18n.t("quick_actions"))
        self.lbl_quick.setObjectName("SectionTitle")
        q_outer.addWidget(self.lbl_quick)

        q_row = QHBoxLayout()
        quick_buttons = [
            ("New Text-to-Speech", 1, "PrimaryButton"),
            ("Khmer Voice Library", 2, "AccentButton"),
            ("Character Manager", 3, ""),
            ("Clone a Voice", 4, ""),
            ("Projects & Export", 5, ""),
            ("Audio Editor", 6, ""),
            ("AI Models Manager", 11, ""),
        ]
        for label, page_idx, obj_name in quick_buttons:
            btn = QPushButton(label)
            if obj_name:
                btn.setObjectName(obj_name)
            btn.clicked.connect(lambda _=False, idx=page_idx: self.ctx.navigateToPage.emit(idx))
            q_row.addWidget(btn)
        q_outer.addLayout(q_row)
        root.addWidget(quick_card)

        # Hardware Telemetry Card with live progress bars
        hw_card = QFrame()
        hw_card.setObjectName("Card")
        hw_lay = QGridLayout(hw_card)
        self.lbl_hw_title = QLabel(self.ctx.i18n.t("hw_section"))
        self.lbl_hw_title.setObjectName("SectionTitle")
        self.lbl_model_status = QLabel("Engine Status: -")
        self.lbl_gpu = QLabel("GPU: Detecting...")
        self.lbl_ffmpeg = QLabel("FFmpeg: -")
        self.lbl_ffmpeg.setObjectName("Badge")

        self.bar_cpu = QProgressBar()
        self.bar_cpu.setFormat("CPU: %p%")
        self.bar_ram = QProgressBar()
        self.bar_ram.setFormat("RAM: %p%")
        self.bar_vram = QProgressBar()
        self.bar_vram.setFormat("VRAM: %p%")

        hw_lay.addWidget(self.lbl_hw_title, 0, 0, 1, 2)
        hw_lay.addWidget(self.lbl_ffmpeg, 0, 2, Qt.AlignmentFlag.AlignRight)
        hw_lay.addWidget(self.lbl_model_status, 1, 0)
        hw_lay.addWidget(self.lbl_gpu, 1, 1, 1, 2)
        hw_lay.addWidget(self.bar_cpu, 2, 0)
        hw_lay.addWidget(self.bar_ram, 2, 1)
        hw_lay.addWidget(self.bar_vram, 2, 2)
        root.addWidget(hw_card)

        # Resizable splitter for Recent Projects & Recent History
        splitter = QSplitter(Qt.Orientation.Horizontal)

        proj_card = QFrame()
        proj_card.setObjectName("Card")
        p_lay = QVBoxLayout(proj_card)
        self.lbl_recent_proj = QLabel(self.ctx.i18n.t("recent_projects"))
        self.lbl_recent_proj.setObjectName("SectionTitle")
        self.tbl_projects = QTableWidget(0, 3)
        self.tbl_projects.setHorizontalHeaderLabels(["Project", "Engine", "Updated"])
        self.tbl_projects.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_projects.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_projects.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_projects.cellDoubleClicked.connect(self._open_project_row)
        p_lay.addWidget(self.lbl_recent_proj)
        p_lay.addWidget(self.tbl_projects)
        splitter.addWidget(proj_card)

        hist_card = QFrame()
        hist_card.setObjectName("Card")
        h_lay = QVBoxLayout(hist_card)
        self.lbl_recent_hist = QLabel(self.ctx.i18n.t("recent_history"))
        self.lbl_recent_hist.setObjectName("SectionTitle")
        self.tbl_history = QTableWidget(0, 5)
        self.tbl_history.setHorizontalHeaderLabels(["Time", "Engine", "Voice", "Language", "Status"])
        self.tbl_history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl_history.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_history.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_history.cellDoubleClicked.connect(self._open_history_row)
        h_lay.addWidget(self.lbl_recent_hist)
        h_lay.addWidget(self.tbl_history)
        splitter.addWidget(hist_card)
        splitter.setSizes([420, 740])

        root.addWidget(splitter, 1)

    def _retranslate(self, _lang: str) -> None:
        t = self.ctx.i18n.t
        self.lbl_title.setText(t("dashboard_title"))
        self.lbl_k1.setText(t("kpi_generated"))
        self.lbl_k2.setText(t("kpi_voices"))
        self.lbl_k3.setText(t("kpi_projects"))
        self.lbl_k4.setText(t("kpi_engine"))
        self.lbl_quick.setText(t("quick_actions"))
        self.lbl_hw_title.setText(t("hw_section"))
        self.lbl_recent_proj.setText(t("recent_projects"))
        self.lbl_recent_hist.setText(t("recent_history"))

    def refresh_tables(self) -> None:
        stats = self.ctx.db.get_stats()
        mins = round(stats["total_duration_sec"] / 60.0, 1)
        self.val_gen.setText(f"{stats['total_generated']} ({mins}m)")
        self.val_voices.setText(str(stats["saved_voices"]))
        self.val_projects.setText(str(stats["total_projects"]))

        eng = self.ctx.model_manager.get_engine(self.ctx.model_manager.active_engine_id)
        self.val_engine.setText(eng.capabilities.display_name)
        self.lbl_model_status.setText(f"Active Engine: {eng.capabilities.display_name} — {eng.status} ({eng.device.upper()})")

        projs = self.ctx.project_service.list_projects()[:10]
        self.tbl_projects.setRowCount(len(projs))
        for r, p in enumerate(projs):
            it = QTableWidgetItem(p.name)
            it.setData(Qt.ItemDataRole.UserRole, p.project_id)
            self.tbl_projects.setItem(r, 0, it)
            self.tbl_projects.setItem(r, 1, QTableWidgetItem(p.default_engine))
            self.tbl_projects.setItem(r, 2, QTableWidgetItem(p.updated_at))

        hist = self.ctx.db.list_history(15)
        self.tbl_history.setRowCount(len(hist))
        for r, h in enumerate(hist):
            it = QTableWidgetItem(h["created_at"])
            it.setData(Qt.ItemDataRole.UserRole, h.get("audio_path", ""))
            self.tbl_history.setItem(r, 0, it)
            self.tbl_history.setItem(r, 1, QTableWidgetItem(h["engine_id"]))
            self.tbl_history.setItem(r, 2, QTableWidgetItem(h["voice_name"] or "-"))
            self.tbl_history.setItem(r, 3, QTableWidgetItem(h["language"]))
            self.tbl_history.setItem(r, 4, QTableWidgetItem(h["status"]))

    def refresh(self) -> None:
        self.refresh_tables()
        if self._hw_busy:
            return
        self._hw_busy = True
        worker = TaskWorker(get_hardware_snapshot, self.ctx.settings.compute_device, False)
        worker.signals.finished.connect(self._apply_hardware)
        worker.signals.error.connect(lambda _e: setattr(self, "_hw_busy", False))
        self.ctx.thread_pool.start(worker)

    def _apply_hardware(self, hw: HardwareSnapshot) -> None:
        self._hw_busy = False
        cuda_txt = f"CUDA {hw.cuda_version}" if hw.gpu_available else "CPU Fallback"
        self.lbl_gpu.setText(f"GPU: {hw.gpu_name} | {cuda_txt} | Recommended: {hw.recommended_device.upper()} ({hw.recommended_dtype})")
        self.lbl_ffmpeg.setText("FFmpeg: Ready" if hw.ffmpeg_available else "FFmpeg: Missing")

        self.bar_cpu.setValue(int(min(100, max(0, hw.cpu_percent))))
        self.bar_cpu.setFormat(f"CPU: {hw.cpu_percent:.0f}% ({hw.cpu_count} cores)")
        self.bar_ram.setValue(int(min(100, max(0, hw.ram_percent))))
        self.bar_ram.setFormat(f"RAM: {hw.ram_used_gb:.1f} / {hw.ram_total_gb:.1f} GB")
        if hw.vram_total_gb > 0:
            vram_pct = int(min(100, (hw.vram_used_gb / hw.vram_total_gb) * 100))
            self.bar_vram.setValue(vram_pct)
            self.bar_vram.setFormat(f"VRAM: {hw.vram_used_gb:.2f} / {hw.vram_total_gb:.2f} GB")
        else:
            self.bar_vram.setValue(0)
            self.bar_vram.setFormat("VRAM: N/A (CPU)")

    def _open_project_row(self, row: int, _col: int) -> None:
        it = self.tbl_projects.item(row, 0)
        if not it:
            return
        pid = str(it.data(Qt.ItemDataRole.UserRole) or "")
        proj = self.ctx.project_service.get_project(pid)
        if proj:
            self.ctx.set_current_project(proj)
            self.ctx.statusMessage.emit(f"Switched active project to '{proj.name}'.")

    def _open_history_row(self, row: int, _col: int) -> None:
        it = self.tbl_history.item(row, 0)
        if not it:
            return
        path = str(it.data(Qt.ItemDataRole.UserRole) or "")
        if path and Path(path).exists():
            self.ctx.openAudioInEditor.emit(path)
