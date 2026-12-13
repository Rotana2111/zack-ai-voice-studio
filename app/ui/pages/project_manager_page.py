"""History, Projects & Export Center: New/Open/Save/Save As/Recovery, full History browser, Multi-File Export Center."""

from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.services.export_service import ExportService
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar
from app.ui.widgets.workers import TaskWorker


class ProjectManagerPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._export_files: List[str] = []
        self._build_ui()
        self.refresh()
        self.ctx.projectChanged.connect(lambda _p: self.refresh())
        self.ctx.historyUpdated.connect(self.refresh_history)
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("projects_title")))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("projects_title"))
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_active = QLabel()
        self.lbl_active.setObjectName("Badge")
        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_active)
        hdr.addStretch()
        root.addLayout(hdr)

        self.tabs = QTabWidget()

        # --- Tab 1: Projects ---
        proj_tab = QWidget()
        p_lay = QVBoxLayout(proj_tab)

        p_top = QHBoxLayout()
        btn_new = QPushButton("New Project")
        btn_new.setObjectName("PrimaryButton")
        btn_open_dir = QPushButton("Open Folder...")
        btn_save_as = QPushButton("Save Project As...")
        btn_new.clicked.connect(self._new_project)
        btn_open_dir.clicked.connect(self._open_project_folder)
        btn_save_as.clicked.connect(self._save_project_as)
        for b in (btn_new, btn_open_dir, btn_save_as):
            p_top.addWidget(b)
        p_top.addStretch()
        p_lay.addLayout(p_top)

        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Active", "Project Name", "Default Engine", "Root Folder", "Updated"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        p_lay.addWidget(self.tbl, 1)

        acts = QHBoxLayout()
        btn_open = QPushButton("Set Active Project")
        btn_open.setObjectName("PrimaryButton")
        btn_ren = QPushButton("Rename")
        btn_dup = QPushButton("Duplicate")
        btn_clear = QPushButton("Clear Temp/Generated Files (Preserves Voice Library)")
        btn_del = QPushButton("Delete Project")
        btn_del.setObjectName("DangerButton")

        btn_open.clicked.connect(self._activate_project)
        btn_ren.clicked.connect(self._rename_project)
        btn_dup.clicked.connect(self._duplicate_project)
        btn_clear.clicked.connect(self._clear_workspace)
        btn_del.clicked.connect(self._delete_project)

        for b in (btn_open, btn_ren, btn_dup, btn_clear, btn_del):
            acts.addWidget(b)
        p_lay.addLayout(acts)
        self.tabs.addTab(proj_tab, "Projects & Auto-Recovery")

        # --- Tab 2: Generation History ---
        hist_tab = QWidget()
        h_lay = QVBoxLayout(hist_tab)

        self.tbl_hist = QTableWidget(0, 7)
        self.tbl_hist.setHorizontalHeaderLabels(["Time", "Engine", "Voice", "Language", "Duration", "Text Preview", "Status"])
        self.tbl_hist.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.tbl_hist.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_hist.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_hist.cellDoubleClicked.connect(self._play_history_row)
        h_lay.addWidget(self.tbl_hist, 1)

        h_acts = QHBoxLayout()
        btn_h_play = QPushButton("▶ Play Selected")
        btn_h_edit = QPushButton("Open in Audio Editor")
        btn_h_del = QPushButton("Remove Entry")
        btn_h_del.setObjectName("DangerButton")
        btn_h_play.clicked.connect(lambda: self._play_history_row(self.tbl_hist.currentRow(), 0))
        btn_h_edit.clicked.connect(self._send_history_to_editor)
        btn_h_del.clicked.connect(self._delete_history_row)
        for b in (btn_h_play, btn_h_edit, btn_h_del):
            h_acts.addWidget(b)
        h_acts.addStretch()
        h_lay.addLayout(h_acts)

        self.hist_player = AudioPlayerBar()
        h_lay.addWidget(self.hist_player)
        self.tabs.addTab(hist_tab, "Generation History")

        # --- Tab 3: Multi-File Export Center ---
        exp_tab = QWidget()
        e_lay = QVBoxLayout(exp_tab)

        audio_box = QGroupBox("Multi-File Audio Batch Exporter (WAV / MP3 / FLAC / OGG / M4A)")
        af = QFormLayout(audio_box)
        pick_row = QHBoxLayout()
        btn_add_exp = QPushButton("Add Audio Files...")
        btn_add_proj = QPushButton("Add All Generated Audio from Active Project")
        btn_clear_exp = QPushButton("Clear List")
        btn_add_exp.clicked.connect(self._add_export_files)
        btn_add_proj.clicked.connect(self._add_project_audio)
        btn_clear_exp.clicked.connect(self._clear_export_files)
        for b in (btn_add_exp, btn_add_proj, btn_clear_exp):
            pick_row.addWidget(b)
        af.addRow("Source Files:", pick_row)

        self.lst_export = QListWidget()
        self.lst_export.setMaximumHeight(110)
        af.addRow(self.lst_export)

        opt_row = QHBoxLayout()
        self.cmb_exp_fmt = QComboBox()
        self.cmb_exp_fmt.addItems(["wav", "mp3", "flac", "ogg", "m4a"])
        self.cmb_exp_sr = QComboBox()
        for sr in (22050, 24000, 44100, 48000):
            self.cmb_exp_sr.addItem(f"{sr} Hz", sr)
        self.cmb_exp_sr.setCurrentIndex(3)
        self.cmb_exp_ch = QComboBox()
        self.cmb_exp_ch.addItem("Mono", 1)
        self.cmb_exp_ch.addItem("Stereo", 2)
        self.cmb_exp_br = QComboBox()
        self.cmb_exp_br.addItems(["128k", "192k", "256k", "320k"])
        self.cmb_exp_br.setCurrentText("192k")
        opt_row.addWidget(self.cmb_exp_fmt)
        opt_row.addWidget(self.cmb_exp_sr)
        opt_row.addWidget(self.cmb_exp_ch)
        opt_row.addWidget(self.cmb_exp_br)
        af.addRow("Format / SR / Ch / Bitrate:", opt_row)

        self.edt_template = QLineEdit(self.ctx.settings.export_naming_template)
        self.edt_exp_dir = QLineEdit(self.ctx.settings.export_dir)
        btn_exp_browse = QPushButton("Browse...")
        btn_exp_browse.clicked.connect(self._pick_export_dir)
        dir_row = QHBoxLayout()
        dir_row.addWidget(self.edt_exp_dir, 1)
        dir_row.addWidget(btn_exp_browse)
        af.addRow("Naming Template:", self.edt_template)
        af.addRow("Output Folder:", dir_row)

        btn_run_exp = QPushButton("Export All Audio Files")
        btn_run_exp.setObjectName("PrimaryButton")
        btn_run_exp.clicked.connect(self._run_batch_export)
        af.addRow(btn_run_exp)
        e_lay.addWidget(audio_box)

        # Video Remux Box (MP4 with generated/translated audio preserving video quality)
        vid_box = QGroupBox("Video Export: Replace Video Audio (Preserves Original Video Quality)")
        vf = QFormLayout(vid_box)
        self.edt_mux_vid = QLineEdit()
        btn_pick_v = QPushButton("Pick Video...")
        btn_pick_v.clicked.connect(lambda: self._pick_file(self.edt_mux_vid, "Videos (*.mp4 *.mkv *.mov)"))
        vr = QHBoxLayout()
        vr.addWidget(self.edt_mux_vid, 1)
        vr.addWidget(btn_pick_v)

        self.edt_mux_aud = QLineEdit()
        btn_pick_a = QPushButton("Pick Audio...")
        btn_pick_a.clicked.connect(lambda: self._pick_file(self.edt_mux_aud, "Audio (*.wav *.mp3 *.flac *.m4a)"))
        ar = QHBoxLayout()
        ar.addWidget(self.edt_mux_aud, 1)
        ar.addWidget(btn_pick_a)

        btn_mux = QPushButton("Export MP4 with Replaced Audio")
        btn_mux.setObjectName("AccentButton")
        btn_mux.clicked.connect(self._run_video_mux)
        vf.addRow("Source Video:", vr)
        vf.addRow("New Audio Track:", ar)
        vf.addRow(btn_mux)
        e_lay.addWidget(vid_box)

        self.exp_progress = QProgressBar()
        self.exp_progress.setValue(0)
        e_lay.addWidget(self.exp_progress)
        e_lay.addStretch()

        self.tabs.addTab(exp_tab, "Export Center (Audio / Video)")
        root.addWidget(self.tabs, 1)

    def _selected_project_id(self) -> str:
        r = self.tbl.currentRow()
        if r < 0:
            return ""
        it = self.tbl.item(r, 1)
        return str(it.data(Qt.ItemDataRole.UserRole) or "")

    def refresh(self) -> None:
        self.lbl_active.setText(f"Active: {self.ctx.current_project.name}")
        projects = self.ctx.project_service.list_projects()
        self.tbl.setRowCount(len(projects))
        for r, p in enumerate(projects):
            is_cur = p.project_id == self.ctx.current_project.project_id
            self.tbl.setItem(r, 0, QTableWidgetItem("● Active" if is_cur else ""))
            it = QTableWidgetItem(p.name)
            it.setData(Qt.ItemDataRole.UserRole, p.project_id)
            self.tbl.setItem(r, 1, it)
            self.tbl.setItem(r, 2, QTableWidgetItem(p.default_engine))
            self.tbl.setItem(r, 3, QTableWidgetItem(p.root_path))
            self.tbl.setItem(r, 4, QTableWidgetItem(p.updated_at))
        self.refresh_history()

    def refresh_history(self) -> None:
        hist = self.ctx.db.list_history(100)
        self.tbl_hist.setRowCount(len(hist))
        for r, h in enumerate(hist):
            it = QTableWidgetItem(h["created_at"])
            it.setData(Qt.ItemDataRole.UserRole, (h["id"], h.get("audio_path", "")))
            self.tbl_hist.setItem(r, 0, it)
            self.tbl_hist.setItem(r, 1, QTableWidgetItem(h["engine_id"]))
            self.tbl_hist.setItem(r, 2, QTableWidgetItem(h["voice_name"] or "-"))
            self.tbl_hist.setItem(r, 3, QTableWidgetItem(h["language"]))
            self.tbl_hist.setItem(r, 4, QTableWidgetItem(f"{h.get('duration_sec', 0.0):.2f}s"))
            self.tbl_hist.setItem(r, 5, QTableWidgetItem(h.get("text_preview", "")))
            self.tbl_hist.setItem(r, 6, QTableWidgetItem(h["status"]))

    def _new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "New Project", "Project Name:")
        if ok and name.strip():
            proj = self.ctx.project_service.create_project(name.strip())
            self.ctx.set_current_project(proj)
            self.refresh()

    def _open_project_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open Studio Project Folder", self.ctx.settings.project_dir)
        if folder:
            proj = self.ctx.project_service.open_project_from_folder(folder)
            self.ctx.set_current_project(proj)
            self.refresh()

    def _save_project_as(self) -> None:
        pid = self._selected_project_id() or self.ctx.current_project.project_id
        name, ok = QInputDialog.getText(self, "Save Project As", "New Project Name:")
        if not ok or not name.strip():
            return
        folder = QFileDialog.getExistingDirectory(self, "Choose Parent Folder", self.ctx.settings.project_dir)
        if not folder:
            return
        new_proj = self.ctx.project_service.save_project_as(pid, name.strip(), folder)
        if new_proj:
            self.ctx.set_current_project(new_proj)
            self.refresh()
            QMessageBox.information(self, "Saved As", f"Project saved to:\n{new_proj.root_path}")

    def _activate_project(self) -> None:
        pid = self._selected_project_id()
        if not pid:
            return
        proj = self.ctx.project_service.get_project(pid)
        if proj:
            self.ctx.set_current_project(proj)
            self.refresh()

    def _rename_project(self) -> None:
        pid = self._selected_project_id()
        if not pid:
            return
        name, ok = QInputDialog.getText(self, "Rename Project", "New Name:")
        if ok and name.strip():
            proj = self.ctx.project_service.rename_project(pid, name.strip())
            if proj and proj.project_id == self.ctx.current_project.project_id:
                self.ctx.set_current_project(proj)
            self.refresh()

    def _duplicate_project(self) -> None:
        pid = self._selected_project_id()
        if pid:
            self.ctx.project_service.duplicate_project(pid)
            self.refresh()

    def _clear_workspace(self) -> None:
        pid = self._selected_project_id() or self.ctx.current_project.project_id
        ans = QMessageBox.question(
            self,
            "Clear Workspace",
            "Clear generated audio and preview files in this project?\n"
            "Your saved voices in Voice Library will NOT be affected.",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.ctx.project_service.clear_project_workspace(pid)
            QMessageBox.information(self, "Cleared", "Temporary and generated workspace files cleared.")

    def _delete_project(self) -> None:
        pid = self._selected_project_id()
        if not pid:
            return
        if pid == self.ctx.current_project.project_id:
            QMessageBox.warning(self, "Active Project", "Switch to another project before deleting the active one.")
            return
        ans = QMessageBox.question(
            self,
            "Delete Project",
            "Delete this project and its local workspace folder?\nVoice Library remains intact.",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.ctx.project_service.delete_project(pid, delete_files=True)
            self.refresh()

    # --- History actions ---

    def _selected_history_data(self) -> tuple[int, str]:
        r = self.tbl_hist.currentRow()
        if r < 0:
            return -1, ""
        it = self.tbl_hist.item(r, 0)
        data = it.data(Qt.ItemDataRole.UserRole)
        return (int(data[0]), str(data[1])) if isinstance(data, tuple) else (-1, "")

    def _play_history_row(self, row: int, _col: int) -> None:
        if row < 0:
            return
        it = self.tbl_hist.item(row, 0)
        data = it.data(Qt.ItemDataRole.UserRole) if it else None
        path = str(data[1]) if isinstance(data, tuple) else ""
        if path and Path(path).exists():
            self.hist_player.load(path)
            self.hist_player.play()
        else:
            QMessageBox.information(self, "File Missing", "Audio file no longer exists on disk.")

    def _send_history_to_editor(self) -> None:
        _, path = self._selected_history_data()
        if path and Path(path).exists():
            self.ctx.openAudioInEditor.emit(path)

    def _delete_history_row(self) -> None:
        hid, _ = self._selected_history_data()
        if hid >= 0:
            self.ctx.db.delete_history_entry(hid)
            self.refresh_history()

    # --- Export Center ---

    def _add_export_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add Audio Files", "", "Audio (*.wav *.mp3 *.flac *.m4a *.ogg)")
        for p in paths:
            if p not in self._export_files:
                self._export_files.append(p)
                self.lst_export.addItem(p)

    def _add_project_audio(self) -> None:
        gen_dir = Path(self.ctx.current_project.root_path) / "generated_audio"
        if gen_dir.exists():
            for fp in sorted(gen_dir.glob("*.wav")):
                s = str(fp)
                if s not in self._export_files:
                    self._export_files.append(s)
                    self.lst_export.addItem(s)

    def _clear_export_files(self) -> None:
        self._export_files.clear()
        self.lst_export.clear()

    def _pick_export_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Select Export Folder", self.edt_exp_dir.text())
        if d:
            self.edt_exp_dir.setText(d)

    def _pick_file(self, target_edit: QLineEdit, flt: str) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Select File", "", flt)
        if p:
            target_edit.setText(p)

    def _run_batch_export(self) -> None:
        if not self._export_files:
            QMessageBox.warning(self, "No Files", "Add one or more audio files to export.")
            return
        self.exp_progress.setValue(10)
        worker = TaskWorker(
            ExportService.batch_export_audio,
            list(self._export_files),
            self.edt_exp_dir.text().strip() or self.ctx.settings.export_dir,
            fmt=self.cmb_exp_fmt.currentText(),
            sample_rate=self.cmb_exp_sr.currentData(),
            channels=self.cmb_exp_ch.currentData(),
            bitrate=self.cmb_exp_br.currentText(),
            naming_template=self.edt_template.text().strip() or "{project}_{name}_{index}",
            project_name=self.ctx.current_project.name,
            pass_progress=True,
        )
        worker.signals.progress.connect(lambda p, m: (self.exp_progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(
            lambda out: (self.exp_progress.setValue(100), QMessageBox.information(self, "Batch Exported", f"Exported {len(out)} file(s) to:\n{self.edt_exp_dir.text()}"))
        )
        worker.signals.error.connect(lambda e: (self.exp_progress.setValue(0), QMessageBox.critical(self, "Export Error", e)))
        self.ctx.thread_pool.start(worker)

    def _run_video_mux(self) -> None:
        vid = self.edt_mux_vid.text().strip()
        aud = self.edt_mux_aud.text().strip()
        if not vid or not aud:
            QMessageBox.warning(self, "Missing Files", "Select both Source Video and New Audio Track.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save Exported MP4", str(Path(self.edt_exp_dir.text() or self.ctx.settings.export_dir) / "studio_video_dubbed.mp4"), "MP4 (*.mp4)"
        )
        if not out:
            return
        self.exp_progress.setValue(25)
        worker = TaskWorker(ExportService.export_video_with_audio, vid, aud, out)
        worker.signals.finished.connect(
            lambda p: (self.exp_progress.setValue(100), QMessageBox.information(self, "Video Exported", f"Saved MP4 to:\n{p}"))
        )
        worker.signals.error.connect(lambda e: (self.exp_progress.setValue(0), QMessageBox.critical(self, "Video Export Error", e)))
        self.ctx.thread_pool.start(worker)
