"""Batch Processing page: drag-drop TXT/DOCX/PDF/SRT queue, per-file voice, cancel, retry failed, naming templates."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models import GenerationRequest, SUPPORTED_LANGUAGES, VoiceSettings
from app.services.audio_processor import AudioProcessor
from app.services.export_service import render_export_filename
from app.services.text_processor import TextProcessor
from app.ui.app_context import AppContext
from app.ui.widgets.workers import TaskWorker


class BatchGenerationPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self.setAcceptDrops(True)
        self._files: List[Path] = []
        self._active_worker: Optional[TaskWorker] = None
        self._build_ui()
        self._refresh_voices()
        self.ctx.voiceLibraryChanged.connect(self._refresh_voices)
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("batch_title")))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [
            url.toLocalFile()
            for url in event.mimeData().urls()
            if Path(url.toLocalFile()).suffix.lower() in (".txt", ".md", ".docx", ".pdf", ".srt")
        ]
        if paths:
            self._add_file_paths(paths)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("batch_title"))
        self.lbl_title.setObjectName("PageTitle")
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()

        self.cmb_engine = QComboBox()
        for eng in self.ctx.model_manager.list_engines():
            self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_fmt = QComboBox()
        self.cmb_fmt.addItems(["wav", "mp3", "flac", "m4a", "ogg"])
        self.cmb_global_voice = QComboBox()

        hdr.addWidget(QLabel("Engine:"))
        hdr.addWidget(self.cmb_engine)
        hdr.addWidget(QLabel("Language:"))
        hdr.addWidget(self.cmb_lang)
        hdr.addWidget(QLabel("Format:"))
        hdr.addWidget(self.cmb_fmt)
        root.addLayout(hdr)

        bar = QHBoxLayout()
        btn_add = QPushButton("Import Documents (TXT/DOCX/PDF/SRT)")
        btn_add.clicked.connect(self._import_files)
        btn_apply_all = QPushButton("Assign Voice to All")
        btn_apply_all.clicked.connect(self._assign_voice_to_all)
        btn_retry = QPushButton("Retry Failed")
        btn_retry.clicked.connect(lambda: self._start_batch(only_failed=True))
        btn_clear = QPushButton("Clear Queue")
        btn_clear.clicked.connect(self._clear_queue)

        bar.addWidget(btn_add)
        bar.addWidget(QLabel("Global Voice:"))
        bar.addWidget(self.cmb_global_voice, 1)
        bar.addWidget(btn_apply_all)
        bar.addWidget(btn_retry)
        bar.addWidget(btn_clear)
        root.addLayout(bar)

        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["File", "Characters", "Assigned Voice", "Status", "Output Path"])
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.tbl, 1)

        foot = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.btn_run = QPushButton("Start Batch Processing")
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.clicked.connect(lambda: self._start_batch(only_failed=False))
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setObjectName("DangerButton")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_batch)

        foot.addWidget(self.progress, 1)
        foot.addWidget(self.btn_run)
        foot.addWidget(self.btn_cancel)
        root.addLayout(foot)

    def _refresh_voices(self) -> None:
        self.cmb_global_voice.clear()
        self.cmb_global_voice.addItem("Default Engine Voice", "")
        for v in self.ctx.voice_library.list_voices():
            self.cmb_global_voice.addItem(f"{v.name} [{v.engine_id}]", v.voice_id)

    def _import_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Documents", "", "Documents (*.txt *.md *.docx *.pdf *.srt);;All Files (*)"
        )
        if paths:
            self._add_file_paths(paths)

    def _add_file_paths(self, paths: List[str]) -> None:
        for p in paths:
            fp = Path(p)
            self._files.append(fp)
            try:
                txt = TextProcessor.import_file(fp)
            except Exception:
                txt = ""
            r = self.tbl.rowCount()
            self.tbl.insertRow(r)
            it = QTableWidgetItem(fp.name)
            it.setData(Qt.ItemDataRole.UserRole, str(fp))
            self.tbl.setItem(r, 0, it)
            self.tbl.setItem(r, 1, QTableWidgetItem(str(len(txt))))

            cmb = QComboBox()
            cmb.addItem("Default Engine Voice", "")
            for v in self.ctx.voice_library.list_voices():
                cmb.addItem(f"{v.name} [{v.engine_id}]", v.voice_id)
            self.tbl.setCellWidget(r, 2, cmb)
            self.tbl.setItem(r, 3, QTableWidgetItem("Queued"))
            self.tbl.setItem(r, 4, QTableWidgetItem(""))

    def _assign_voice_to_all(self) -> None:
        vid = self.cmb_global_voice.currentData()
        for r in range(self.tbl.rowCount()):
            cmb = self.tbl.cellWidget(r, 2)
            if isinstance(cmb, QComboBox):
                idx = cmb.findData(vid)
                if idx >= 0:
                    cmb.setCurrentIndex(idx)

    def _clear_queue(self) -> None:
        self._files.clear()
        self.tbl.setRowCount(0)
        self.progress.setValue(0)

    def _cancel_batch(self) -> None:
        if self._active_worker is not None:
            self._active_worker.cancel()

    def _start_batch(self, only_failed: bool = False) -> None:
        rows = self.tbl.rowCount()
        if rows == 0:
            QMessageBox.information(self, "Empty Queue", "Import or drop document files first.")
            return

        engine_id = self.cmb_engine.currentData()
        language = self.cmb_lang.currentText()
        fmt = self.cmb_fmt.currentText()
        out_dir = Path(self.ctx.current_project.root_path) / "exports" / f"batch_{uuid.uuid4().hex[:6]}"
        out_dir.mkdir(parents=True, exist_ok=True)

        jobs = []
        for r in range(rows):
            st_item = self.tbl.item(r, 3)
            if only_failed and st_item and not st_item.text().startswith("Failed"):
                continue
            fp = str(self.tbl.item(r, 0).data(Qt.ItemDataRole.UserRole))
            cmb = self.tbl.cellWidget(r, 2)
            vid = cmb.currentData() if isinstance(cmb, QComboBox) else ""
            jobs.append((r, fp, vid))

        if not jobs:
            QMessageBox.information(self, "Nothing to Run", "No matching items in the queue.")
            return

        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)

        def _run(progress_cb, cancel_check):
            results = []
            total = len(jobs)
            for idx, (row_i, fp, vid) in enumerate(jobs, start=1):
                if cancel_check():
                    results.append((row_i, "Cancelled", ""))
                    continue
                try:
                    text = TextProcessor.import_file(fp)
                    voice = self.ctx.voice_library.get_voice(vid) if vid else None
                    out_name = render_export_filename(
                        self.ctx.settings.export_naming_template,
                        project=self.ctx.current_project.name,
                        name=Path(fp).stem,
                        index=idx,
                        ext="wav",
                    )
                    wav_path = out_dir / out_name
                    chunks = TextProcessor.chunk_text(text, max_chars=450)
                    chunk_files = []
                    for ci, ch in enumerate(chunks):
                        c_wav = out_dir / f"_tmp_{idx}_{ci}.wav"
                        req = GenerationRequest(
                            text=ch,
                            engine_id=voice.engine_id if voice else engine_id,
                            language=language,
                            output_path=str(c_wav),
                            voice_id=vid or None,
                            voice_profile=voice,
                            voice_prompt=voice.voice_prompt if voice else "",
                            settings=voice.settings if voice else VoiceSettings(),
                            project_id=self.ctx.current_project.project_id,
                        )
                        res = self.ctx.model_manager.synthesize_with_fallback(req, allow_fallback=True)
                        if not res.success:
                            raise RuntimeError(res.error_message)
                        chunk_files.append(res.audio_path)

                    if len(chunk_files) == 1:
                        Path(chunk_files[0]).replace(wav_path)
                    else:
                        AudioProcessor.merge_audio(chunk_files, wav_path, pause_ms=180)
                        for cf in chunk_files:
                            Path(cf).unlink(missing_ok=True)

                    final_path = str(wav_path)
                    if fmt != "wav":
                        final_name = Path(out_name).with_suffix(f".{fmt}")
                        final_path = AudioProcessor.export_audio(wav_path, out_dir / final_name, fmt=fmt)
                    results.append((row_i, "Completed", final_path))
                except Exception as exc:
                    results.append((row_i, f"Failed: {exc}", ""))
                progress_cb(int((idx / total) * 100), f"Processed {idx}/{total}: {Path(fp).name}")
            return results

        worker = TaskWorker(_run, pass_progress=True, pass_cancel=True)
        self._active_worker = worker
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(self._on_batch_done)
        worker.signals.error.connect(self._on_batch_error)
        self.ctx.thread_pool.start(worker)

    def _on_batch_done(self, results) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        ok_count = 0
        for row_i, status, out_path in results:
            self.tbl.setItem(row_i, 3, QTableWidgetItem(status))
            self.tbl.setItem(row_i, 4, QTableWidgetItem(out_path))
            if status == "Completed":
                ok_count += 1
        QMessageBox.information(self, "Batch Complete", f"Completed {ok_count}/{len(results)} file(s).")

    def _on_batch_error(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        QMessageBox.critical(self, "Batch Error", err)
