"""AI Models Manager page: TTS, STT (Whisper), VAD (Silero), Translation models with size, license, Khmer matrix, install/update/delete/test."""

from __future__ import annotations

import subprocess
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from app.core.hardware import get_hardware_snapshot
from app.ui.app_context import AppContext
from app.ui.widgets.workers import TaskWorker


class ModelManagerPage(QWidget):
    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._build_ui()
        self.refresh()
        self.ctx.engineStatusChanged.connect(self.refresh)
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("models_title")))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("models_title"))
        self.lbl_title.setObjectName("PageTitle")
        self.lbl_hw = QLabel()
        self.lbl_hw.setObjectName("Badge")
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh)
        btn_unload_all = QPushButton("Unload All Models (Free VRAM)")
        btn_unload_all.clicked.connect(self._unload_all)

        hdr.addWidget(self.lbl_title)
        hdr.addWidget(self.lbl_hw)
        hdr.addStretch()
        hdr.addWidget(btn_refresh)
        hdr.addWidget(btn_unload_all)
        root.addLayout(hdr)

        self.tbl = QTableWidget(0, 9)
        self.tbl.setHorizontalHeaderLabels(
            [
                "Model",
                "Category",
                "Version",
                "Size (Disk / Est)",
                "Hardware Req",
                "Khmer Support",
                "License / Commercial",
                "Status",
                "Runtime Pkg",
            ]
        )
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tbl.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl.currentCellChanged.connect(self._on_row_selected)
        root.addWidget(self.tbl, 1)

        self.txt_details = QTextEdit()
        self.txt_details.setReadOnly(True)
        self.txt_details.setMaximumHeight(82)
        self.txt_details.setPlaceholderText("Select a model to inspect repo ID, Khmer language notes, and runtime instructions...")
        root.addWidget(self.txt_details)

        acts = QHBoxLayout()
        btn_dl = QPushButton("Download / Install Weights")
        btn_dl.setObjectName("PrimaryButton")
        btn_pkg = QPushButton("Install Runtime Package")
        btn_upd = QPushButton("Update Weights")
        btn_load = QPushButton("Load into Memory")
        btn_unload = QPushButton("Unload")
        btn_bench = QPushButton("Test / Benchmark")
        btn_bench.setObjectName("AccentButton")
        btn_del = QPushButton("Delete Local Files")
        btn_del.setObjectName("DangerButton")

        btn_dl.clicked.connect(lambda: self._download_selected(force_update=False))
        btn_pkg.clicked.connect(self._install_runtime_selected)
        btn_upd.clicked.connect(lambda: self._download_selected(force_update=True))
        btn_load.clicked.connect(self._load_selected)
        btn_unload.clicked.connect(self._unload_selected)
        btn_bench.clicked.connect(self._benchmark_selected)
        btn_del.clicked.connect(self._delete_selected)

        for b in (btn_dl, btn_pkg, btn_upd, btn_load, btn_unload, btn_bench, btn_del):
            acts.addWidget(b)
        acts.addStretch()
        root.addLayout(acts)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        root.addWidget(self.progress)

    def _selected_info(self) -> tuple[str, str]:
        r = self.tbl.currentRow()
        if r < 0:
            return "", ""
        it = self.tbl.item(r, 0)
        data = it.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple):
            return str(data[0]), str(data[1])
        return "", ""

    def refresh(self) -> None:
        hw = get_hardware_snapshot(self.ctx.settings.compute_device)
        gpu_txt = f"{hw.gpu_name} ({hw.vram_used_gb:.1f}/{hw.vram_total_gb:.1f} GB VRAM)" if hw.gpu_available else "CPU Mode"
        self.lbl_hw.setText(f"{gpu_txt} | RAM {hw.ram_used_gb:.1f}/{hw.ram_total_gb:.1f} GB")

        engines = self.ctx.model_manager.list_engines()
        aux_specs = self.ctx.model_manager.list_auxiliary_models()
        self.tbl.setRowCount(len(engines) + len(aux_specs))

        row = 0
        for eng in engines:
            caps = eng.capabilities
            compat = self.ctx.model_manager.check_compatibility(eng.engine_id, hw=hw)
            it = QTableWidgetItem(caps.display_name)
            it.setData(Qt.ItemDataRole.UserRole, ("tts", eng.engine_id))
            self.tbl.setItem(row, 0, it)
            self.tbl.setItem(row, 1, QTableWidgetItem(caps.category))
            self.tbl.setItem(row, 2, QTableWidgetItem(caps.version))
            size_str = f"{compat['disk_size_gb']:.2f} GB" if compat["installed"] else f"~{caps.estimated_size_gb:.2f} GB"
            self.tbl.setItem(row, 3, QTableWidgetItem(size_str))
            req_str = f"VRAM {caps.min_vram_gb:.0f}G / RAM {caps.min_ram_gb:.0f}G"
            self.tbl.setItem(row, 4, QTableWidgetItem(req_str))
            khmer = "Yes (Official)" if "Khmer" in caps.verified_languages else "No"
            self.tbl.setItem(row, 5, QTableWidgetItem(khmer))
            comm = "Commercial OK" if caps.commercial_use_allowed else "Non-Commercial"
            self.tbl.setItem(row, 6, QTableWidgetItem(f"{caps.license_name} ({comm})"))
            self.tbl.setItem(row, 7, QTableWidgetItem(str(eng.status)))
            pkg_ok = "Installed" if compat["runtime_ok"] else f"pip: {caps.runtime_package}"
            self.tbl.setItem(row, 8, QTableWidgetItem(pkg_ok))
            row += 1

        for spec in aux_specs:
            st = self.ctx.model_manager.get_auxiliary_status(spec.model_id)
            it = QTableWidgetItem(spec.display_name)
            it.setData(Qt.ItemDataRole.UserRole, ("aux", spec.model_id))
            self.tbl.setItem(row, 0, it)
            self.tbl.setItem(row, 1, QTableWidgetItem(spec.category))
            self.tbl.setItem(row, 2, QTableWidgetItem(spec.version))
            size_str = f"{st['disk_size_gb']:.2f} GB" if st["installed"] else f"~{spec.estimated_size_gb:.2f} GB"
            self.tbl.setItem(row, 3, QTableWidgetItem(size_str))
            self.tbl.setItem(row, 4, QTableWidgetItem(f"VRAM {spec.min_vram_gb:.0f}G / RAM {spec.min_ram_gb:.0f}G"))
            self.tbl.setItem(row, 5, QTableWidgetItem("Yes"))
            comm = "Commercial OK" if spec.commercial_use_allowed else "Non-Commercial"
            self.tbl.setItem(row, 6, QTableWidgetItem(f"{spec.license_name} ({comm})"))
            self.tbl.setItem(row, 7, QTableWidgetItem("Installed" if st["installed"] else "Not Installed"))
            pkg_str = "Ready" if st["runtime_ok"] else f"pip: {spec.runtime_packages[0]}"
            self.tbl.setItem(row, 8, QTableWidgetItem(pkg_str))
            row += 1

    def _on_row_selected(self, row: int, _c: int, _pr: int, _pc: int) -> None:
        kind, mid = self._selected_info()
        if not mid:
            return
        if kind == "tts":
            eng = self.ctx.model_manager.get_engine(mid)
            c = eng.capabilities
            self.txt_details.setPlainText(
                f"{c.display_name} | Repo: {c.repo_id} | Local Path: {eng.local_model_path}\n"
                f"Khmer Support: {c.khmer_support_note}\n"
                f"Verified Languages ({len(c.verified_languages)}): {', '.join(c.verified_languages[:12])}{'...' if len(c.verified_languages) > 12 else ''}\n"
                f"Description: {c.description}"
            )
        else:
            st = self.ctx.model_manager.get_auxiliary_status(mid)
            s = st["spec"]
            self.txt_details.setPlainText(
                f"{s.display_name} | Repo: {s.repo_id} | Local Path: {st['local_path']}\n"
                f"Khmer Support: {s.khmer_support_note}\n"
                f"Description: {s.description}"
            )

    def _install_runtime_selected(self) -> None:
        kind, mid = self._selected_info()
        if not mid:
            return
        pip_map = {
            "voxcpm2": "voxcpm",
            "kokoro": "kokoro>=0.9.4",
            "f5_tts": "f5-tts",
            "piper_tts": "piper-tts",
            "xtts_v2": "coqui-tts",
            "qwen3_tts": "qwen-tts",
            "cosyvoice3": "cosyvoice",
            "zonos3_mini": "zonos",
            "whisper_base": "faster-whisper",
            "whisper_large_v3": "faster-whisper",
        }
        pkg = pip_map.get(mid)
        if not pkg:
            QMessageBox.information(self, "Runtime Ready", "This model uses packages already bundled in .venv.")
            return
        self.progress.setValue(15)
        self.ctx.statusMessage.emit(f"Installing Python runtime '{pkg}' into .venv...")

        def _run_pip():
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", pkg],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr or proc.stdout or f"pip exited with code {proc.returncode}")
            return pkg

        worker = TaskWorker(_run_pip)
        worker.signals.finished.connect(
            lambda p: (self.progress.setValue(100), self.refresh(), QMessageBox.information(self, "Runtime Installed", f"Installed '{p}' successfully!"))
        )
        worker.signals.error.connect(lambda e: (self.progress.setValue(0), QMessageBox.critical(self, "Install Failed", e)))
        self.ctx.thread_pool.start(worker)

    def _download_selected(self, force_update: bool = False) -> None:
        _kind, mid = self._selected_info()
        if not mid:
            return
        self.progress.setValue(5)
        worker = TaskWorker(self.ctx.model_manager.download_model, mid, pass_progress=True, force_update=force_update)
        worker.signals.progress.connect(lambda p, m: (self.progress.setValue(p), self.ctx.statusMessage.emit(m)))
        worker.signals.finished.connect(
            lambda p: (self.progress.setValue(100), self.refresh(), QMessageBox.information(self, "Installed", f"Model ready at:\n{p}"))
        )
        worker.signals.error.connect(lambda e: (self.progress.setValue(0), QMessageBox.critical(self, "Download Failed", e)))
        self.ctx.thread_pool.start(worker)

    def _load_selected(self) -> None:
        kind, mid = self._selected_info()
        if kind != "tts" or not mid:
            QMessageBox.information(self, "Auto-Loaded Model", "STT/VAD/Translation models load automatically on demand when used.")
            return
        worker = TaskWorker(self.ctx.model_manager.load_engine, mid)
        worker.signals.finished.connect(lambda _e: (self.refresh(), self.ctx.engineStatusChanged.emit(), self.ctx.statusMessage.emit(f"Loaded {mid}")))
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Load Failed", e))
        self.ctx.thread_pool.start(worker)

    def _unload_selected(self) -> None:
        kind, mid = self._selected_info()
        if kind == "tts" and mid:
            self.ctx.model_manager.unload_engine(mid)
            self.refresh()
            self.ctx.engineStatusChanged.emit()
        elif mid.startswith("whisper"):
            self.ctx.stt_service.unload()
            self.ctx.statusMessage.emit("Unloaded Whisper STT model.")
        elif mid.startswith("nllb"):
            self.ctx.translator_service.unload_translator()
            self.ctx.statusMessage.emit("Unloaded NLLB translation model.")

    def _unload_all(self) -> None:
        self.ctx.model_manager.unload_all()
        self.ctx.stt_service.unload()
        self.ctx.translator_service.unload_translator()
        self.refresh()
        self.ctx.engineStatusChanged.emit()
        self.ctx.statusMessage.emit("All AI models unloaded and GPU memory cleared.")

    def _benchmark_selected(self) -> None:
        kind, mid = self._selected_info()
        if kind != "tts" or not mid:
            QMessageBox.information(self, "Benchmark", "Select a loaded TTS engine to run synthesis speed benchmark.")
            return
        worker = TaskWorker(lambda: self.ctx.model_manager.get_engine(mid).benchmark())
        worker.signals.finished.connect(
            lambda res: QMessageBox.information(
                self,
                "Model Test & Benchmark",
                f"Engine: {res['engine_id']}\n"
                f"OK: {res['ok']}\n"
                f"Elapsed: {res['elapsed_sec']} s\n"
                f"Audio Duration: {res['audio_duration_sec']} s\n"
                f"RTF: {res['rtf']}x\n"
                f"Error: {res['error'] or 'None'}",
            )
        )
        worker.signals.error.connect(lambda e: QMessageBox.critical(self, "Benchmark Error", e))
        self.ctx.thread_pool.start(worker)

    def _delete_selected(self) -> None:
        _kind, mid = self._selected_info()
        if not mid:
            return
        ans = QMessageBox.question(
            self,
            "Delete Model Weights",
            f"Permanently delete local model files for '{mid}' from disk?",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.ctx.model_manager.delete_model(mid)
            self.refresh()
            self.ctx.engineStatusChanged.emit()
