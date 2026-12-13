"""Dedicated Character Manager page: manage Multi-Voice story cast, preview voices, and sync with TTS Studio."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models import CharacterAssignment, EngineId, NarrationMode
from app.services.character_narration_service import normalize_character_name
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar


class CharacterManagerPage(QWidget):
    """Manage persistent character-to-voice mappings for Multi-Voice audiobooks and Khmer stories."""

    def __init__(self, ctx: AppContext, tts_page) -> None:
        super().__init__()
        self.ctx = ctx
        self.tts_page = tts_page
        self._build_ui()
        self.refresh()
        self.ctx.voiceLibraryChanged.connect(self.refresh)
        self.ctx.projectChanged.connect(lambda _p: self.refresh())
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("characters_title")))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel(self.ctx.i18n.t("characters_title"))
        self.lbl_title.setObjectName("PageTitle")
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()

        btn_preset = QPushButton("Load Khmer Story Cast (Sokha / Dara / Piseth / Sreymom)")
        btn_preset.setToolTip("Creates Narrator -> Sokha, Dara -> Dara, Father -> Piseth, Mother -> Sreymom")
        btn_preset.clicked.connect(self._load_khmer_cast_preset)

        btn_open_tts = QPushButton("Open in Multi-Voice TTS →")
        btn_open_tts.setObjectName("PrimaryButton")
        btn_open_tts.clicked.connect(self._open_multi_voice_tts)

        hdr.addWidget(btn_preset)
        hdr.addWidget(btn_open_tts)
        root.addLayout(hdr)

        info = QLabel(
            "Assign a persistent voice character to each speaker in your story. "
            "Characters without an assigned voice show a warning and are never randomly assigned. "
            "Changing a voice here updates all associated dialogue blocks automatically."
        )
        info.setObjectName("MutedText")
        info.setWordWrap(True)
        root.addWidget(info)

        # Actions Bar
        acts = QHBoxLayout()
        btn_add = QPushButton("+ Add Character")
        btn_add.setObjectName("PrimaryButton")
        btn_ren = QPushButton("Rename Character")
        btn_sync = QPushButton("Sync Characters from Current Script")
        btn_del = QPushButton("Remove Selected")
        btn_del.setObjectName("DangerButton")

        btn_add.clicked.connect(self._add_character)
        btn_ren.clicked.connect(self._rename_character)
        btn_sync.clicked.connect(self._sync_from_script)
        btn_del.clicked.connect(self._remove_character)

        for b in (btn_add, btn_ren, btn_sync, btn_del):
            acts.addWidget(b)
        acts.addStretch()
        root.addLayout(acts)

        # Character Table
        self.tbl = QTableWidget(0, 5)
        self.tbl.setHorizontalHeaderLabels(["Character", "Assigned Voice", "Actual Voice ID", "Preview", "Status"])
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.tbl, 1)

        # Audition Player
        player_card = QFrame()
        player_card.setObjectName("Card")
        pl = QVBoxLayout(player_card)
        self.lbl_status = QLabel("Click ▶ Play next to any assigned character to audition their real voice.")
        self.lbl_status.setObjectName("MutedText")
        self.player = AudioPlayerBar()
        pl.addWidget(self.lbl_status)
        pl.addWidget(self.player)
        root.addWidget(player_card)

    def refresh(self) -> None:
        catalog = self.ctx.voice_preview.list_catalog_voices()
        chars = self.tts_page._characters
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(chars))
        for r, (cname, assign) in enumerate(chars.items()):
            it_name = QTableWidgetItem(cname)
            it_name.setFlags(it_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 0, it_name)

            cmb = QComboBox()
            cmb.addItem("— Select Voice (Unassigned) —", ("", "", "", ""))
            sel_idx = 0
            for c_idx, card in enumerate(catalog, start=1):
                lbl = f"{card.name} ({card.language} · {card.engine_name})"
                cmb.addItem(lbl, (card.voice_id, card.name, card.engine_id, card.source_type))
                if assign.voice_id and card.voice_id == assign.voice_id and (not assign.engine_id or card.engine_id == assign.engine_id):
                    sel_idx = c_idx
            cmb.setCurrentIndex(sel_idx)
            cmb.currentIndexChanged.connect(lambda _idx, ch=cname, box=cmb: self._on_voice_changed(ch, box))
            self.tbl.setCellWidget(r, 1, cmb)

            it_id = QTableWidgetItem(assign.voice_id or "—")
            it_id.setFlags(it_id.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 2, it_id)

            btn_play = QPushButton("▶ Play")
            btn_play.setEnabled(assign.is_assigned)
            btn_play.clicked.connect(lambda _=False, ch=cname: self._preview_character(ch))
            self.tbl.setCellWidget(r, 3, btn_play)

            valid = assign.is_assigned and self.ctx.voice_preview.is_valid_voice_id(assign.voice_id, assign.engine_id)
            st_txt = "Assigned" if valid else ("⚠ Invalid Voice ID" if assign.is_assigned else "⚠ Unassigned")
            it_st = QTableWidgetItem(st_txt)
            it_st.setFlags(it_st.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.tbl.setItem(r, 4, it_st)
        self.tbl.blockSignals(False)

    def _on_voice_changed(self, cname: str, box: QComboBox) -> None:
        data = box.currentData()
        if not isinstance(data, tuple) or len(data) < 4:
            return
        vid, vname, eid, stype = data
        card = self.ctx.voice_preview.get_card(vid, engine_id=eid, source_type=stype) if vid else None
        self.tts_page._characters[cname] = CharacterAssignment(
            character_name=cname,
            voice_id=vid,
            voice_name=vname,
            engine_id=eid,
            source_type=stype,
            reference_audio_path=card.reference_audio_path if card else "",
        )
        self.tts_page._propagate_character_assignments_to_segments()
        self.tts_page._refresh_character_table()
        self.refresh()

    def _add_character(self) -> None:
        name, ok = QInputDialog.getText(self, "Add Character", "Character name (e.g., Narrator, Dara, Father, Mother):")
        if ok and name.strip():
            cname = normalize_character_name(name)
            if cname not in self.tts_page._characters:
                self.tts_page._characters[cname] = CharacterAssignment(character_name=cname, voice_id="", voice_name="")
            self.tts_page._refresh_character_table()
            self.refresh()

    def _rename_character(self) -> None:
        r = self.tbl.currentRow()
        if r < 0:
            return
        old = normalize_character_name(self.tbl.item(r, 0).text())
        new_name, ok = QInputDialog.getText(self, "Rename Character", "New character name:", text=old)
        if ok and new_name.strip():
            nc = normalize_character_name(new_name)
            if nc != old and old in self.tts_page._characters:
                ca = self.tts_page._characters.pop(old)
                ca.character_name = nc
                self.tts_page._characters[nc] = ca
                self.tts_page._refresh_character_table()
                self.refresh()

    def _remove_character(self) -> None:
        r = self.tbl.currentRow()
        if r < 0:
            return
        cname = normalize_character_name(self.tbl.item(r, 0).text())
        self.tts_page._characters.pop(cname, None)
        self.tts_page._refresh_character_table()
        self.refresh()

    def _sync_from_script(self) -> None:
        self.tts_page._sync_characters_from_script(silent=False)
        self.refresh()

    def _load_khmer_cast_preset(self) -> None:
        preset_map = [
            ("Narrator", "voxcpm2_km_sokha", "Sokha – Warm Narrator"),
            ("Dara", "voxcpm2_km_dara", "Dara – Young Male"),
            ("Father", "voxcpm2_km_piseth", "Piseth – Deep Mature Male"),
            ("Mother", "voxcpm2_km_sreymom", "Sreymom – Warm Narrator"),
        ]
        for cname, vid, vname in preset_map:
            self.tts_page._characters[cname] = CharacterAssignment(
                character_name=cname,
                voice_id=vid,
                voice_name=vname,
                engine_id=EngineId.VOXCPM2.value,
                source_type="preset",
            )
        self.tts_page._propagate_character_assignments_to_segments()
        self.tts_page._refresh_character_table()
        self.refresh()
        self.ctx.statusMessage.emit("Loaded Khmer Story Cast: Narrator (Sokha), Dara, Father (Piseth), Mother (Sreymom).")

    def _open_multi_voice_tts(self) -> None:
        self.tts_page.set_narration_mode(NarrationMode.MULTI_VOICE.value)
        self.tts_page._refresh_character_table()
        self.ctx.navigateToPage.emit(1)

    def _preview_character(self, cname: str) -> None:
        assign = self.tts_page._characters.get(cname)
        if not assign or not assign.is_assigned:
            QMessageBox.information(self, "Unassigned Character", f"Assign a voice to '{cname}' first.")
            return
        card = self.ctx.voice_preview.get_card(assign.voice_id, engine_id=assign.engine_id, source_type=assign.source_type)
        if card is None:
            QMessageBox.warning(self, "Missing Voice", f"Voice ID '{assign.voice_id}' is not available.")
            return
        self.lbl_status.setText(f"Auditioning [{cname}] -> {card.name} ({card.voice_id})...")

        def _job(report_cb=None, cancel_check=None):
            return self.ctx.voice_preview.generate_preview(card, language=card.language, use_cache=True)

        target_id = [""]

        def _done(jid: str, res) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            if not res.success:
                self.lbl_status.setText(f"Preview unavailable: {res.error_message}")
                QMessageBox.warning(self, "Voice Preview", res.error_message)
                return
            self.lbl_status.setText(f"Playing [{cname}] -> {card.name} ({res.duration_sec:.2f}s)")
            self.player.load(res.audio_path)
            self.player.play()

        def _fail(jid: str, err: str) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            QMessageBox.critical(self, "Preview Error", err)

        self.ctx.render_queue.jobCompleted.connect(_done)
        self.ctx.render_queue.jobFailed.connect(_fail)
        target_id[0] = self.ctx.render_queue.enqueue(name=f"Character Preview: {cname}", fn=_job)
