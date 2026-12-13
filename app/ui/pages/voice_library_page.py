"""Khmer & Multilingual Voice Character Library, Real Engine Discovery, Voice Preview & 4-Voice Comparison Studio."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.core.models import (
    SUPPORTED_LANGUAGES,
    VoiceCharacterCard,
    VoiceProfile,
)
from app.ui.app_context import AppContext
from app.ui.widgets.waveform import AudioPlayerBar


class EngineDiscoveryDialog(QDialog):
    """Displays real, honest TTS engine discovery without loading models into VRAM/RAM."""

    def __init__(self, discovery: List[Dict[str, Any]], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Installed TTS Engine & Khmer Voice Discovery")
        self.resize(920, 480)
        lay = QVBoxLayout(self)

        note = QLabel(
            "<b>Real Engine Scan (Zero Models Loaded):</b> Shows verified language support, fixed pretrained speaker files on disk, "
            "Voice-Design presets, voice cloning requirements, and real limitations. Engines without Khmer support are honestly marked."
        )
        note.setWordWrap(True)
        lay.addWidget(note)

        tbl = QTableWidget(len(discovery), 7)
        tbl.setHorizontalHeaderLabels(
            ["TTS Engine", "Status", "Khmer Support", "Khmer Voices / Mode", "Voice Cloning", "Reference Req.", "Limitations"]
        )
        tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        tbl.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        tbl.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        tbl.setWordWrap(True)
        tbl.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)

        for r, item in enumerate(discovery):
            tbl.setItem(r, 0, QTableWidgetItem(f"{item['display_name']} ({item['version']})"))
            tbl.setItem(r, 1, QTableWidgetItem(item["availability_summary"]))
            tbl.setItem(r, 2, QTableWidgetItem("Verified (km)" if item["supports_khmer"] else "Not Supported"))
            tbl.setItem(r, 3, QTableWidgetItem(item["voice_mode_note"]))
            tbl.setItem(r, 4, QTableWidgetItem("Yes" if item["supports_cloning"] else "No"))
            tbl.setItem(r, 5, QTableWidgetItem(item["reference_audio_requirement"]))
            tbl.setItem(r, 6, QTableWidgetItem("; ".join(item["limitations"]) or "None"))
        tbl.resizeRowsToContents()
        lay.addWidget(tbl, 1)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        btns.rejected.connect(self.reject)
        btns.accepted.connect(self.accept)
        lay.addWidget(btns)


class CreateVoiceProfileDialog(QDialog):
    """Create a new persistent cloned/character voice profile directly from Voice Library."""

    def __init__(self, ctx: AppContext, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setWindowTitle("Create New Voice Profile")
        self.resize(480, 420)
        lay = QFormLayout(self)

        self.edt_name = QLineEdit()
        self.edt_name.setPlaceholderText("e.g., Sokha Custom, Grandfather Narrator...")
        self.cmb_engine = QComboBox()
        for eng in ctx.model_manager.list_engines():
            if eng.capabilities.supports_zero_shot_cloning or eng.capabilities.supports_voice_design:
                self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_lang.setCurrentText("Khmer")
        self.cmb_gender = QComboBox()
        self.cmb_gender.addItems(["Male", "Female", "Unspecified"])
        self.cmb_cat = QComboBox()
        self.cmb_cat.addItems(["Story Narrator", "Documentary Narrator", "News Presenter", "Character", "Conversational", "Khmer Studio"])
        self.edt_desc = QLineEdit()
        self.edt_desc.setPlaceholderText("Short voice description...")

        ref_row = QHBoxLayout()
        self.edt_ref = QLineEdit()
        self.edt_ref.setPlaceholderText("Select 3–15s clean reference audio (WAV/MP3/FLAC)...")
        btn_browse = QPushButton("Browse...")
        btn_browse.clicked.connect(self._browse_ref)
        ref_row.addWidget(self.edt_ref, 1)
        ref_row.addWidget(btn_browse)

        self.edt_transcript = QLineEdit()
        self.edt_transcript.setPlaceholderText("Optional transcript of reference audio (improves cloning accuracy)")
        self.chk_consent = QCheckBox("I own this voice or have explicit permission to clone and use it.")

        lay.addRow("Character Name:", self.edt_name)
        lay.addRow("AI Engine:", self.cmb_engine)
        lay.addRow("Language:", self.cmb_lang)
        lay.addRow("Gender:", self.cmb_gender)
        lay.addRow("Category:", self.cmb_cat)
        lay.addRow("Description:", self.edt_desc)
        lay.addRow("Reference Audio:", ref_row)
        lay.addRow("Ref. Transcript:", self.edt_transcript)
        lay.addRow("", self.chk_consent)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self._validate_and_accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

    def _browse_ref(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Reference Audio", "", "Audio (*.wav *.mp3 *.flac *.m4a *.ogg)")
        if path:
            self.edt_ref.setText(path)

    def _validate_and_accept(self) -> None:
        if not self.edt_name.text().strip():
            QMessageBox.warning(self, "Missing Name", "Enter a character profile name.")
            return
        if not self.edt_ref.text().strip() or not Path(self.edt_ref.text().strip()).exists():
            QMessageBox.warning(self, "Missing Reference Audio", "Select a valid reference audio file.")
            return
        if not self.chk_consent.isChecked():
            QMessageBox.warning(self, "Consent Required", "Please confirm voice ownership/permission before saving.")
            return
        self.accept()

    def build_profile(self) -> tuple[VoiceProfile, str]:
        eid = self.cmb_engine.currentData()
        eng = self.ctx.model_manager.get_engine(eid)
        prof = VoiceProfile(
            voice_id=f"voice_{uuid.uuid4().hex[:10]}",
            name=self.edt_name.text().strip(),
            description=self.edt_desc.text().strip() or f"Custom {self.cmb_lang.currentText()} voice profile",
            engine_id=eid,
            model_version=eng.capabilities.version,
            language=self.cmb_lang.currentText(),
            gender_presentation=self.cmb_gender.currentText(),
            category=self.cmb_cat.currentText(),
            reference_transcript=self.edt_transcript.text().strip(),
            consent_confirmed=True,
            is_designed=False,
        )
        return prof, self.edt_ref.text().strip()


class EditVoiceDialog(QDialog):
    def __init__(self, profile: VoiceProfile, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.profile = profile
        self.setWindowTitle(f"Edit Voice Profile — {profile.name}")
        self.resize(440, 360)
        lay = QFormLayout(self)

        self.edt_name = QLineEdit(profile.name)
        self.cmb_cat = QComboBox()
        self.cmb_cat.addItems(["Story Narrator", "Documentary Narrator", "News Presenter", "Character", "Conversational", "Khmer Studio", "General"])
        self.cmb_cat.setCurrentText(profile.category or "Story Narrator")
        self.edt_desc = QLineEdit(profile.description)
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_lang.setCurrentText(profile.language)
        self.cmb_gender = QComboBox()
        self.cmb_gender.addItems(["Unspecified", "Male", "Female"])
        self.cmb_gender.setCurrentText(profile.gender_presentation or "Unspecified")
        self.edt_accent = QLineEdit(profile.accent)
        self.edt_tags = QLineEdit(", ".join(profile.tags))
        self.edt_transcript = QLineEdit(profile.reference_transcript)

        lay.addRow("Name:", self.edt_name)
        lay.addRow("Category:", self.cmb_cat)
        lay.addRow("Description:", self.edt_desc)
        lay.addRow("Language:", self.cmb_lang)
        lay.addRow("Gender:", self.cmb_gender)
        lay.addRow("Accent:", self.edt_accent)
        lay.addRow("Tags:", self.edt_tags)
        lay.addRow("Reference Transcript:", self.edt_transcript)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addRow(btns)

    def apply_to_profile(self) -> VoiceProfile:
        self.profile.name = self.edt_name.text().strip() or self.profile.name
        self.profile.category = self.cmb_cat.currentText()
        self.profile.description = self.edt_desc.text().strip()
        self.profile.language = self.cmb_lang.currentText()
        self.profile.gender_presentation = self.cmb_gender.currentText()
        self.profile.accent = self.edt_accent.text().strip()
        self.profile.tags = [t.strip() for t in self.edt_tags.text().split(",") if t.strip()]
        self.profile.reference_transcript = self.edt_transcript.text().strip()
        return self.profile


class VoiceLibraryPage(QWidget):
    """Khmer & Multilingual Voice Character Gallery, Real Engine Discovery, Audition Studio & 4-Voice Comparison."""

    def __init__(self, ctx: AppContext) -> None:
        super().__init__()
        self.ctx = ctx
        self._cards: List[VoiceCharacterCard] = []
        self._selected_card: Optional[VoiceCharacterCard] = None
        self._compare_slots: List[VoiceCharacterCard] = []  # Up to 4 voices for side-by-side comparison
        self._compare_results: List[Dict[str, Any]] = []
        self._source_tab = "all"  # "all", "khmer", "favorites", "saved"
        self._last_grid_cols = 2

        self._build_ui()
        self.refresh()
        self.ctx.voiceLibraryChanged.connect(self.refresh)
        self.ctx.uiLanguageChanged.connect(lambda _l: self.lbl_title.setText(self.ctx.i18n.t("library_title")))

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # --- Header + Quick Filter Tabs + Engine Scan ---
        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_title = QLabel(self.ctx.i18n.t("library_title"))
        self.lbl_title.setObjectName("PageTitle")
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()

        self.btn_tab_all = QPushButton("All")
        self.btn_tab_khmer = QPushButton("Khmer")
        self.btn_tab_favs = QPushButton("★ Favorites")
        self.btn_tab_saved = QPushButton("My Profiles")
        for b, key in (
            (self.btn_tab_all, "all"),
            (self.btn_tab_khmer, "khmer"),
            (self.btn_tab_favs, "favorites"),
            (self.btn_tab_saved, "saved"),
        ):
            b.setObjectName("CompactBtn")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self._set_source_tab(k))
            hdr.addWidget(b)
        self.btn_tab_all.setChecked(True)

        btn_scan = QPushButton("Engine Scan")
        btn_scan.setObjectName("CompactBtn")
        btn_scan.setToolTip("Inspect real Khmer voice availability across installed TTS engines without loading models")
        btn_scan.clicked.connect(self._show_engine_discovery)

        self.btn_toggle_audition = QPushButton("Audition ◨")
        self.btn_toggle_audition.setObjectName("CompactBtn")
        self.btn_toggle_audition.setCheckable(True)
        self.btn_toggle_audition.setChecked(True)
        self.btn_toggle_audition.setToolTip("Show or hide the Voice Preview & Comparison panel")
        self.btn_toggle_audition.toggled.connect(self._toggle_audition_panel)

        btn_new = QPushButton("+ New Profile")
        btn_new.setObjectName("PrimaryButton")
        btn_new.clicked.connect(self._create_new_profile)
        hdr.addWidget(btn_scan)
        hdr.addWidget(self.btn_toggle_audition)
        hdr.addWidget(btn_new)
        root.addLayout(hdr)

        # --- Clean 2-Row Filter Bar (Organized Khmer Categories + Real Engine Filters) ---
        flt1 = QHBoxLayout()
        flt1.setSpacing(6)
        self.edt_search = QLineEdit()
        self.edt_search.setPlaceholderText("Search voices (e.g. Sokha, Dara, Sreymom, Narrator, Voice ID)...")
        self.edt_search.textChanged.connect(self.refresh)

        self.cmb_category = QComboBox()
        self.cmb_category.setMinimumWidth(135)
        self.cmb_category.addItems([
            "All",
            "Male Narrator",
            "Female Narrator",
            "Young Male",
            "Young Female",
            "Mature Male",
            "Mature Female",
            "Documentary",
            "News Presenter",
            "Professional",
            "Friendly",
            "Conversational",
            "Storytelling",
            "Cartoon / Character",
        ])
        self.cmb_category.setToolTip("Filter Khmer and multilingual voices by category")
        self.cmb_category.currentTextChanged.connect(self.refresh)

        self.cmb_lang = QComboBox()
        self.cmb_lang.addItems(["All", "Khmer", "English", "Chinese Mandarin", "Japanese", "Korean", "Thai", "Vietnamese"])
        self.cmb_lang.currentTextChanged.connect(self.refresh)

        self.cmb_gender = QComboBox()
        self.cmb_gender.addItems(["All", "Male", "Female", "Unspecified"])
        self.cmb_gender.currentTextChanged.connect(self.refresh)

        flt1.addWidget(self.edt_search, 3)
        flt1.addWidget(QLabel("Category:"))
        flt1.addWidget(self.cmb_category)
        flt1.addWidget(QLabel("Language:"))
        flt1.addWidget(self.cmb_lang)
        flt1.addWidget(QLabel("Gender:"))
        flt1.addWidget(self.cmb_gender)
        root.addLayout(flt1)

        flt2 = QHBoxLayout()
        flt2.setSpacing(6)
        self.cmb_age = QComboBox()
        self.cmb_age.addItems(["All", "Child", "Young", "Adult", "Mature", "Elderly", "Character"])
        self.cmb_age.currentTextChanged.connect(self.refresh)

        self.cmb_vtype = QComboBox()
        self.cmb_vtype.addItems(["All", "Voice Design", "Cloned Profile", "Built-in Speaker"])
        self.cmb_vtype.currentTextChanged.connect(self.refresh)

        self.cmb_narr_style = QComboBox()
        self.cmb_narr_style.addItems([
            "All",
            "Story Narrator",
            "Documentary Narrator",
            "News Presenter",
            "Conversational",
            "Young Boy",
            "Young Girl",
            "Elderly Man",
            "Elderly Woman",
            "Cartoon Character",
        ])
        self.cmb_narr_style.currentTextChanged.connect(self.refresh)

        self.cmb_engine = QComboBox()
        self.cmb_engine.addItem("All Engines", "")
        for eng in self.ctx.model_manager.list_engines():
            self.cmb_engine.addItem(eng.capabilities.display_name, eng.engine_id)
        self.cmb_engine.currentIndexChanged.connect(self.refresh)

        for cmb in (
            self.cmb_category,
            self.cmb_lang,
            self.cmb_gender,
            self.cmb_age,
            self.cmb_vtype,
            self.cmb_narr_style,
            self.cmb_engine,
        ):
            cmb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cmb.setMinimumContentsLength(6)

        self.chk_avail_only = QCheckBox("Available Only")
        self.chk_avail_only.setChecked(True)
        self.chk_avail_only.setToolTip("Show only voices ready to synthesize on installed engines or saved profiles")
        self.chk_avail_only.stateChanged.connect(self.refresh)

        self.lbl_discovery_summary = QLabel()
        self.lbl_discovery_summary.setObjectName("Badge")

        flt2.addWidget(QLabel("Age:"))
        flt2.addWidget(self.cmb_age)
        flt2.addWidget(QLabel("Type:"))
        flt2.addWidget(self.cmb_vtype)
        flt2.addWidget(QLabel("Style:"))
        flt2.addWidget(self.cmb_narr_style)
        flt2.addWidget(QLabel("Engine:"))
        flt2.addWidget(self.cmb_engine)
        flt2.addWidget(self.chk_avail_only)
        flt2.addStretch()
        flt2.addWidget(self.lbl_discovery_summary)
        root.addLayout(flt2)

        # --- Main Splitter: Left Gallery | Right Collapsible Audition & 4-Voice Comparison ---
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setHandleWidth(4)
        self.splitter.setChildrenCollapsible(True)

        # Left Panel: Voice Gallery Grid + Compact Profile Actions
        left_panel = QWidget()
        left_panel.setMinimumWidth(340)
        l_lay = QVBoxLayout(left_panel)
        l_lay.setContentsMargins(0, 0, 4, 0)
        l_lay.setSpacing(6)

        self.lbl_count = QLabel("0 voice characters")
        self.lbl_count.setObjectName("MutedText")
        l_lay.addWidget(self.lbl_count)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.cards_container = QWidget()
        self.cards_grid = QGridLayout(self.cards_container)
        self.cards_grid.setContentsMargins(2, 2, 6, 2)
        self.cards_grid.setSpacing(8)
        self.cards_grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.cards_container)
        l_lay.addWidget(self.scroll, 1)

        # Saved Profile Management Bar (Compact)
        prof_bar = QHBoxLayout()
        prof_bar.setSpacing(5)
        self.btn_edit = QPushButton("Edit")
        self.btn_ren = QPushButton("Rename")
        self.btn_dup = QPushButton("Duplicate")
        self.btn_exp = QPushButton("Export")
        self.btn_imp = QPushButton("Import")
        self.btn_del = QPushButton("Delete")
        self.btn_del.setObjectName("DangerButton")

        self.btn_edit.clicked.connect(self._edit_voice)
        self.btn_ren.clicked.connect(self._rename_voice)
        self.btn_dup.clicked.connect(self._duplicate_voice)
        self.btn_exp.clicked.connect(self._export_voice)
        self.btn_imp.clicked.connect(self._import_voice)
        self.btn_del.clicked.connect(self._delete_voice)

        for b in (self.btn_edit, self.btn_ren, self.btn_dup, self.btn_exp, self.btn_imp):
            b.setObjectName("CompactBtn")
            prof_bar.addWidget(b)
        prof_bar.addWidget(self.btn_del)
        prof_bar.addStretch()
        l_lay.addLayout(prof_bar)
        self.splitter.addWidget(left_panel)

        # Right Panel: Collapsible Voice Preview & 4-Voice Side-by-Side Comparison Studio
        self.right_scroll = QScrollArea()
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.right_scroll.setMinimumWidth(290)
        right_panel = QFrame()
        right_panel.setObjectName("Card")
        r_lay = QVBoxLayout(right_panel)
        r_lay.setContentsMargins(10, 10, 10, 10)
        r_lay.setSpacing(8)

        lbl_aud = QLabel("Voice Preview & Audition")
        lbl_aud.setObjectName("SectionTitle")
        r_lay.addWidget(lbl_aud)

        self.lbl_active_voice = QLabel("Click any voice card to preview with the real AI engine.")
        self.lbl_active_voice.setWordWrap(True)
        self.lbl_active_voice.setObjectName("MutedText")
        r_lay.addWidget(self.lbl_active_voice)

        sample_btns = QHBoxLayout()
        sample_btns.setSpacing(5)
        btn_s_km = QPushButton("Khmer Sample")
        btn_s_en = QPushButton("English Sample")
        btn_s_std = QPushButton("Standard")
        for b in (btn_s_km, btn_s_en, btn_s_std):
            b.setObjectName("CompactBtn")
        btn_s_km.clicked.connect(lambda: self._load_sample_text("Khmer"))
        btn_s_en.clicked.connect(lambda: self._load_sample_text("English"))
        btn_s_std.clicked.connect(lambda: self._load_sample_text("Standard"))
        sample_btns.addWidget(btn_s_km)
        sample_btns.addWidget(btn_s_en)
        sample_btns.addWidget(btn_s_std)
        r_lay.addLayout(sample_btns)

        self.txt_preview = QPlainTextEdit()
        self.txt_preview.setMaximumHeight(74)
        self.txt_preview.setPlainText(self.ctx.voice_preview.get_sample_text("Khmer"))
        self.txt_preview.setPlaceholderText("Enter custom Khmer or English text to audition any voice...")
        r_lay.addWidget(self.txt_preview)

        p_form = QFormLayout()
        p_form.setSpacing(5)
        self.cmb_prev_lang = QComboBox()
        self.cmb_prev_lang.addItems(SUPPORTED_LANGUAGES)
        self.cmb_prev_lang.setCurrentText("Khmer")

        self.spn_prev_speed = QDoubleSpinBox()
        self.spn_prev_speed.setRange(0.70, 1.50)
        self.spn_prev_speed.setSingleStep(0.05)
        self.spn_prev_speed.setValue(1.00)
        self.spn_prev_speed.setSuffix("x")

        p_form.addRow("Language:", self.cmb_prev_lang)
        p_form.addRow("Speed:", self.spn_prev_speed)
        r_lay.addLayout(p_form)

        aud_acts = QHBoxLayout()
        aud_acts.setSpacing(5)
        self.btn_run_preview = QPushButton("▶ Preview Voice")
        self.btn_run_preview.setObjectName("PrimaryButton")
        self.btn_run_preview.clicked.connect(self._audition_selected_card)

        self.btn_use_selected = QPushButton("Apply Voice")
        self.btn_use_selected.setObjectName("CompactBtn")
        self.btn_use_selected.clicked.connect(self._use_selected_card)

        btn_clr_prev = QPushButton("Clear Cache")
        btn_clr_prev.setObjectName("CompactBtn")
        btn_clr_prev.clicked.connect(self._clear_preview_cache)

        aud_acts.addWidget(self.btn_run_preview, 2)
        aud_acts.addWidget(self.btn_use_selected, 1)
        aud_acts.addWidget(btn_clr_prev)
        r_lay.addLayout(aud_acts)

        self.lbl_prev_status = QLabel("Ready — previews use actual installed engines and cache audio.")
        self.lbl_prev_status.setObjectName("MutedText")
        self.lbl_prev_status.setWordWrap(True)
        r_lay.addWidget(self.lbl_prev_status)

        self.player = AudioPlayerBar()
        r_lay.addWidget(self.player)

        # --- Section H: Side-by-Side 4-Voice Comparison ---
        cmp_hdr = QHBoxLayout()
        cmp_hdr.setSpacing(5)
        self.lbl_cmp_title = QLabel("Voice Comparison (0 / 4)")
        self.lbl_cmp_title.setObjectName("SectionTitle")
        self.btn_run_compare = QPushButton("Compare")
        self.btn_run_compare.setObjectName("PrimaryButton")
        self.btn_run_compare.clicked.connect(self._run_side_by_side_comparison)
        btn_clr_cmp = QPushButton("Clear")
        btn_clr_cmp.setObjectName("CompactBtn")
        btn_clr_cmp.clicked.connect(self._clear_compare_slots)
        cmp_hdr.addWidget(self.lbl_cmp_title, 1)
        cmp_hdr.addWidget(self.btn_run_compare)
        cmp_hdr.addWidget(btn_clr_cmp)
        r_lay.addLayout(cmp_hdr)

        self.cmp_grid_host = QWidget()
        self.cmp_grid = QGridLayout(self.cmp_grid_host)
        self.cmp_grid.setContentsMargins(0, 0, 0, 0)
        self.cmp_grid.setSpacing(6)
        r_lay.addWidget(self.cmp_grid_host)
        self._render_compare_grid()

        r_lay.addStretch()
        self.right_scroll.setWidget(right_panel)
        self.splitter.addWidget(self.right_scroll)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([720, 400])
        root.addWidget(self.splitter, 1)

    def _toggle_audition_panel(self, visible: bool) -> None:
        self.right_scroll.setVisible(visible)
        self._relayout_cards_if_needed()

    def _compute_grid_columns(self) -> int:
        vp_w = self.scroll.viewport().width() if hasattr(self, "scroll") else 680
        if vp_w >= 860:
            return 3
        if vp_w >= 520:
            return 2
        return 1

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._relayout_cards_if_needed()

    def _relayout_cards_if_needed(self) -> None:
        cols = self._compute_grid_columns()
        if cols != self._last_grid_cols and self._cards:
            self._populate_cards_grid(cols)

    def _set_source_tab(self, key: str) -> None:
        self._source_tab = key
        for b, k in (
            (self.btn_tab_all, "all"),
            (self.btn_tab_khmer, "khmer"),
            (self.btn_tab_favs, "favorites"),
            (self.btn_tab_saved, "saved"),
        ):
            b.setChecked(k == key)
        if key == "khmer":
            self.cmb_lang.blockSignals(True)
            self.cmb_lang.setCurrentText("Khmer")
            self.cmb_lang.blockSignals(False)
        elif key == "all" and self.cmb_lang.currentText() == "Khmer":
            self.cmb_lang.blockSignals(True)
            self.cmb_lang.setCurrentText("All")
            self.cmb_lang.blockSignals(False)
        self.refresh()

    def _show_engine_discovery(self) -> None:
        report = self.ctx.voice_preview.discover_engines()
        EngineDiscoveryDialog(report, self).exec()

    def _create_new_profile(self) -> None:
        dlg = CreateVoiceProfileDialog(self.ctx, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            prof, ref_path = dlg.build_profile()
            try:
                saved = self.ctx.voice_library.save_voice(prof, source_reference_audio=ref_path)
                self.ctx.voiceLibraryChanged.emit()
                self.ctx.statusMessage.emit(f"Saved voice profile '{saved.name}' ({saved.voice_id}).")
            except Exception as exc:
                QMessageBox.critical(self, "Save Error", str(exc))

    def _load_sample_text(self, key: str) -> None:
        self.txt_preview.setPlainText(self.ctx.voice_preview.get_sample_text(key))
        if key in ("Khmer", "English"):
            idx = self.cmb_prev_lang.findText(key)
            if idx >= 0:
                self.cmb_prev_lang.setCurrentIndex(idx)

    def refresh(self) -> None:
        disc = self.ctx.voice_preview.discover_engines()
        km_ready = [d for d in disc if d["ready"] and d["supports_khmer"]]
        self.lbl_discovery_summary.setText(
            f"Khmer Engines Ready: {len(km_ready)} ({', '.join(d['display_name'] for d in km_ready) or 'None'})"
        )

        fav_only = self._source_tab == "favorites"
        src_filter = "saved" if self._source_tab == "saved" else "all"
        lang_val = "Khmer" if self._source_tab == "khmer" else self.cmb_lang.currentText()

        self._cards = self.ctx.voice_preview.list_catalog_voices(
            search=self.edt_search.text().strip(),
            language=lang_val,
            gender=self.cmb_gender.currentText(),
            age_style=self.cmb_age.currentText(),
            voice_type=self.cmb_vtype.currentText(),
            narration_style=self.cmb_narr_style.currentText(),
            category=self.cmb_category.currentText(),
            engine_id=self.cmb_engine.currentData() or "",
            favorites_only=fav_only,
            source_filter=src_filter,
            available_only=self.chk_avail_only.isChecked(),
        )
        avail_cnt = sum(1 for c in self._cards if c.is_available)
        self.lbl_count.setText(f"Showing {len(self._cards)} voice character(s) · {avail_cnt} ready on this PC")

        self._populate_cards_grid(self._compute_grid_columns())

        if self._selected_card is None and self._cards:
            self._focus_card(self._cards[0])
        self._update_profile_buttons()

    def _populate_cards_grid(self, cols: int) -> None:
        self._last_grid_cols = max(1, cols)
        while self.cards_grid.count():
            item = self.cards_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

        if not self._cards:
            empty_msg = (
                "No ready voices match the current filters.\n"
                "Uncheck 'Available Only' to inspect uninstalled engines, or download a model in AI Models Manager."
                if self.chk_avail_only.isChecked()
                else "No voices match your search or category filter."
            )
            lbl_empty = QLabel(empty_msg)
            lbl_empty.setObjectName("MutedText")
            lbl_empty.setWordWrap(True)
            lbl_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_empty.setContentsMargins(16, 28, 16, 28)
            self.cards_grid.addWidget(lbl_empty, 0, 0)
            return

        for idx, card in enumerate(self._cards):
            w = self._build_voice_card_widget(card)
            self.cards_grid.addWidget(w, idx // self._last_grid_cols, idx % self._last_grid_cols)

    def _build_voice_card_widget(self, card: VoiceCharacterCard) -> QFrame:
        is_sel = (
            self._selected_card is not None
            and self._selected_card.voice_id == card.voice_id
            and self._selected_card.engine_id == card.engine_id
        )
        frame = QFrame()
        frame.setObjectName("VoiceCardSelected" if is_sel else "VoiceCard")
        frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        lay = QVBoxLayout(frame)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(6)
        lbl_name = QLabel(card.name)
        lbl_name.setObjectName("SectionTitle")
        lbl_name.setWordWrap(True)
        avail_badge = QLabel("Ready" if card.is_available else card.availability_status)
        avail_badge.setObjectName("Badge" if card.is_available else "WarnBadge")
        btn_fav = QPushButton("★" if card.is_favorite else "☆")
        btn_fav.setObjectName("IconBtn")
        btn_fav.setFixedSize(26, 24)
        btn_fav.setToolTip("Save to Favorites")
        btn_fav.clicked.connect(lambda _=False, c=card: self._toggle_card_fav(c))
        top.addWidget(lbl_name, 1)
        top.addWidget(avail_badge)
        top.addWidget(btn_fav)
        lay.addLayout(top)

        meta = QLabel(
            f"{card.language} · {card.gender} · {card.narration_style}\n"
            f"{card.engine_name} · ID: {card.voice_id}"
        )
        meta.setObjectName("MutedText")
        meta.setWordWrap(True)
        lay.addWidget(meta)

        desc = QLabel(card.description[:105] + ("…" if len(card.description) > 105 else ""))
        desc.setWordWrap(True)
        lay.addWidget(desc)

        btns = QHBoxLayout()
        btns.setSpacing(5)
        btn_prev = QPushButton("▶ Preview")
        btn_prev.setObjectName("CompactBtn")
        btn_prev.setEnabled(card.is_available)
        btn_sel = QPushButton("Apply Voice")
        btn_sel.setObjectName("PrimaryButton")
        is_pinned = any(x.voice_id == card.voice_id and x.engine_id == card.engine_id for x in self._compare_slots)
        btn_cmp = QPushButton("✓ Compare" if is_pinned else "+ Compare")
        btn_cmp.setObjectName("CompactBtn")
        btn_cmp.setToolTip("Pin up to 4 voices for side-by-side comparison")

        btn_prev.clicked.connect(lambda _=False, c=card: self._preview_card(c))
        btn_sel.clicked.connect(lambda _=False, c=card: self._select_and_use_card(c))
        btn_cmp.clicked.connect(lambda _=False, c=card: self._toggle_compare_slot(c))

        btns.addWidget(btn_prev)
        btns.addWidget(btn_sel)
        btns.addWidget(btn_cmp)
        lay.addLayout(btns)
        return frame

    def _focus_card(self, card: VoiceCharacterCard, highlight: bool = False) -> None:
        self._selected_card = card
        self.lbl_active_voice.setText(
            f"<b>{card.name}</b> ({card.availability_status})<br>"
            f"Voice ID: <code>{card.voice_id}</code> · Engine: {card.engine_name}<br>"
            f"Language: {card.language} · Gender: {card.gender} · Age: {card.age_style} · Type: {card.voice_type}"
        )
        idx = self.cmb_prev_lang.findText(card.language)
        if idx >= 0:
            self.cmb_prev_lang.setCurrentIndex(idx)
        self._update_profile_buttons()
        if highlight:
            self.refresh()

    def _update_profile_buttons(self) -> None:
        is_saved = bool(self._selected_card and self._selected_card.source_type == "saved")
        for b in (self.btn_edit, self.btn_ren, self.btn_dup, self.btn_exp, self.btn_del):
            b.setEnabled(is_saved)

    def _toggle_card_fav(self, card: VoiceCharacterCard) -> None:
        self.ctx.voice_preview.toggle_favorite(card)
        self.ctx.voiceLibraryChanged.emit()

    def _select_and_use_card(self, card: VoiceCharacterCard) -> None:
        self._focus_card(card)
        self.ctx.openVoiceInTTS.emit(card)

    def _use_selected_card(self) -> None:
        if self._selected_card is None:
            QMessageBox.information(self, "Select Voice", "Click a voice character card first.")
            return
        self.ctx.openVoiceInTTS.emit(self._selected_card)

    def _preview_card(self, card: VoiceCharacterCard) -> None:
        self._focus_card(card)
        self._audition_selected_card()

    def _audition_selected_card(self) -> None:
        card = self._selected_card
        if card is None:
            QMessageBox.information(self, "Select Voice", "Choose a voice character first.")
            return
        sample_text = self.txt_preview.toPlainText().strip()
        lang = self.cmb_prev_lang.currentText()
        speed = float(self.spn_prev_speed.value())

        self.btn_run_preview.setEnabled(False)
        self.lbl_prev_status.setText(f"Generating real preview for '{card.name}' ({card.voice_id})...")

        def _job(report_cb=None, cancel_check=None):
            return self.ctx.voice_preview.generate_preview(
                card, text=sample_text, speed=speed, language=lang, use_cache=True
            )

        target_id = [""]

        def _done(jid: str, res) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            self.btn_run_preview.setEnabled(True)
            if not res.success:
                self.lbl_prev_status.setText(f"Preview unavailable: {res.error_message}")
                QMessageBox.warning(self, "Voice Preview", res.error_message)
                return
            hit = "cached" if res.metadata.get("cache_hit") else "live AI"
            self.lbl_prev_status.setText(f"Playing '{card.name}' ({card.voice_id} · {res.duration_sec:.2f}s · {hit})")
            self.player.load(res.audio_path)
            self.player.play()
            self.refresh()

        def _fail(jid: str, err: str) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            self.btn_run_preview.setEnabled(True)
            self.lbl_prev_status.setText(f"Preview error: {err}")
            QMessageBox.critical(self, "Preview Error", err)

        self.ctx.render_queue.jobCompleted.connect(_done)
        self.ctx.render_queue.jobFailed.connect(_fail)
        target_id[0] = self.ctx.render_queue.enqueue(name=f"Preview: {card.name}", fn=_job)

    # --- Section H: 4-Voice Side-by-Side Comparison ---

    def _toggle_compare_slot(self, card: VoiceCharacterCard) -> None:
        for idx, existing in enumerate(self._compare_slots):
            if existing.voice_id == card.voice_id and existing.engine_id == card.engine_id:
                self._compare_slots.pop(idx)
                self._compare_results = [r for r in self._compare_results if r["voice_id"] != card.voice_id]
                self._render_compare_grid()
                self.refresh()
                return
        if len(self._compare_slots) >= 4:
            QMessageBox.information(self, "Comparison Full", "You can compare up to 4 voices side by side. Remove one first.")
            return
        self._compare_slots.append(card)
        self._render_compare_grid()
        self.refresh()

    def _clear_compare_slots(self) -> None:
        self._compare_slots.clear()
        self._compare_results.clear()
        self._render_compare_grid()
        self.refresh()

    def _run_side_by_side_comparison(self) -> None:
        if not self._compare_slots:
            QMessageBox.information(self, "Select Voices", "Click '+ Compare' on 2 to 4 voice cards first.")
            return
        sample_text = self.txt_preview.toPlainText().strip() or self.ctx.voice_preview.get_sample_text("Khmer")
        lang = self.cmb_prev_lang.currentText()
        speed = float(self.spn_prev_speed.value())
        cards = list(self._compare_slots)

        self.btn_run_compare.setEnabled(False)
        self.lbl_prev_status.setText(f"Generating side-by-side comparison for {len(cards)} voice(s)...")

        def _job(report_cb=None, cancel_check=None):
            return self.ctx.voice_preview.compare_voices(cards, text=sample_text, speed=speed, language=lang)

        target_id = [""]

        def _done(jid: str, results) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            self.btn_run_compare.setEnabled(True)
            self._compare_results = results or []
            self._render_compare_grid()
            ok_n = sum(1 for r in self._compare_results if r["success"])
            self.lbl_prev_status.setText(f"Comparison ready: {ok_n}/{len(cards)} voice preview(s) generated.")

        def _fail(jid: str, err: str) -> None:
            if not target_id[0] or jid != target_id[0]:
                return
            try:
                self.ctx.render_queue.jobCompleted.disconnect(_done)
                self.ctx.render_queue.jobFailed.disconnect(_fail)
            except Exception:
                pass
            self.btn_run_compare.setEnabled(True)
            QMessageBox.critical(self, "Comparison Error", err)

        self.ctx.render_queue.jobCompleted.connect(_done)
        self.ctx.render_queue.jobFailed.connect(_fail)
        target_id[0] = self.ctx.render_queue.enqueue(name=f"Compare {len(cards)} Voices", fn=_job)

    def _render_compare_grid(self) -> None:
        self.lbl_cmp_title.setText(f"Side-by-Side Voice Comparison ({len(self._compare_slots)} / 4 Selected)")
        while self.cmp_grid.count():
            it = self.cmp_grid.takeAt(0)
            if it.widget() is not None:
                it.widget().deleteLater()

        if not self._compare_slots:
            hint = QLabel("Pin up to 4 voices with '+ Compare' to audition the same text side by side.")
            hint.setObjectName("MutedText")
            hint.setWordWrap(True)
            self.cmp_grid.addWidget(hint, 0, 0)
            return

        res_map = {r["voice_id"]: r for r in self._compare_results}
        for idx, card in enumerate(self._compare_slots):
            slot = QFrame()
            slot.setObjectName("Card")
            sl = QVBoxLayout(slot)
            sl.setContentsMargins(6, 6, 6, 6)
            sl.setSpacing(3)

            lbl = QLabel(f"<b>{idx + 1}. {card.name}</b>")
            lbl.setWordWrap(True)
            meta = QLabel(f"{card.engine_name}\nID: {card.voice_id}")
            meta.setObjectName("MutedText")
            meta.setWordWrap(True)
            sl.addWidget(lbl)
            sl.addWidget(meta)

            r = res_map.get(card.voice_id)
            row = QHBoxLayout()
            btn_play = QPushButton("▶ Play")
            btn_play.setEnabled(bool(r and r.get("success") and r.get("audio_path")))
            if r and r.get("success"):
                btn_play.setText(f"▶ Play ({r['duration_sec']:.1f}s)")
                btn_play.clicked.connect(lambda _=False, p=r["audio_path"], n=card.name: self._play_compared_path(p, n))
            elif r and not r.get("success"):
                err_lbl = QLabel(r.get("error_message", "Failed")[:60])
                err_lbl.setStyleSheet("color: #F59E0B;")
                sl.addWidget(err_lbl)

            btn_pick = QPushButton("✓ Choose")
            btn_pick.setObjectName("PrimaryButton")
            btn_pick.clicked.connect(lambda _=False, c=card: self._select_and_use_card(c))
            row.addWidget(btn_play)
            row.addWidget(btn_pick)
            sl.addLayout(row)

            self.cmp_grid.addWidget(slot, idx // 2, idx % 2)

    def _play_compared_path(self, path: str, name: str) -> None:
        if path and Path(path).exists():
            self.player.load(path)
            self.player.play()
            self.lbl_prev_status.setText(f"Comparing: {name}")

    def _clear_preview_cache(self) -> None:
        n = self.ctx.voice_preview.clear_preview_cache()
        self.lbl_prev_status.setText(f"Cleared {n} cached voice preview file(s).")

    # --- Saved VoiceProfile management actions (Section D) ---

    def _selected_saved_voice_id(self) -> str:
        if self._selected_card and self._selected_card.source_type == "saved":
            return self._selected_card.voice_id
        return ""

    def _edit_voice(self) -> None:
        vid = self._selected_saved_voice_id()
        v = self.ctx.voice_library.get_voice(vid) if vid else None
        if not v:
            return
        dlg = EditVoiceDialog(v, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            updated = dlg.apply_to_profile()
            self.ctx.voice_library.save_voice(updated)
            self.ctx.voiceLibraryChanged.emit()

    def _rename_voice(self) -> None:
        vid = self._selected_saved_voice_id()
        if not vid:
            return
        name, ok = QInputDialog.getText(self, "Rename Voice", "New voice name:")
        if ok and name.strip():
            self.ctx.voice_library.rename_voice(vid, name)
            self.ctx.voiceLibraryChanged.emit()

    def _duplicate_voice(self) -> None:
        vid = self._selected_saved_voice_id()
        if vid:
            self.ctx.voice_library.duplicate_voice(vid)
            self.ctx.voiceLibraryChanged.emit()

    def _export_voice(self) -> None:
        vid = self._selected_saved_voice_id()
        if not vid:
            return
        out, _ = QFileDialog.getSaveFileName(self, "Export Voice Bundle", f"{vid}.zackvoice", "Zack Voice (*.zackvoice)")
        if out:
            self.ctx.voice_library.export_voice_bundle(vid, out)
            QMessageBox.information(self, "Exported", f"Voice profile exported to:\n{out}")

    def _import_voice(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Voice Bundle", "", "Zack Voice (*.zackvoice)")
        if path:
            prof = self.ctx.voice_library.import_voice_bundle(path)
            self.ctx.voiceLibraryChanged.emit()
            QMessageBox.information(self, "Imported", f"Imported '{prof.name}' into Voice Library.")

    def _delete_voice(self) -> None:
        vid = self._selected_saved_voice_id()
        if not vid:
            return
        if QMessageBox.question(self, "Delete Voice", "Permanently delete this voice profile?") == QMessageBox.StandardButton.Yes:
            self.ctx.voice_library.delete_voice(vid)
            self._selected_card = None
            self.ctx.voiceLibraryChanged.emit()
